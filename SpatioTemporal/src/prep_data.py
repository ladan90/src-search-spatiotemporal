import argparse
import csv
import os
import re
import sys
import urllib.request

import numpy as np

# ---------------------------------------------------------------- settings
LOG2N = 19                      # N = 2^19 = 524,288 elements per dataset and dimension
SEED = 66                       # fixed seed: the same sample every run

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "data", "processed")

# 2D domain = a fixed city box; 1D domain = the full period of the data
BOX = {"nyc": ((40.48, 40.92), (-74.27, -73.68)),
       "porto": ((41.0, 41.3), (-8.75, -8.45))}
PERIOD = {"nyc": ("2015-01-01", "2015-02-01"),
          "porto": ("2013-07-01", "2014-07-01")}

AZURE = "https://azureopendatastorage.blob.core.windows.net/nyctlc"
NYC_PREFIX = "yellow/puYear=2015/puMonth=1/"


def to_seconds(day):
    return int(np.datetime64(day).astype("datetime64[s]").astype(np.int64))


# ---------------------------------------------------------------- download NYC
def nyc_download():
    """NYC Yellow Taxi Jan 2015 WITH GPS columns (startLat, startLon): Azure Open Datasets mirror of the TLC data."""
    folder = os.path.join(RAW, "nyc")
    os.makedirs(folder, exist_ok=True)
    listing = urllib.request.urlopen(f"{AZURE}?restype=container&comp=list&prefix={NYC_PREFIX}").read().decode()
    urls = [u for u in re.findall(r"<Url>([^<]+)</Url>", listing) if u.endswith(".parquet")]
    print(f"{len(urls)} parquet parts to download")
    for i, u in enumerate(urls):
        dest = os.path.join(folder, f"part{i:02d}.parquet")
        if not os.path.exists(dest):
            urllib.request.urlretrieve(u, dest)
        print(f"  {i + 1}/{len(urls)} done")


# ---------------------------------------------------------------- readers
def read_nyc():
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder = os.path.join(RAW, "nyc")
    files = sorted(f for f in os.listdir(folder) if f.endswith(".parquet"))
    table = pa.concat_tables([pq.read_table(os.path.join(folder, f),
                                            columns=["tpepPickupDateTime", "startLat", "startLon"]) for f in files])
    ts = table.column(0).to_numpy().astype("datetime64[s]").astype(np.int64)
    lat = table.column(1).to_numpy(zero_copy_only=False).astype(float)
    lon = table.column(2).to_numpy(zero_copy_only=False).astype(float)
    return ts, lat, lon


def read_porto():
    """Pickup = TIMESTAMP and the first point of POLYLINE ([[lon, lat], ...]). Trips with no GPS point keep their time only."""
    csv.field_size_limit(sys.maxsize)
    first_point = re.compile(r"\[\[(-?[\d.]+),(-?[\d.]+)\]")
    ts, lat, lon = [], [], []
    with open(os.path.join(RAW, "porto", "train.csv")) as f:
        reader = csv.reader(f)
        header = next(reader)
        i_time, i_poly = header.index("TIMESTAMP"), header.index("POLYLINE")
        for row in reader:
            ts.append(int(row[i_time]))
            m = first_point.match(row[i_poly])
            if m:
                lon.append(float(m.group(1))); lat.append(float(m.group(2)))
            else:
                lon.append(np.nan); lat.append(np.nan)
    return np.array(ts), np.array(lat), np.array(lon)


# ---------------------------------------------------------------- skew statistics
def entropy_ratio(counts):
    """Normalized entropy H / H_max of a histogram: 1 = perfectly uniform, lower = more skewed."""
    c = counts.ravel()
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum() / np.log2(c.size))


def top_share(counts, frac):
    """Share of the counts that fall in the busiest `frac` of the cells."""
    c = np.sort(counts.ravel())[::-1]
    return float(c[:max(1, int(frac * c.size))].sum() / c.sum())


# ---------------------------------------------------------------- ties between coordinates
def break_ties(a, b):
    """Make the values of coordinate a distinct without changing their order (de Berg et al., Computational
    Geometry, Sec. 5.5, composite numbers): points with the same a are ordered by b and moved apart by less than
    half of the smallest gap between distinct values of a, so different values keep their order."""
    u = np.unique(a)
    if len(u) == len(a):
        return a.copy()                                   # already distinct (e.g. the uniform data)
    gap = np.diff(u).min()
    order = np.lexsort((b, a))                            # by a, ties by b
    sa = a[order]
    first = np.r_[True, sa[1:] != sa[:-1]]                # start of each group of equal a
    start = np.maximum.accumulate(np.where(first, np.arange(len(sa)), 0))
    k = np.arange(len(sa)) - start                        # position inside the group: 0, 1, ...
    size = np.bincount(np.cumsum(first) - 1)[np.cumsum(first) - 1]
    out = np.empty_like(a)
    out[order] = sa + 0.5 * gap * k / size                # shift in [0, gap/2)
    assert len(np.unique(out)) == len(out)
    return out


# ---------------------------------------------------------------- sample and save
def distinct_ms(sec):
    """1D tie breaking. sec: sorted integer pickup times in seconds, with repeats when several sampled trips start
    in the same second. The g trips of one second get the offsets floor(1000 j / g) ms, j = 0, ..., g-1, so the
    times become distinct integers in ms, inside their second, and different seconds keep their order."""
    sec = np.asarray(sec, dtype=np.int64)
    assert np.all(sec[1:] >= sec[:-1]), "sec must be sorted"
    first = np.r_[True, sec[1:] != sec[:-1]]              # start of each group of equal seconds
    gid = np.cumsum(first) - 1                            # group of every entry
    k = np.arange(len(sec)) - np.flatnonzero(first)[gid]  # position inside the group: 0, 1, ..., g-1
    g = np.bincount(gid)[gid]                             # size of the group
    assert g.max() <= 1000, "more than 1000 trips in one second"
    ms = sec * 1000 + (1000 * k) // g
    assert np.all(ms[1:] > ms[:-1])
    return ms


def sample_trips(name, ts, lat, lon, rng):
    """The two samples of N trips, before tie breaking: 1D pickup seconds (sorted, from the start of the period)
    and 2D pickup locations. Also returns the populations they are drawn from, for the statistics."""
    n = 1 << LOG2N
    start, end = map(to_seconds, PERIOD[name])
    t = ts[(ts >= start) & (ts < end)] - start            # every trip with a pickup time in the period
    assert len(t) >= n, f"{name}: only {len(t)} trips in the period"
    sec = np.sort(rng.choice(t, n, replace=False))        # n trips, not n distinct values
    (lat0, lat1), (lon0, lon1) = BOX[name]
    inside = (lat >= lat0) & (lat < lat1) & (lon >= lon0) & (lon < lon1)
    idx = np.flatnonzero(inside)                          # every trip with a pickup location in the box
    assert len(idx) >= n, f"{name}: only {len(idx)} trips in the box"
    pts = np.stack([lat[idx], lon[idx]], axis=1)[rng.choice(len(idx), n, replace=False)]
    return sec, pts, t, inside, start, end


def finish(name, ts, lat, lon, rng):
    n = 1 << LOG2N
    os.makedirs(OUT, exist_ok=True)
    sec, pts, t, inside, start, end = sample_trips(name, ts, lat, lon, rng)

    # 1D: distinct times in ms
    ms = distinct_ms(sec)
    assert 0 <= ms[0] and ms[-1] < (end - start) * 1000
    np.savez_compressed(os.path.join(OUT, f"{name}_1d.npz"), times=ms, M=(end - start) * 1000, N=n)

    # 2D: GPS coordinates are rounded and many trips start at the same place, so many sampled points share a
    # latitude or a longitude. Like the kd-tree literature (points in general position), we make every
    # coordinate distinct; then every median split is exact.
    (lat0, lat1), (lon0, lon1) = BOX[name]
    la, lo = break_ties(pts[:, 0], pts[:, 1]), break_ties(pts[:, 1], pts[:, 0])
    assert lat0 <= la.min() and la.max() < lat1 and lon0 <= lo.min() and lo.max() < lon1
    np.savez_compressed(os.path.join(OUT, f"{name}_2d.npz"), lat=la, lon=lo, domain=np.array(BOX[name]), N=n)

    # statistics for the datasets table of the paper
    h2, _, _ = np.histogram2d(lat[inside], lon[inside], bins=64, range=BOX[name])
    h1s, _ = np.histogram(ms, bins=4096, range=(0, (end - start) * 1000))
    h2s, _, _ = np.histogram2d(la, lo, bins=64, range=BOX[name])
    print(f"{name}: {len(ts):,} records | trips in the period {len(t):,} | trips in the box {inside.sum():,}")
    print(f"   D 1D: entropy {entropy_ratio(h1s):.3f} | D 2D: entropy {entropy_ratio(h2s):.3f}, "
          f"empty cells {np.mean(h2s == 0):.2f}, busiest 1% of cells {top_share(h2s, 0.01):.2f} "
          f"(all trips in the box: {top_share(h2, 0.01):.2f})")
    print(f"   saved {name}_1d.npz and {name}_2d.npz with N = {n:,}")


def synthetic(rng):
    """Uniform reference: n distinct times over the NYC month, n points in the NYC box."""
    n = 1 << LOG2N
    os.makedirs(OUT, exist_ok=True)
    start, end = map(to_seconds, PERIOD["nyc"])
    times = np.sort(rng.choice(end - start, n, replace=False))
    np.savez_compressed(os.path.join(OUT, "uniform_1d.npz"), times=times.astype(np.int64), M=end - start, N=n)
    (lat0, lat1), (lon0, lon1) = BOX["nyc"]
    np.savez_compressed(os.path.join(OUT, "uniform_2d.npz"), lat=rng.uniform(lat0, lat1, n),
                        lon=rng.uniform(lon0, lon1, n), domain=np.array(BOX["nyc"]), N=n)
    print(f"uniform: saved uniform_1d.npz and uniform_2d.npz with N = {n:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nyc-download", "nyc", "porto", "synthetic", "all"])
    what = ap.parse_args().what
    # one generator per dataset, so "porto" alone gives the same sample as "all"
    if what == "nyc-download":
        nyc_download()
    if what in ("nyc", "all"):
        finish("nyc", *read_nyc(), np.random.default_rng([SEED, 1]))
    if what in ("porto", "all"):
        finish("porto", *read_porto(), np.random.default_rng([SEED, 2]))
    if what in ("synthetic", "all"):
        synthetic(np.random.default_rng([SEED, 3]))