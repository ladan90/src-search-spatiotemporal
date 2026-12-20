import os
import platform
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep_data as P                                    # noqa: E402

PROC = os.path.join(HERE, "..", "data", "processed")
QDIR = os.path.join(HERE, "..", "data", "queries")
N = 1 << P.LOG2N
M_PER_DEG_LAT = 111_320.0                                # metres per degree of latitude (approx.)


def versions():
    out = [f"Python {platform.python_version()}", f"numpy {np.__version__}"]
    for mod in ("pandas", "pyarrow"):
        try:
            out.append(f"{mod} {__import__(mod).__version__}")
        except ImportError:
            out.append(f"{mod} not installed")
    return " | ".join(out)


def skew_of_D(name):
    """Normalized entropy (and top 1% share in 2D) of the processed set D, same bins as prep_data.py.
    1D times are in ms for the real data and in s for the uniform data: tick = M / (length of the period in s)."""
    d1 = np.load(os.path.join(PROC, f"{name}_1d.npz"))
    d2 = np.load(os.path.join(PROC, f"{name}_2d.npz"))
    M = int(d1["M"])
    start, end = map(P.to_seconds, P.PERIOD["nyc" if name == "uniform" else name])
    tick = M // (end - start)                                # 1000 (ms) or 1 (s)
    h1, _ = np.histogram(d1["times"], bins=4096, range=(0, M))
    dom = d2["domain"]
    h2, _, _ = np.histogram2d(d2["lat"], d2["lon"], bins=64, range=dom)
    hours = np.bincount((d1["times"] // (3600 * tick)) % 24, minlength=24)
    return (P.entropy_ratio(h1), P.entropy_ratio(h2), P.top_share(h2, 0.01), np.mean(h2 == 0),
            hours.max() / hours.min())


def real(name, reader, k):
    ts, lat, lon = reader()
    # the same generator and calls as prep_data.finish: the samples before tie breaking
    sec, pts, t, inside, start, end = P.sample_trips(name, ts, lat, lon, np.random.default_rng([P.SEED, k]))
    print(f"\n=== {name}")
    print(f"records {len(ts):,} | trips in the period {len(t):,} | trips in the box {inside.sum():,}")
    # check: the processed files equal the samples after tie breaking
    d1 = np.load(os.path.join(PROC, f"{name}_1d.npz"))
    d2 = np.load(os.path.join(PROC, f"{name}_2d.npz"))
    la, lo = P.break_ties(pts[:, 0], pts[:, 1]), P.break_ties(pts[:, 1], pts[:, 0])
    print(f"reproduces the processed files exactly: 1D {np.array_equal(P.distinct_ms(sec), d1['times'])} | "
          f"2D {np.array_equal(la, d2['lat']) and np.array_equal(lo, d2['lon'])}")
    # 1D ties: sampled trips that start in the same second
    u, cnt = np.unique(sec, return_counts=True)
    print(f"1D ties: {len(u):,} distinct seconds among the N = {N:,} sampled trips | "
          f"{(cnt[cnt > 1]).sum():,} trips share their second with another | at most {cnt.max()} trips in one second")
    # 2D ties: repeated locations and repeated coordinates
    print(f"2D ties: {len(np.unique(pts, axis=0)):,} distinct locations among the N = {N:,} sampled trips")
    mid = np.mean(P.BOX[name][0])
    for dim, col, mpd in (("lat", pts[:, 0], M_PER_DEG_LAT), ("lon", pts[:, 1], M_PER_DEG_LAT * np.cos(np.radians(mid)))):
        u = np.unique(col)
        gap = np.diff(u).min()
        print(f"{dim}: {len(u):,} distinct values among the N = {N:,} sampled points | smallest gap {gap:.3g} deg "
              f"= {gap * mpd:.3f} m, so every shift < {gap * mpd / 2:.3f} m")
    # 2D-Tree root (split along latitude) WITHOUT tie breaking: ranks over distinct latitudes
    u, cnt = np.unique(pts[:, 0], return_counts=True)
    left = cnt[:(len(u) + 1) // 2].sum() / N
    print(f"2D-Tree root without tie breaking: {100 * left:.1f}% / {100 * (1 - left):.1f}% of the points")
    e1, e2, top, empty, hr = skew_of_D(name)
    h1, _ = np.histogram(t, bins=4096, range=(0, end - start))
    hours_all = np.bincount((t // 3600) % 24, minlength=24)
    h2, _, _ = np.histogram2d(lat[inside], lon[inside], bins=64, range=P.BOX[name])
    print(f"skew of ALL trips: 1D entropy {P.entropy_ratio(h1):.3f}, busiest / quietest hour of the day "
          f"{hours_all.max() / hours_all.min():.2f} | 2D entropy {P.entropy_ratio(h2):.3f}, "
          f"top 1% {P.top_share(h2, 0.01):.2f}, empty cells {np.mean(h2 == 0):.2f}")
    print(f"skew of D:         1D entropy {e1:.3f}, busiest / quietest hour of the day {hr:.2f} | "
          f"2D entropy {e2:.3f}, top 1% {top:.2f}, empty cells {empty:.2f}")


def uniform():
    e1, e2, top, empty, hr = skew_of_D("uniform")
    print(f"\n=== uniform\nskew of D: 1D entropy {e1:.3f}, busiest / quietest hour of the day {hr:.2f} | "
          f"2D entropy {e2:.3f}, top 1% {top:.3f}, empty cells {empty:.2f}")


def query_table():
    print("\n=== |D cap Q| / N in percent: median (5th-95th), and 95th / 5th percentile")
    for name in ("uniform", "porto", "nyc"):
        for dim in ("1d", "2d"):
            row = []
            for tag in ("p0001", "p001", "p01"):
                z = np.load(os.path.join(QDIR, f"{name}_{dim}_{tag}.npz"))
                a, b, c = np.percentile(100 * z["nin"] / N, [5, 50, 95])
                row.append(f"{b:.2f} ({a:.2f}-{c:.2f}) x{c / a:.1f} min|DnQ|={int(z['nin'].min())}")
            print(f"{name:8s} {dim}: " + " | ".join(row))


if __name__ == "__main__":
    print(versions())
    real("nyc", P.read_nyc, 1)
    real("porto", P.read_porto, 2)
    uniform()
    query_table()