import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")                       # no screen needed (Codespaces)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")

DATASETS = ["uniform", "porto", "nyc"]
DS_LABEL = {"uniform": "Uniform", "porto": "Porto", "nyc": "NYC"}
SIZES = ["p0001", "p001", "p01"]
SIZE_LABEL = {"p0001": "0.01%", "p001": "0.1%", "p01": "1%"}
NAMES = {"1d": ["Tree", "3-DAG", "5-DAG"], "2d": ["2D-Tree", "3-2D-DAG", "5-2D-DAG"]}
DIM_LABEL = {"1d": "1D (time)", "2d": "2D (space)"}
# one fixed colour per index, the same in 1D and 2D (validated categorical slots 1-3: blue, orange, aqua)
COLOR = ["#257de0", "#f47230", "#00b894"]
INK = "#303030"
GRID = "#d9d9d9"

plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#808080", "xtick.color": "#404040", "ytick.color": "#404040",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # TrueType fonts in the PDF (ACM font check)
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
ONE_COL, TWO_COL = 3.33, 7.0                # ACM sigconf column and page widths (inches)
PLAIN = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")


# ---------------------------------------------------------------- loading
_cache = {}


def load(ds, dim, size):
    key = (ds, dim, size)
    if key not in _cache:
        f = os.path.join(RESULTS, f"{ds}_{dim}_{size}.npz")
        if not os.path.exists(f):
            raise FileNotFoundError(f"missing {os.path.normpath(f)}: run run_1d.py / run_2d.py first")
        _cache[key] = dict(np.load(f))
    return _cache[key]


def col(ds, dim, size, i, field):
    """One measured field of index number i of NAMES[dim]."""
    return load(ds, dim, size)[f"{NAMES[dim][i]}|{field}"]


def precision(ds, dim, size, i):
    """P = |D cap Q| / |D_v| of every query."""
    nin = load(ds, dim, size)["nin"]
    assert (nin >= 1).all(), "every query contains its center, so |D cap Q| >= 1"
    return nin / col(ds, dim, size, i, "size")


def precision_ratio(ds, dim, size, i):
    """PR = |D_vTree| / |D_vG| of every query."""
    return col(ds, dim, size, 0, "size") / col(ds, dim, size, i, "size")


def n_elements(r):
    return float(r["N"])


def save(fig, name):
    os.makedirs(FIGURES, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGURES, f"{name}.{ext}"), dpi=220)
    plt.close(fig)
    print("  wrote figures/" + name + ".pdf")


def index_legend(fig, y=1.0, extra=(), x=0.5):
    h = [Patch(color=COLOR[i], label=f"{NAMES['1d'][i]} / {NAMES['2d'][i]}") for i in range(3)] + list(extra)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(x, y), ncol=len(h), frameon=False,
               handlelength=1.2, columnspacing=1.2)


def groups():
    """x of the 9 bar groups (dataset x query size), with a gap between datasets."""
    return np.array([d_i * 3.6 + s_i for d_i in range(len(DATASETS)) for s_i in range(len(SIZES))])


def group_axis(ax, xs):
    """Query sizes as tick labels, dataset names below them."""
    ax.set_xticks(xs)
    ax.set_xticklabels([SIZE_LABEL[s].rstrip("%") for _ in DATASETS for s in SIZES])
    for d_i, ds in enumerate(DATASETS):
        ax.annotate(DS_LABEL[ds], xy=(xs[3 * d_i + 1], 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -13), textcoords="offset points", ha="center", va="top", fontsize=7.5)
    ax.grid(axis="x", visible=False)


def log_plain(ax):
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    subs = (1.0,) if hi / lo > 300 else (1.0, 2.0, 5.0)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=subs))
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


BOX = dict(whis=(5, 95), showfliers=False, patch_artist=True,
           medianprops=dict(color=INK, linewidth=1.0), whiskerprops=dict(color=INK, linewidth=0.6),
           capprops=dict(color=INK, linewidth=0.6))


# ---------------------------------------------------------------- precision
def fig_precision():
    xs, w = groups(), 0.28
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 1.6), sharey=True)
    for ax, dim in zip(axes, ["1d", "2d"]):
        for g, (ds, sz) in enumerate([(d, s) for d in DATASETS for s in SIZES]):
            for i in range(3):
                p, x = precision(ds, dim, sz, i), xs[g] + (i - 1) * w
                ax.bar(x, p.mean(), width=w, color=COLOR[i], edgecolor="white", linewidth=0.4)
                ax.plot([x - w / 2.4, x + w / 2.4], [np.percentile(p, 5)] * 2, color=INK, lw=1.1)
        group_axis(ax, xs)
        ax.set_ylim(0, 1)
        ax.set_title(DIM_LABEL[dim], pad=2)
    axes[0].set_ylabel("mean precision $P$")
    index_legend(fig, extra=[Line2D([], [], color=INK, lw=1.1, label="5th percentile")])
    fig.subplots_adjust(wspace=0.05)
    save(fig, "fig_precision")


def fig_precision_box(size="p0001"):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL, 1.55), sharey=True)
    for ax, dim in zip(axes, ["1d", "2d"]):
        for d_i, ds in enumerate(DATASETS):
            for i in range(3):
                x, p = d_i * 4 + i, precision(ds, dim, size, i)
                ax.boxplot([p], positions=[x], widths=0.75,
                           boxprops=dict(facecolor=COLOR[i], edgecolor=INK, linewidth=0.6), **BOX)
                ax.plot(x, p.mean(), marker="D", ms=3, color="white", mec=INK, mew=0.6, zorder=5)
        ax.set_xticks([1, 5, 9])
        ax.set_xticklabels([DS_LABEL[d] for d in DATASETS])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{DIM_LABEL[dim]}, queries of {SIZE_LABEL[size]} of the domain", pad=2)
    axes[0].set_ylabel("precision $P$")
    index_legend(fig, extra=[Line2D([], [], marker="D", ls="", ms=3, color="white", mec=INK, label="mean")])
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig_precision_box")


# ---------------------------------------------------------------- precision ratio and elements per query
def fig_pr_elements():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(TWO_COL, 1.75), gridspec_kw=dict(width_ratios=[1.0, 1.15]))
    mk = {"uniform": "o", "porto": "s", "nyc": "^"}
    for dim in ["1d", "2d"]:
        for ds in DATASETS:
            for sz in SIZES:
                r = load(ds, dim, sz)
                share = np.median(r["nin"]) / n_elements(r) * 100
                for i in (1, 2):
                    ax.scatter(share, precision_ratio(ds, dim, sz, i).mean(), marker=mk[ds], s=16,
                               color=COLOR[i] if dim == "2d" else "white", edgecolor=COLOR[i], linewidth=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.xaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.set_xlabel("median share of elements in a query, $|D\\cap Q|/N$ (%)")
    ax.set_ylabel("mean precision ratio $PR$")
    ax.set_title("(a) precision ratio, all 18 settings", pad=2)
    h = [Line2D([], [], marker=mk[d], ls="", color="#606060", mfc="white", ms=4, label=DS_LABEL[d]) for d in DATASETS]
    h += [Line2D([], [], marker="o", ls="", color="#606060", mfc="white", ms=4, label="1D: hollow"),
          Line2D([], [], marker="o", ls="", color="#606060", ms=4, label="2D: filled")]
    ax.legend(handles=h, loc="upper right", fontsize=6, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    for d_i, ds in enumerate(DATASETS):
        for k, dim in enumerate(["1d", "2d"]):
            r = load(ds, dim, "p0001")
            bx.boxplot([r["nin"] / n_elements(r) * 100], positions=[d_i * 3 + k], widths=0.7,
                       boxprops=dict(facecolor="#bdbdbd" if dim == "1d" else "white", edgecolor=INK, linewidth=0.6), **BOX)
    bx.axhline(0.01, color=COLOR[0], lw=0.7, ls="--")
    bx.text(7.6, 0.01, "$p$", color=COLOR[0], va="center", fontsize=6.5)
    bx.set_yscale("log")
    bx.yaxis.set_major_formatter(PLAIN)
    bx.set_xticks([0.5, 3.5, 6.5])
    bx.set_xticklabels([DS_LABEL[d] for d in DATASETS])
    bx.grid(axis="x", visible=False)
    bx.set_xlim(-0.7, 8.2)
    bx.set_ylabel("$|D\\cap Q|/N$ (%)")
    bx.set_title("(b) elements in a query, queries of 0.01% (grey 1D, white 2D)", pad=2)
    fig.legend(handles=[Patch(color=COLOR[1], label="3-DAG / 3-2D-DAG"), Patch(color=COLOR[2], label="5-DAG / 5-2D-DAG")],
               loc="lower center", bbox_to_anchor=(0.3, 0.98), ncol=2, frameon=False, handlelength=1.2)
    fig.subplots_adjust(wspace=0.28)
    save(fig, "fig_pr_elements")


# ---------------------------------------------------------------- privacy
def fig_entropy():
    """The Tree indexes have one candidate (H = 0), and so has the 3-DAG for N a power of two (Sec. 3.3)."""
    for ds in DATASETS:
        for sz in SIZES:
            for dim, i in (("1d", 0), ("1d", 1), ("2d", 0)):
                assert col(ds, dim, sz, i, "entropy").max() == 0, (ds, sz, NAMES[dim][i])
    xs, w = groups(), 0.28
    fig, ax = plt.subplots(1, 1, figsize=(ONE_COL, 1.45))
    series = [("1d", 2, COLOR[2], "////", "5-DAG (1D)"), ("2d", 1, COLOR[1], None, "3-2D-DAG"),
              ("2d", 2, COLOR[2], None, "5-2D-DAG")]
    for g, (ds, sz) in enumerate([(d, s) for d in DATASETS for s in SIZES]):
        for k, (dim, i, colr, hatch, _) in enumerate(series):
            ax.bar(xs[g] + (k - 1) * w, col(ds, dim, sz, i, "entropy").mean(), width=w,
                   color="white" if hatch else colr, edgecolor=colr, hatch=hatch, linewidth=0.6)
    group_axis(ax, xs)
    ax.set_ylabel("mean Shannon entropy $H$ (bits)")
    h = [Patch(facecolor="white" if s[3] else s[2], edgecolor=s[2], hatch=s[3], label=s[4]) for s in series]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, 0.98), ncol=3, frameon=False, handlelength=1.2)
    save(fig, "fig_entropy")


# ---------------------------------------------------------------- efficiency
def fig_efficiency():
    xs, w = groups(), 0.28
    rows = [("level", "returned level", False), ("visited", "nodes visited", True),
            ("time_us", "search time (ms)", True)]
    fig, axes = plt.subplots(3, 2, figsize=(TWO_COL, 3.6), sharex=True)
    for c, dim in enumerate(["1d", "2d"]):
        for r_i, (field, label, logy) in enumerate(rows):
            ax = axes[r_i, c]
            for g, (ds, sz) in enumerate([(d, s) for d in DATASETS for s in SIZES]):
                for i in range(3):
                    v = col(ds, dim, sz, i, field).mean() / (1e3 if field == "time_us" else 1)
                    ax.bar(xs[g] + (i - 1) * w, v, width=w, color=COLOR[i], edgecolor="white", linewidth=0.4)
            if logy:
                log_plain(ax)
            ax.grid(axis="x", visible=False)
            if c == 0:
                ax.set_ylabel(label)
        axes[0, c].set_title(DIM_LABEL[dim] + ": means over the queries", pad=2)
        group_axis(axes[-1, c], xs)
    fig.align_ylabels(axes[:, 0])
    index_legend(fig)
    fig.subplots_adjust(wspace=0.14, hspace=0.14)
    save(fig, "fig_efficiency")


# ---------------------------------------------------------------- returned level distribution
def fig_levels(size):
    fig, axes = plt.subplots(2, 3, figsize=(TWO_COL, 3.0))
    w = 0.27
    for r_i, dim in enumerate(["1d", "2d"]):
        for c_i, ds in enumerate(DATASETS):
            ax = axes[r_i, c_i]
            lv = [col(ds, dim, size, i, "level").astype(int) for i in range(3)]
            levels = np.arange(min(l.min() for l in lv), max(l.max() for l in lv) + 1)
            cx = ax.twinx()
            cx.spines["right"].set_visible(True)
            cx.grid(False)
            for i in range(3):
                share = np.array([(lv[i] == l).mean() for l in levels]) * 100
                ax.bar(levels + (i - 1) * w, share, width=w, color=COLOR[i], edgecolor="white", linewidth=0.4)
                cx.plot(levels, np.cumsum(share), color=COLOR[i], lw=1.1, ls="--", marker="o", ms=2)
            step = 1 if len(levels) <= 10 else 2
            ax.set_xticks(levels[::step])
            ax.grid(axis="x", visible=False)
            cx.set_ylim(0, 102)
            ax.set_title(f"{DS_LABEL[ds]}, {DIM_LABEL[dim]}", pad=2)
            if c_i == 0:
                ax.set_ylabel("queries (%)")
            if c_i == 2:
                cx.set_ylabel("cumulative (%)")
            else:
                cx.set_yticklabels([])
            if r_i == 1:
                ax.set_xlabel("returned level")
    index_legend(fig, extra=[Line2D([], [], color="#606060", lw=1.1, ls="--", label="cumulative (right axis)")])
    fig.subplots_adjust(wspace=0.22, hspace=0.42)
    save(fig, f"fig_levels_{size}")


# ---------------------------------------------------------------- summary table
def summary():
    rows = []
    for ds in DATASETS:
        for dim in ("1d", "2d"):
            for sz in SIZES:
                r = load(ds, dim, sz)
                for i, name in enumerate(NAMES[dim]):
                    p, h = precision(ds, dim, sz, i), col(ds, dim, sz, i, "entropy")
                    rows.append(dict(dataset=ds, dim=dim, size=SIZE_LABEL[sz], index=name, queries=len(r["nin"]),
                                     P_mean=p.mean(), P_median=np.median(p), P_p5=np.percentile(p, 5),
                                     PR_mean=precision_ratio(ds, dim, sz, i).mean(),
                                     PR_median=np.median(precision_ratio(ds, dim, sz, i)),
                                     H_mean=h.mean(), H_pos=100 * (h > 0).mean(),
                                     level=col(ds, dim, sz, i, "level").mean(),
                                     visited=col(ds, dim, sz, i, "visited").mean(),
                                     time_ms=col(ds, dim, sz, i, "time_us").mean() / 1e3))
    os.makedirs(FIGURES, exist_ok=True)
    with open(os.path.join(FIGURES, "summary.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for row in rows:
            wr.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()})
    print("  wrote figures/summary.csv")

    tex = [r"% generated by plots.py -- \usepackage{booktabs}",
           r"\begin{table*}[t]", r"\centering\small",
           r"\caption{Means over the 10,000 queries of each setting: precision $P$ (mean and median), precision ratio "
           r"$PR$, Shannon entropy $H$ (bits) and share of queries with $H>0$, returned level, number of nodes "
           r"visited and search time (ms).}",
           r"\label{tab:summary}",
           r"\begin{tabular}{llllrrrrrrrr}", r"\toprule",
           r"Dataset & Dim. & Size & Index & $P$ & med.\ $P$ & $PR$ & $H$ & $H>0$ (\%) & Level & Visited & Time \\",
           r"\midrule"]
    last = None
    for row in rows:
        key = (row["dataset"], row["dim"], row["size"])
        if last is not None and key[:2] != last[:2]:
            tex.append(r"\midrule")
        new_group = last is None or key[:2] != last[:2]
        lab = (DS_LABEL[row["dataset"]] if new_group else "", row["dim"].upper() if new_group else "",
               row["size"].replace("%", r"\%") if key != last else "")
        last = key
        tex.append(f"{lab[0]} & {lab[1]} & {lab[2]} & {row['index']} & {row['P_mean']:.3f} & {row['P_median']:.3f} & "
                   f"{row['PR_mean']:.2f} & {row['H_mean']:.2f} & {row['H_pos']:.1f} & {row['level']:.2f} & "
                   f"{row['visited']:.1f} & {row['time_ms']:.3f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(FIGURES, "table_summary.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("  wrote figures/table_summary.tex")


if __name__ == "__main__":
    print("results from", os.path.normpath(RESULTS))
    fig_precision()
    fig_precision_box()
    fig_pr_elements()
    fig_entropy()
    fig_efficiency()
    for s in SIZES:
        fig_levels(s)
    summary()
    print("done; figures in", os.path.normpath(FIGURES))