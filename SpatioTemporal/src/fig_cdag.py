import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
N = 16

def cdag_levels(c):
    levels = [{(0, N)}]
    while True:
        nxt = set()
        for (a, m) in levels[-1]:
            if m <= 1:
                continue
            d = m // (2 * (c - 1))
            h = (m + 1) // 2
            nxt.add((a, h)); nxt.add((a + h, m - h))
            for j in range(1, c - 1):
                nxt.add((a + j * d, h))
        if not nxt:
            break
        levels.append(nxt)
    return levels

def is_tree(a, m):
    return a % m == 0

def draw(ax, c, Q, title):
    lv = cdag_levels(c)
    y = 0.0
    ret = None
    for l, nodes in enumerate(lv):
        m = next(iter(nodes))[1]
        rows = {}
        for (a, mm) in sorted(nodes):
            # row 0: Tree nodes; augmented nodes in further rows so that nodes in a row do not overlap
            if is_tree(a, mm):
                r = 0
            else:
                r = 1
                while any(not (a + mm <= b or b + mm <= a) for b in rows.get(r, [])):
                    r += 1
            rows.setdefault(r, []).append(a)
        nrows = max(rows) + 1
        for r, starts in rows.items():
            for a in starts:
                yy = y - r * 0.62
                ax.add_patch(Rectangle((a + 0.06, yy), m - 0.12, 0.48, facecolor=BLUE if r == 0 else ORANGE,
                                       edgecolor="white", lw=0.3, alpha=0.9))
                if Q[0] >= a and Q[1] <= a + m:
                    ret = (a, m, yy)
        ax.text(-0.4, y + 0.24, f"{l}", ha="right", va="center", fontsize=6)
        y -= nrows * 0.62 + 0.35
    a, m, yy = ret
    ax.add_patch(Rectangle((a + 0.06, yy), m - 0.12, 0.48, facecolor="none", edgecolor="black", lw=1.1))
    ax.add_patch(Rectangle((0.06, 0.0), N - 0.12, 0.48, facecolor="none", edgecolor="black", lw=0.9, ls=(0, (2, 1.5))))
    ax.axvspan(Q[0], Q[1], color="#303030", alpha=0.10, lw=0)
    ax.set_xlim(-1.3, N + 0.2); ax.set_ylim(y + 0.2, 1.0)
    ax.set_xticks(range(0, N + 1, 4)); ax.tick_params(axis="x", labelsize=6, length=2, pad=1)
    for s in ["left", "right", "top"]:
        ax.spines[s].set_visible(False)
    ax.set_yticks([])
    ax.set_title(title, pad=2, fontsize=7)
    return ret

if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "figures", "fig_cdag_example")
    Q = (5, 9)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.95), gridspec_kw={"width_ratios": [1, 1]})
    for ax, c in zip(axes, [3, 5]):
        r = draw(ax, c, Q, f"{c}-DAG")
        print(c, "returns", (r[0], r[0] + r[1]))
    axes[0].text(-1.3, 0.75, "level", fontsize=6, ha="left")
    from matplotlib.patches import Patch
    h = [Patch(color=BLUE, label="node of the Tree"), Patch(color=ORANGE, label="node added by the $c$-DAG"),
         Patch(facecolor="#303030", alpha=0.10, label="query $Q=[5,9)$"),
         Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="black", lw=0.9, ls=(0, (2, 1.5)), label="returned by the Tree"),
         Rectangle((0, 0), 1, 1, facecolor="none", edgecolor="black", lw=1.1, label="returned by the $c$-DAG")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=6, handlelength=1.6, bbox_to_anchor=(0.5, -0.02))
    for ax in axes: ax.set_xlabel("coordinate", fontsize=6, labelpad=0)
    fig.subplots_adjust(wspace=0.08, left=0.02, right=0.99, top=0.9, bottom=0.2)
    fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=250)
