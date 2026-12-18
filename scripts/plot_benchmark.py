"""Draw the Phase 6 graphs from a benchmark CSV (scripts/benchmark.py).

Writes three PNG files next to the CSV:
  speedup.png     speedup vs cores, one panel per dataset (MPI, OpenMP, hybrid, ideal)
  efficiency.png  parallel efficiency vs cores, one panel per dataset
  breakdown.png   where the training time goes (user step, movie step, communication)
                  for the largest dataset
Values are medians over repeats; speedup is against the 1x1 parallel run.

Usage:  python scripts/plot_benchmark.py results/bench.csv
Needs matplotlib (pip install matplotlib).
"""
import csv
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Default validated palette (light surface), fixed order: slot 1 MPI, slot 2 OpenMP, slot 3 hybrid.
MPI, OMP, HYB = "#257de0", "#f47230", "#00b894"
IDEAL, TEXT, TEXT2, GRID = "#9c9c9c", "#1a1a1a", "#5c5c5c", "#e6e6e6"
HYB_TEXT = "#5c5c5c"  # hybrid tags use the secondary text ink, not the series color
STACK = [("user_s", "User step", MPI), ("movie_s", "Movie step", OMP), ("comm_s", "Communication", HYB)]


def load(path):
    groups = {}
    for r in csv.DictReader(open(path)):
        if r["engine"] != "parallel":
            continue
        key = (r["dataset"], int(r["ratings"]), int(r["processes"]), int(r["threads"]))
        groups.setdefault(key, []).append(r)
    med = {}
    for key, rows in groups.items():
        med[key] = {f: statistics.median(float(r[f]) for r in rows) for f in ("total_s", "user_s", "movie_s",
                                                                           "comm_s")}
    return med


def style(ax):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def series(med, name, ratings, which):
    """Points (cores, value-key) for MPI-only (p x 1), OpenMP-only (1 x t) or hybrid settings."""
    pts = []
    for (d, n, p, t) in med:
        if d != name or n != ratings:
            continue
        if (which == "mpi" and t == 1) or (which == "omp" and p == 1) or (which == "hyb" and p > 1 and t > 1):
            pts.append((p * t, p, t))
    return sorted(pts)


def scaling_figure(med, datasets, metric, path):
    fig, axes = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), sharey=True, squeeze=False)
    top = 0
    ends = []  # end-of-line labels, placed after the y range is known
    for ax, (ratings, name) in zip(axes[0], datasets):
        style(ax)
        base = med.get((name, ratings, 1, 1))
        if not base:
            ax.set_title(f"{name}: no 1x1 run", fontsize=10, color=TEXT)
            continue

        def value(p, t):
            sp = base["total_s"] / med[(name, ratings, p, t)]["total_s"]
            return sp if metric == "speedup" else sp / (p * t)

        cores_all = sorted({c for c, _, _ in series(med, name, ratings, "mpi") + series(med, name, ratings, "omp")})
        if metric == "speedup":
            ax.plot(cores_all, cores_all, color=IDEAL, linewidth=1.2, linestyle=(0, (4, 3)), label="Ideal")
        else:
            ax.axhline(1.0, color=IDEAL, linewidth=1.2, linestyle=(0, (4, 3)), label="Ideal")
        for which, color, label, marker, short in (("mpi", MPI, "MPI processes (p x 1)", "o", "MPI"),
                                                   ("omp", OMP, "OpenMP threads (1 x t)", "s", "OpenMP")):
            pts = series(med, name, ratings, which)
            xs = [c for c, _, _ in pts]
            ys = [value(p, t) for _, p, t in pts]
            ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, label=label, zorder=3)
            top = max(top, max(ys, default=0))
            if pts:
                text = short + " " + (f"{ys[-1]:.2f}x" if metric == "speedup" else f"{ys[-1]:.0%}")
                ends.append((ax, xs[-1], ys[-1], text))
        hyb = series(med, name, ratings, "hyb")
        if hyb:
            ax.scatter([c for c, _, _ in hyb], [value(p, t) for _, p, t in hyb], s=60, marker="D", color=HYB,
                       edgecolors="white", linewidths=1.5, label="Hybrid (p x t)", zorder=4)
            for c, p, t in hyb:
                # Tag to the lower left of the diamond, clear of the lines that pass through x = c.
                ax.annotate(f"{p}x{t}", (c, value(p, t)), xytext=(-7, -9), textcoords="offset points",
                            ha="right", va="top", fontsize=8, color=HYB_TEXT)
        ax.set_title(f"{name}  ({ratings:,} ratings)", fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlabel("Cores used (processes x threads)", fontsize=9, color=TEXT2)
        ax.set_xticks(cores_all)
        ax.set_xlim(0.5, max(cores_all) + 3.2)  # room for the end labels
    axes[0][0].set_ylabel("Speedup vs 1 x 1" if metric == "speedup" else "Efficiency (speedup / cores)",
                          fontsize=9, color=TEXT2)
    if metric == "speedup":
        ymax = top * 1.3  # the ideal line runs off the top; the measured curves keep the room
    else:
        ymax = 1.12
        for ax in axes[0]:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0][0].set_ylim(0, ymax)
    # End labels: spread any two in one panel that would overlap.
    gap = ymax * 0.055
    for ax in axes[0]:
        mine = sorted((e for e in ends if e[0] is ax), key=lambda e: e[2])
        placed = []
        for _, x, y, text in mine:
            ly = max(y, placed[-1] + gap) if placed else y
            placed.append(ly)
            ax.annotate(text, (x, y), xytext=(x + 0.35, ly), textcoords="data", va="center", fontsize=8.5,
                        color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    title = "Training speedup" if metric == "speedup" else "Parallel efficiency"
    fig.suptitle(title, x=0.01, y=1.1, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def breakdown_figure(med, datasets, path):
    ratings, name = datasets[-1]  # largest dataset
    keys = sorted((k for k in med if k[0] == name and k[1] == ratings), key=lambda k: (k[2] * k[3], k[2]))
    labels = [f"{p}x{t}" for _, _, p, t in keys]
    fig, ax = plt.subplots(figsize=(max(6, 0.75 * len(keys) + 2), 4))
    style(ax)
    bottom = [0.0] * len(keys)
    for field, label, color in STACK:
        vals = [med[k][field] for k in keys]
        # White edges give the 2px gap between stacked segments.
        ax.bar(labels, vals, bottom=bottom, color=color, width=0.62, edgecolor="white", linewidth=1.5, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for i, k in enumerate(keys):
        ax.annotate(f"{med[k]['total_s']:.2f}s", (i, bottom[i]), xytext=(0, 4), textcoords="offset points",
                    ha="center", fontsize=8.5, color=TEXT)
    ax.set_ylabel("Seconds (10 iterations)", fontsize=9, color=TEXT2)
    ax.set_xlabel("Processes x threads", fontsize=9, color=TEXT2)
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
    ax.set_title(f"Where training time goes: {name} ({ratings:,} ratings)", fontsize=12, fontweight="bold",
                 color=TEXT, loc="left")
    fig.text(0.01, -0.02, "Stacked parts add up to less than the total: the rest is the error check and "
             "time outside the timed steps.", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python scripts/plot_benchmark.py results/bench.csv")
    path = Path(sys.argv[1])
    med = load(path)
    datasets = sorted({(n, d) for d, n, _, _ in med})
    if not datasets:
        raise SystemExit("no parallel runs in " + str(path))
    out = path.parent
    scaling_figure(med, datasets, "speedup", out / "speedup.png")
    scaling_figure(med, datasets, "efficiency", out / "efficiency.png")
    breakdown_figure(med, datasets, out / "breakdown.png")
    print(f"wrote {out / 'speedup.png'}, {out / 'efficiency.png'}, {out / 'breakdown.png'}")


if __name__ == "__main__":
    main()
