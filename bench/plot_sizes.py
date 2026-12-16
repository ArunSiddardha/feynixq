"""Draw results/code_sizes.png from results/long_runs_{3,5,7}.json."""
import json, math, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
INK, SUB, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 13, "text.color": INK})
fig, axes = plt.subplots(1, 3, figsize=(12, 6.75), sharey=True, dpi=160)
fig.subplots_adjust(left=0.07, right=0.97, top=0.70, bottom=0.18, wspace=0.1)
for ax, d in zip(axes, (3, 5, 7)):
    rows = json.loads((ROOT / "results" / f"long_runs_{d}.json").read_text())["rows"]
    x = [r["rounds"] for r in rows]
    for key, col, name in (("repeated", ORANGE, "Same small error every round"), ("random", BLUE, "Random flips")):
        ax.errorbar(x, [100 * r[key] for r in rows], yerr=[196 * r[key + "_err"] for r in rows], fmt="-o", lw=2, ms=8, color=col, mec="white", mew=1.5, label=name)
    r = rows[-1]
    ax.annotate(f"{100*r['repeated']:.1f}% and {100*r['random']:.1f}%", (48, 100 * r["repeated"]), (49, 100 * r["repeated"] + 0.9), ha="right", fontsize=12.5)
    ax.set_title(f"{d*d} data qubits", loc="left", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlim(4, 50); ax.set_ylim(0, 21); ax.set_xticks([8, 16, 24, 48]); ax.set_yticks([0, 5, 10, 15, 20], ["0%", "5%", "10%", "15%", "20%"])
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0, colors=SUB)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color(GRID); ax.set_xlabel("Rounds", color=SUB)
fig.text(0.07, 0.93, "In the larger codes, repeated errors act like random ones", fontsize=21, fontweight="bold")
fig.text(0.07, 0.885, "Chance that the stored bit is wrong. Each qubit has a 1% error per round.", fontsize=14, color=SUB)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 0.865), ncol=2, frameon=False, fontsize=13)
fig.text(0.07, 0.04, "FeynixQ, exact method for repeated errors (600,000 to 1,000,000 runs per point); Stim for random flips (4,000,000 runs per point).\nCheck readings are also wrong 1% of the time. Bars show 95% ranges; most are smaller than the dots. Labels give round 48.", fontsize=10.5, color=SUB)
fig.savefig(ROOT / "results" / "code_sizes.png")
