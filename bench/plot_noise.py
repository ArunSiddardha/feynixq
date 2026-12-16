"""Draw results/repeated_error.png from results/compare_noise.json."""
import json, math, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
d = json.loads((ROOT / "results" / "compare_noise.json").read_text())
rows, n, p = d["by_rounds"], d["shots"], d["by_rounds"][0]["p"]
x = [r["rounds"] for r in rows]
INK, SUB, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 13, "text.color": INK})
fig, axes = plt.subplots(1, 2, figsize=(12, 6.75), sharey=True, dpi=160)
fig.subplots_adjust(left=0.07, right=0.97, top=0.70, bottom=0.17, wspace=0.08)
fine = [i / 10 for i in range(0, 241)]
half = math.asin(math.sqrt(p))
L, R = axes
L.plot(fine, [100 * math.sin(t * half) ** 2 for t in fine], color=ORANGE, lw=2)
L.plot(fine, [50 * (1 - (1 - 2 * p) ** t) for t in fine], color=BLUE, lw=2)
for key, col in (("coherent", ORANGE), ("pauli", BLUE)):
    L.plot(x, [100 * r["bare_" + key] for r in rows], "o", ms=8, color=col, mec="white", mew=1.5)
    R.plot([0] + x, [0] + [100 * r[key] / n for r in rows], "-o", lw=2, ms=8, color=col, mec="white", mew=1.5, label={"coherent": "Same small error every round", "pauli": "Random flips"}[key])
for ax, t in ((L, "One unprotected qubit"), (R, "One protected qubit (surface code, 9 data qubits)")):
    ax.set_title(t, loc="left", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlim(0, 25); ax.set_ylim(0, 104); ax.set_xticks([0, 4, 8, 12, 16, 20, 24]); ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True); ax.tick_params(length=0, colors=SUB)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.spines["bottom"].set_color(GRID); ax.set_xlabel("Rounds", color=SUB)
at = {r["rounds"]: r for r in rows}
L.annotate(f"{100*at[16]['bare_coherent']:.1f}% at 16", (16, 99), (18.4, 96), fontsize=12.5)
L.annotate(f"{100*at[16]['bare_pauli']:.1f}%", (16, 100*at[16]['bare_pauli']), (15.2, 100*at[16]['bare_pauli'] + 5), fontsize=12.5)
R.annotate(f"{100*at[16]['coherent']/n:.1f}% and {100*at[16]['pauli']/n:.1f}% at round 16", (16, 6), (10.6, 13), fontsize=12.5)
fig.text(0.07, 0.93, "Error correction stops a repeated small error from building up", fontsize=21, fontweight="bold")
fig.text(0.07, 0.885, f"Chance that the stored bit is wrong. Each qubit has a {100*p:.0f}% error per round.", fontsize=14, color=SUB)
h, l = R.get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 0.865), ncol=2, frameon=False, fontsize=13)
fig.text(0.07, 0.04, f"FeynixQ simulation, {n:,} runs per point on the right; check readings are also wrong {100*p:.0f}% of the time. Left: exact values.\nThe orange curve falls after round 16 because the same error keeps turning the qubit, past fully flipped and back.", fontsize=10.5, color=SUB)
fig.savefig(ROOT / "results" / "repeated_error.png")
