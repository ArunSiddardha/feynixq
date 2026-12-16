"""Failure rate for random and coherent errors, with and without error correction.

Writes results/compare_noise.json. The unprotected qubit is simulated with FeynixQ too
(coherent) or sampled (random), and both are checked against the exact formulas.
"""
import json, math, pathlib, sys, time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feynixq import Circuit, probabilities, simulate
from feynixq import surface as sf

SHOTS = 200_000
out = {"shots": SHOTS, "by_rounds": [], "by_p": []}
t0 = time.time()
def bare(rounds, p, seed):
    # One unprotected qubit with the same error each round.
    theta = 2 * math.asin(math.sqrt(p))
    c = Circuit(1)
    for _ in range(rounds):
        c.rot("rx", theta, 0)
    coherent = float(probabilities(simulate(c))[1])
    assert abs(coherent - math.sin(rounds * theta / 2) ** 2) < 1e-4
    rng = np.random.default_rng(seed)
    random = float((rng.binomial(rounds, p, SHOTS) % 2).mean())
    exact = (1 - (1 - 2 * p) ** rounds) / 2
    assert abs(random - exact) < 5 * math.sqrt(exact * (1 - exact) / SHOTS) + 1e-9
    return {"bare_pauli": exact, "bare_coherent": coherent}


def point(rounds, p, seed):
    r = {"rounds": rounds, "p": p}
    for i, noise in enumerate(("pauli", "coherent")):
        r[noise] = sf.logical_errors(SHOTS, rounds, p, noise, seed * 10 + i)
    r.update(bare(rounds, p, seed))
    r["stim"] = sf.stim_logical_errors(SHOTS, rounds, p, seed * 10 + 5)
    print(f"rounds {rounds:3d} p {p:.3f}  random {r['pauli']/SHOTS:.5f}  stim {r['stim']/SHOTS:.5f}  coherent {r['coherent']/SHOTS:.5f}  ratio {r['coherent']/max(1,r['pauli']):.2f}  unprotected: random {r['bare_pauli']:.3f} coherent {r['bare_coherent']:.3f}  {time.time()-t0:.0f}s", flush=True)
    return r
for i, R in enumerate((1, 2, 4, 8, 12, 16, 24)):
    out["by_rounds"].append(point(R, 0.01, 100 + i))
for i, p in enumerate((0.002, 0.005, 0.01, 0.02, 0.04, 0.08)):
    out["by_p"].append(point(8, p, 200 + i))
(ROOT / "results" / "compare_noise.json").write_text(json.dumps(out, indent=1))
