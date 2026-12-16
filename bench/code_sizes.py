"""Failure rate against error rate for distances 3, 5, 7. Usage: code_sizes.py DISTANCE"""
import json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feynixq import exact

d = int(sys.argv[1])
ROUNDS = 8
shots, patterns = {3: (1_000_000, 2000), 5: (1_000_000, 2000), 7: (600_000, 150)}[d]
code, rows, t = exact.Code(d), [], time.time()
for i, p in enumerate((0.01, 0.015, 0.02, 0.025, 0.03, 0.035)):
    f, e = exact.failures(code, shots, ROUNDS, p, seed=1000 * d + i, patterns=patterns)
    g, h = exact.random_failures(code, 4_000_000, ROUNDS, p, seed=1000 * d + i + 500)
    rows.append({"p": p, "repeated": f, "repeated_err": e, "random": g, "random_err": h})
    print(f"d={d} p={p:.3f} repeated {f:.5f}+-{e:.5f} random {g:.5f}+-{h:.5f} ratio {f/g:.2f} {time.time()-t:.0f}s", flush=True)
    (ROOT / "results" / f"code_size_{d}.json").write_text(json.dumps({"distance": d, "rounds": ROUNDS, "shots": shots, "patterns": patterns, "random_shots": 4_000_000, "rows": rows}, indent=1))
