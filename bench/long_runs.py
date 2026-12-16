"""Does the gap between repeated and random errors grow with rounds? Usage: long_runs.py DISTANCE"""
import json, pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from feynixq import exact

d, P = int(sys.argv[1]), 0.01
shots, patterns = {3: (1_000_000, 2000), 5: (1_000_000, 2000), 7: (600_000, 150)}[d]
code, rows, t = exact.Code(d), [], time.time()
for i, rounds in enumerate((8, 16, 24, 48)):
    f, e = exact.failures(code, shots, rounds, P, seed=7000 * d + i, patterns=patterns)
    g, h = exact.random_failures(code, 4_000_000, rounds, P, seed=7000 * d + i + 500)
    rows.append({"rounds": rounds, "repeated": f, "repeated_err": e, "random": g, "random_err": h})
    print(f"d={d} rounds={rounds} repeated {f:.5f}+-{e:.5f} random {g:.5f}+-{h:.5f} ratio {f/g:.3f} {time.time()-t:.0f}s", flush=True)
    (ROOT / "results" / f"long_runs_{d}.json").write_text(json.dumps({"distance": d, "p": P, "shots": shots, "patterns": patterns, "rows": rows}, indent=1))
