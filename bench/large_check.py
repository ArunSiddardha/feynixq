"""Compare with Qiskit at 20 qubits, then run 24 and 26 qubits and check the norm."""
import pathlib, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import mlx.core as mx, numpy as np
from qiskit.quantum_info import Statevector
from feynixq import simulate, probabilities
from test_sim import random_pair
o, r = random_pair(20, 200, 1)
print("20 qubits, 200 gates, largest amplitude difference from Qiskit:", float(np.abs(np.asarray(simulate(o)) - Statevector(r).data).max()))
for n in (24, 26):
    o, _ = random_pair(n, 100, 2); t = time.time(); s = simulate(o, eval_every=2); dt = time.time() - t
    print(f"{n} qubits, 100 gates: {dt:.2f} s, total probability {float(probabilities(s).sum()):.6f}, peak GPU memory {mx.get_peak_memory()/1e9:.1f} GB")
