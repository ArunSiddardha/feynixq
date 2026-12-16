"""Make a three-qubit entangled state, then protect a bit with the surface code."""
from collections import Counter

from feynixq import Circuit, sample, simulate
from feynixq.surface import logical_errors

ghz = Circuit(3).gate("h", 0).cx(0, 1).cx(1, 2)
counts = Counter(format(k, "03b") for k in sample(simulate(ghz), shots=1000, seed=1).tolist())
print("Three entangled qubits, 1000 measurements:", dict(sorted(counts.items())))

shots = 20_000
for noise, name in (("pauli", "random flips"), ("coherent", "same error every round")):
    wrong = logical_errors(shots, rounds=16, p=0.01, noise=noise, seed=1)
    print(f"Surface code, 16 rounds, {name}: {100 * wrong / shots:.1f}% wrong")
