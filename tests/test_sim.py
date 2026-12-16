import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from feynixq import Circuit, probabilities, sample, simulate


def random_pair(n, depth, seed):
    """The same random circuit for this simulator and for Qiskit."""
    r = random.Random(seed)
    ours, ref = Circuit(n), QuantumCircuit(n)
    for _ in range(depth):
        k = r.random()
        if n == 1 or k < 0.3:
            g, q = r.choice("hxyzst"), r.randrange(n)
            ours.gate(g, q)
            getattr(ref, g)(q)
        elif k < 0.6:
            g, q, a = r.choice(["rx", "ry", "rz"]), r.randrange(n), r.uniform(-math.pi, math.pi)
            ours.rot(g, a, q)
            getattr(ref, g)(a, q)
        else:
            g, (a, b) = r.choice(["cx", "cz"]), r.sample(range(n), 2)
            getattr(ours, g)(a, b)
            getattr(ref, g)(a, b)
    return ours, ref


@pytest.mark.parametrize("seed", range(200))
def test_amplitudes_match_qiskit(seed):
    n = 1 + seed % 10
    ours, ref = random_pair(n, 60, seed)
    np.testing.assert_allclose(np.asarray(simulate(ours)), Statevector(ref).data, atol=1e-5)


def test_ghz_only_gives_all_zeros_or_all_ones():
    c = Circuit(12).gate("h", 0)
    for q in range(11):
        c.cx(q, q + 1)
    s = simulate(c)
    assert set(sample(s, 1000)) == {0, 2**12 - 1}
    assert abs(float(probabilities(s).sum()) - 1) < 1e-5


def test_bad_qubits_are_rejected():
    with pytest.raises(ValueError):
        Circuit(2).cx(1, 1)
    with pytest.raises(ValueError):
        Circuit(2).gate("h", 2)
