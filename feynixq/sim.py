"""State-vector simulation of qubits on an Apple GPU, using MLX.

Qubit 0 is the least significant bit of the state index, as in Qiskit.
Amplitudes are complex64, so n qubits need 8 * 2**n bytes plus working space.
"""
import math

import mlx.core as mx
import numpy as np

_S = 1 / math.sqrt(2)
_FIXED = {
    "h": [[_S, _S], [_S, -_S]],
    "x": [[0, 1], [1, 0]],
    "y": [[0, -1j], [1j, 0]],
    "z": [[1, 0], [0, -1]],
    "s": [[1, 0], [0, 1j]],
    "t": [[1, 0], [0, complex(_S, _S)]],
}


def _rotation(name, a):
    c, s = math.cos(a / 2), math.sin(a / 2)
    if name == "rx":
        return [[c, -1j * s], [-1j * s, c]]
    if name == "ry":
        return [[c, -s], [s, c]]
    return [[complex(c, -s), 0], [0, complex(c, s)]]


class Circuit:
    def __init__(self, n):
        if n < 1:
            raise ValueError("a circuit needs at least one qubit")
        self.n, self.ops = n, []

    def _check(self, *qs):
        if len(set(qs)) != len(qs) or any(not 0 <= q < self.n for q in qs):
            raise ValueError(f"bad qubits {qs} for a {self.n}-qubit circuit")

    def gate(self, name, q):
        self._check(q)
        self.ops.append(("u", _FIXED[name], q))
        return self

    def rot(self, name, angle, q):
        if name not in ("rx", "ry", "rz"):
            raise ValueError(f"unknown rotation {name}")
        self._check(q)
        self.ops.append(("u", _rotation(name, angle), q))
        return self

    def cx(self, control, target):
        self._check(control, target)
        self.ops.append(("cx", control, target))
        return self

    def cz(self, a, b):
        self._check(a, b)
        self.ops.append(("cz", a, b))
        return self


def _apply_1q(state, u, q):
    v = state.reshape(-1, 2, 1 << q)
    a, b = v[:, 0], v[:, 1]
    (u00, u01), (u10, u11) = u
    c = lambda z: mx.array(z, dtype=mx.complex64)
    return mx.stack([c(u00) * a + c(u01) * b, c(u10) * a + c(u11) * b], axis=1).reshape(-1)


def _split(state, a, b):
    hi, lo = max(a, b), min(a, b)
    return state.reshape(-1, 2, 1 << (hi - lo - 1), 2, 1 << lo)


def _apply_cx(state, control, target):
    v = _split(state, control, target)
    ctrl, tgt = (1, 3) if control > target else (3, 1)
    off, on = mx.split(v, 2, axis=ctrl)
    t0, t1 = mx.split(on, 2, axis=tgt)
    return mx.concatenate([off, mx.concatenate([t1, t0], axis=tgt)], axis=ctrl).reshape(-1)


def _apply_cz(state, a, b):
    v = _split(state, a, b)
    off, on = mx.split(v, 2, axis=1)
    o0, o1 = mx.split(on, 2, axis=3)
    return mx.concatenate([off, mx.concatenate([o0, -o1], axis=3)], axis=1).reshape(-1)


def simulate(circuit, eval_every=8):
    """Run the circuit from |0...0> and return the final state as an MLX array."""
    state = mx.concatenate([mx.array([1], dtype=mx.complex64), mx.zeros((1 << circuit.n) - 1, dtype=mx.complex64)])
    for i, op in enumerate(circuit.ops, 1):
        if op[0] == "u":
            state = _apply_1q(state, op[1], op[2])
        elif op[0] == "cx":
            state = _apply_cx(state, op[1], op[2])
        else:
            state = _apply_cz(state, op[1], op[2])
        if i % eval_every == 0:
            mx.eval(state)
    mx.eval(state)
    return state


def probabilities(state):
    return mx.square(mx.abs(state))


def sample(state, shots, seed=0):
    """Measure every qubit `shots` times. Returns integers, qubit 0 in the lowest bit."""
    p = np.asarray(probabilities(state), dtype=np.float64)
    return np.random.default_rng(seed).choice(p.size, size=shots, p=p / p.sum())
