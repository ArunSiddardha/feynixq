"""Distance-3 surface code memory experiment with random or coherent errors.

Nine data qubits, numbered row by row:

    0 1 2
    3 4 5
    6 7 8

One shot: prepare |000000000> (logical 0), repeat `rounds` times
  1. error on every data qubit, either
       "pauli":    X with probability p, or
       "coherent": RX(theta) with sin(theta / 2)**2 = p, the same way every time
  2. measure the 4 X checks, then the 4 Z checks; each Z result is misread with probability p
then measure all data qubits in the Z basis.

Both errors flip a lone qubit with the same probability p. They differ only in that
coherent errors add as amplitudes and random errors add as probabilities.

The checks are applied as projections on the 9 data qubits. `full_round` runs the same
round as a 17-qubit circuit with 8 measurement qubits, and the tests confirm they agree.
"""
import math

import mlx.core as mx
import numpy as np

from .sim import _apply_1q, _apply_cx, _FIXED

N = 9
Z_CHECKS = ((0, 1, 3, 4), (4, 5, 7, 8), (2, 5), (3, 6))
X_CHECKS = ((1, 2, 4, 5), (3, 4, 6, 7), (0, 1), (7, 8))
LOGICAL_Z = (0, 1, 2)  # a row: flipped by a logical X, which runs down a column

_IDX = np.arange(1 << N, dtype=np.uint32)


def _mask(qubits):
    return sum(1 << q for q in qubits)


def _parity(values, mask):
    return np.bitwise_count(np.asarray(values) & mask) & 1


_Z_ODD = [mx.array(_parity(_IDX, _mask(c)).astype(np.float32)) for c in Z_CHECKS]
_X_PERM = [mx.array(_IDX ^ _mask(c)) for c in X_CHECKS]


def _norm2(v):
    return mx.sum(mx.square(mx.real(v)) + mx.square(mx.imag(v)), axis=1)


def _measure_x(state, k, u):
    flipped = state[:, _X_PERM[k]]
    plus = 0.5 * (state + flipped)
    p_plus = _norm2(plus)
    minus = u >= p_plus
    out = mx.where(minus[:, None], 0.5 * (state - flipped), plus)
    return out / mx.sqrt(_norm2(out))[:, None], minus


def _measure_z(state, k, u):
    odd = _Z_ODD[k]
    p_odd = _norm2(state * odd)
    one = u < p_odd
    out = state * mx.where(one[:, None], odd, 1 - odd)
    return out / mx.sqrt(_norm2(out))[:, None], one


def _rx_all(state, theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    b = state.shape[0]
    for q in range(N):
        v = state.reshape(b, -1, 2, 1 << q)
        state = (c * v - mx.array(1j * s, dtype=mx.complex64) * v[:, :, ::-1]).reshape(b, -1)
    return state


def run(shots, rounds, p, noise, seed=0, batch=16384):
    """Return (z_results, data_bits): shapes (shots, rounds, 4) and (shots, 9)."""
    if noise not in ("pauli", "coherent"):
        raise ValueError(f"unknown noise {noise!r}")
    if not 0 <= p <= 1:
        raise ValueError("p must be between 0 and 1")
    rng, zs, ds = np.random.default_rng(seed), [], []
    theta = 2 * math.asin(math.sqrt(p))
    for start in range(0, shots, batch):
        b = min(batch, shots - start)
        state = mx.zeros((b, 1 << N), dtype=mx.complex64)
        state[:, 0] = 1
        z = []
        for _ in range(rounds):
            if noise == "coherent":
                state = _rx_all(state, theta)
            else:
                flips = (rng.random((b, N)) < p) @ (1 << np.arange(N))
                state = mx.take_along_axis(state, mx.array((_IDX[None] ^ flips[:, None]).astype(np.uint32)), axis=1)
            for k in range(4):
                state, _ = _measure_x(state, k, mx.array(rng.random(b, dtype=np.float32)))
            row = []
            for k in range(4):
                state, one = _measure_z(state, k, mx.array(rng.random(b, dtype=np.float32)))
                row.append(one)
            z.append(mx.stack(row, axis=1))
            mx.eval(state, z[-1])
        zs.append(np.stack([np.asarray(r) for r in z], axis=1) ^ (rng.random((b, rounds, 4)) < p))
        prob = np.asarray(mx.square(mx.abs(state)), dtype=np.float64)
        cum = np.cumsum(prob, axis=1)
        pick = (cum < rng.random((b, 1)) * cum[:, -1:]).sum(axis=1)
        ds.append((pick[:, None] >> np.arange(N) & 1).astype(bool))
    return np.concatenate(zs), np.concatenate(ds)


def detectors(z, data):
    """Changes between neighbouring rounds, ending with the checks read off the data."""
    last = np.stack([data[:, list(c)].sum(axis=1) % 2 for c in Z_CHECKS], axis=1).astype(bool)
    full = np.concatenate([np.zeros_like(last)[:, None], z, last[:, None]], axis=1)
    return (full[:, 1:] ^ full[:, :-1]).reshape(len(z), -1)


def observable(data):
    return (data[:, list(LOGICAL_Z)].sum(axis=1) % 2).astype(bool)


def stim_circuit(rounds, p):
    """The random-error experiment in Stim, with detectors in the same order."""
    import stim

    c = stim.Circuit()
    c.append("R", range(N))

    def mpp(basis, checks, arg):
        for q in checks:
            t = []
            for i in q:
                t += [getattr(stim, f"target_{basis}")(i), stim.target_combiner()]
            c.append("MPP", t[:-1], arg)

    for r in range(rounds):
        c.append("X_ERROR", range(N), p)
        mpp("x", X_CHECKS, 0)
        mpp("z", Z_CHECKS, p)
        for k in range(4):
            c.append("DETECTOR", [stim.target_rec(k - 4)] + ([stim.target_rec(k - 12)] if r else []))
    c.append("M", range(N))
    for k, q in enumerate(Z_CHECKS):
        c.append("DETECTOR", [stim.target_rec(i - N) for i in q] + [stim.target_rec(k - 4 - N)])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - N) for i in LOGICAL_Z], 0)
    return c


def decoder(rounds, p):
    """Minimum-weight matching, built from the random-error model."""
    import pymatching

    return pymatching.Matching.from_detector_error_model(stim_circuit(rounds, p).detector_error_model(decompose_errors=True))


def logical_errors(shots, rounds, p, noise, seed=0):
    """How many shots end with the wrong logical value after decoding."""
    z, data = run(shots, rounds, p, noise, seed)
    guess = decoder(rounds, p).decode_batch(detectors(z, data))[:, 0].astype(bool)
    return int((guess ^ observable(data)).sum())


def stim_logical_errors(shots, rounds, p, seed=0):
    det, obs = stim_circuit(rounds, p).compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    return int((decoder(rounds, p).decode_batch(det)[:, 0].astype(bool) ^ obs[:, 0]).sum())


def full_round(state, theta, outcomes):
    """One coherent round as a 17-qubit circuit, keeping the branch with these outcomes.

    Qubits 0-8 are data, 9-12 measure X checks, 13-16 measure Z checks. Returns the
    data state (unnormalised, so its norm squared is the probability of the outcomes).
    """
    from .sim import _rotation

    s = mx.concatenate([state, mx.zeros((1 << 17) - (1 << N), dtype=mx.complex64)])
    for q in range(N):
        s = _apply_1q(s, _rotation("rx", theta), q)
    for k, c in enumerate(X_CHECKS):
        s = _apply_1q(s, _FIXED["h"], 9 + k)
        for q in c:
            s = _apply_cx(s, 9 + k, q)
        s = _apply_1q(s, _FIXED["h"], 9 + k)
    for k, c in enumerate(Z_CHECKS):
        for q in c:
            s = _apply_cx(s, q, 13 + k)
    anc = sum(int(b) << i for i, b in enumerate(outcomes))
    return s.reshape(-1, 1 << N)[anc]
