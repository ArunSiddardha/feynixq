import itertools
import math

import mlx.core as mx
import numpy as np
import pytest

from feynixq import exact
from feynixq import surface as sf
from feynixq.sim import _apply_1q, _rotation


def close(a, b, shots):
    m = (a + b) / (2 * shots)
    return abs(a - b) / shots <= 4.5 * math.sqrt(2 * max(m * (1 - m), 1 / shots) / shots)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_code_is_valid(d):
    c = exact.Code(d)
    assert len(c.x) == len(c.z) == (d * d - 1) // 2
    even = lambda a, b: len(set(a) & set(b)) % 2 == 0
    assert all(even(a, b) for a, b in itertools.product(c.x, c.z))
    assert all(even(a, c.logical_x) for a in c.z) and all(even(a, c.logical_z) for a in c.x)
    assert not even(c.logical_x, c.logical_z)


@pytest.mark.parametrize("d", [3, 5])
def test_every_syndrome_appears_once_with_total_probability_one(d):
    c = exact.Code(d)
    rng = np.random.default_rng(d)
    for _ in range(4):
        plus, minus, strings = exact.tables(c, 0.5, c.sign_frame(rng.integers(0, 2, len(c.x))))
        syndrome = sum(exact._parity(strings, q).astype(int) << k for k, q in enumerate(c.z))
        assert sorted(syndrome) == list(range(2 ** len(c.z)))
        for lam in (plus, minus):
            assert abs((np.abs(lam) ** 2).sum() - 1) < 1e-5


@pytest.mark.parametrize("seed", range(16))
def test_tables_match_the_full_state_for_distance_3(seed):
    """Apply errors and checks to the 512-amplitude state and compare the two amplitudes."""
    c, rng, theta = exact.Code(3), np.random.default_rng(seed), 0.7
    signs = rng.integers(0, 2, 4)
    idx = np.arange(512)
    par = lambda q: (np.bitwise_count(idx & sum(1 << i for i in q)) & 1).astype(int)

    def logical(sign):
        v = np.zeros(512, dtype=complex)
        v[0] = 1
        lx = idx ^ sum(1 << i for i in c.logical_x)
        for q, s in zip(c.x, signs):
            v = v + (-1) ** s * v[idx ^ sum(1 << i for i in q)]
        z_lx = (-1) ** sum(int(q in c.logical_x) for q in c.sign_frame(signs))
        v = v + sign * z_lx * v[lx]
        return v / np.linalg.norm(v)

    plus, minus, strings = exact.tables(c, theta, c.sign_frame(signs))
    for lam, v in ((plus, logical(1)), (minus, logical(-1))):
        out = np.asarray(sf._rx_all(mx.array(v[None].astype(np.complex64)), theta))[0]
        for k, e in enumerate(strings):
            keep = np.ones(512, dtype=bool)
            for q in c.z:
                keep &= par(q) == int(exact._parity(strings[k : k + 1], q)[0])
            frame = np.ones(512)
            for q in c.sign_frame(signs):
                frame *= 1 - 2 * (idx >> q & 1)
            target = (frame * v)[idx ^ int(e)] * frame
            assert abs(np.vdot(target, out * keep) - lam[k]) < 1e-5


@pytest.mark.parametrize("p,rounds", [(0.02, 4), (0.06, 3)])
def test_distance_3_statistics_match_the_state_vector_run(p, rounds):
    shots = 96_000
    c = exact.Code(3)
    # the two modules number the checks differently, so compare totals and logical failures
    f, err = exact.failures(c, shots, rounds, p, seed=1, patterns=960)
    g = sf.logical_errors(shots, rounds, p, "coherent", seed=2) / shots
    assert abs(f - g) < 4.5 * math.hypot(err, math.sqrt(g * (1 - g) / shots))
    det, _, _ = exact.sample(c, shots, rounds, p, seed=3, patterns=960)
    ref = sf.detectors(*sf.run(shots, rounds, p, "coherent", seed=4))
    a, b = det.sum(axis=1), ref.sum(axis=1)
    assert abs(a.mean() - b.mean()) < 5 * math.sqrt((a.var() + b.var()) / shots)


def test_bad_distance_is_rejected():
    with pytest.raises(ValueError):
        exact.Code(4)


def _odd(n, qubits):
    """1.0 where the given bits of the state index have odd parity."""
    idx, out = mx.arange(1 << n, dtype=mx.uint32), mx.zeros(1 << n, dtype=mx.uint32)
    for q in qubits:
        out = out ^ ((idx >> q) & 1)
    return out.astype(mx.float32)


def _norm2(v):
    return float(mx.sum(mx.square(mx.abs(v))))


@pytest.mark.parametrize("seed", range(4))
def test_distance_5_matches_a_full_25_qubit_state(seed):
    """Follow three rounds on all 2**25 amplitudes and compare every branch probability."""
    c, rng, p = exact.Code(5), np.random.default_rng(seed), 0.08
    theta = 2 * math.asin(math.sqrt(p))
    signs = rng.integers(0, 2, len(c.x))
    plus, minus, strings = exact.tables(c, theta, c.sign_frame(signs))

    v = mx.concatenate([mx.array([1], dtype=mx.complex64), mx.zeros((1 << c.n) - 1, dtype=mx.complex64)])
    idx = mx.arange(1 << c.n, dtype=mx.uint32)
    for q, s in zip(c.x, signs):
        v = (v + (-1) ** int(s) * v[idx ^ sum(1 << i for i in q)]) / math.sqrt(2)
        mx.eval(v)
    assert abs(_norm2(v) - 1) < 1e-4

    u, total = np.full(2, math.sqrt(0.5), dtype=complex), 0
    weight = (np.abs(plus) ** 2 + np.abs(minus) ** 2).astype(np.float64)
    for _ in range(3):
        k = int(rng.choice(len(weight), p=weight / weight.sum()))
        for q in range(c.n):
            v = _apply_1q(v, _rotation("rx", theta), q)
        mx.eval(v)
        total ^= int(strings[k])
        for q in c.z:
            odd = _odd(c.n, q)
            v = v * (odd if (total & sum(1 << i for i in q)).bit_count() % 2 else 1 - odd)
            mx.eval(v)
        u = u * np.array([plus[k], minus[k]])
        want, got = (np.abs(u) ** 2).sum(), _norm2(v)
        assert got == pytest.approx(want, rel=1e-3)
        v, u = v / math.sqrt(got), u / math.sqrt(want)

    one = abs(u[0] - u[1]) ** 2 / 2
    if (total & sum(1 << i for i in c.logical_z)).bit_count() % 2:
        one = 1 - one
    assert _norm2(v * _odd(c.n, c.logical_z)) == pytest.approx(one, abs=1e-4)
