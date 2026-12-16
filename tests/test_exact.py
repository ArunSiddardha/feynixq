import itertools
import math

import mlx.core as mx
import numpy as np
import pytest

from feynixq import exact
from feynixq import surface as sf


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
