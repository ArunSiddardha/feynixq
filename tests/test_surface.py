import itertools
import math

import mlx.core as mx
import numpy as np
import pytest

from feynixq import surface as sf


def close(a, b, shots):
    """Two counts out of `shots` agree within 4.5 standard errors."""
    m = (a + b) / (2 * shots)
    return abs(a - b) / shots <= 4.5 * math.sqrt(2 * max(m * (1 - m), 1 / shots) / shots)


def test_checks_commute_and_logical_is_valid():
    for x, z in itertools.product(sf.X_CHECKS, sf.Z_CHECKS):
        assert len(set(x) & set(z)) % 2 == 0
    assert all(len(set(x) & set(sf.LOGICAL_Z)) % 2 == 0 for x in sf.X_CHECKS)
    assert len(set((0, 3, 6)) & set(sf.LOGICAL_Z)) == 1
    assert all(len(set((0, 3, 6)) & set(z)) % 2 == 0 for z in sf.Z_CHECKS)


def test_no_errors_means_no_detections():
    for noise in ("pauli", "coherent"):
        z, d = sf.run(500, 4, 0.0, noise)
        assert not sf.detectors(z, d).any() and not sf.observable(d).any()


@pytest.mark.parametrize("p,rounds", [(0.02, 3), (0.05, 5), (0.1, 4)])
def test_random_errors_match_stim(p, rounds):
    shots = 100_000
    z, d = sf.run(shots, rounds, p, "pauli", seed=5)
    ours = sf.detectors(z, d).sum(axis=0)
    det = sf.stim_circuit(rounds, p).compile_detector_sampler(seed=6).sample(shots)
    assert all(close(a, b, shots) for a, b in zip(ours, det.sum(axis=0)))
    assert close(sf.logical_errors(shots, rounds, p, "pauli", 7), sf.stim_logical_errors(shots, rounds, p, 8), shots)


def test_one_round_of_coherent_errors_flips_single_checks_like_random_ones():
    """With no history, a lone check cannot tell the two error types apart."""
    shots = 100_000
    a = sf.detectors(*sf.run(shots, 1, 0.05, "coherent", 1))[:, :4].sum(axis=0)
    b = sf.detectors(*sf.run(shots, 1, 0.05, "pauli", 2))[:, :4].sum(axis=0)
    assert all(close(x, y, shots) for x, y in zip(a, b))


@pytest.mark.parametrize("seed", range(20))
def test_projection_matches_17_qubit_circuit(seed):
    """Follow random outcomes for 3 rounds and compare amplitudes and probabilities."""
    rng, theta = np.random.default_rng(seed), 0.6
    state = mx.zeros((1, 512), dtype=mx.complex64)
    state[:, 0] = 1
    full = state[0]
    for _ in range(3):
        state = sf._rx_all(state, theta)
        out = []
        for measure in (sf._measure_x, sf._measure_z):
            for k in range(4):
                state, bit = measure(state, k, mx.array(rng.random(1, dtype=np.float32)))
                out.append(bool(bit[0]))
        full = sf.full_round(full, theta, out)
        full = full / mx.sqrt(mx.sum(mx.square(mx.abs(full))))
        np.testing.assert_allclose(np.asarray(full), np.asarray(state[0]), atol=2e-5)
