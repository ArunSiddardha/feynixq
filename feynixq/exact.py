"""Exact sampling of repeated (coherent) X errors in larger surface codes.

A distance-d code has d*d data qubits, so a plain state vector is slow at d = 5 and
impossible at d = 7. This error model has enough structure to avoid it:

1. RX errors only create X strings. The X checks turn strings that differ by an X check
   into the same state up to a sign, and the Z checks pick out one syndrome. What is
   left after each round is a single logical qubit.
2. The X check signs are random in round 1 and then fixed. They can be moved onto the
   errors: a sign pattern just turns RX(theta) into RX(-theta) on some qubits.
3. In the logical |+>, |-> basis each syndrome s multiplies the two amplitudes by
   numbers L+(s), L-(s). `tables` adds up every X string to get them, one qubit at a
   time, summing over each X check as soon as its last qubit has been added.

Step 3 needs about 2**((d*d + 1) / 2) numbers instead of 2**(d*d).
"""
import functools
import math

import mlx.core as mx
import numpy as np


class Code:
    """Rotated surface code. Qubit (row, col) has index row * d + col."""

    def __init__(self, d):
        if d < 3 or d % 2 == 0:
            raise ValueError("distance must be odd and at least 3")
        self.d, self.n = d, d * d
        self.z, self.x = [], []
        for r in range(-1, d):
            for c in range(-1, d):
                q = [(i, j) for i in (r, r + 1) for j in (c, c + 1) if 0 <= i < d and 0 <= j < d]
                kind = self.z if (r + c) % 2 == 0 else self.x
                inside = len(q) == 4
                # two-qubit checks: X on the top and bottom edges, Z on the left and right
                edge = len(q) == 2 and (kind is self.x) == (r in (-1, d - 1))
                if inside or edge:
                    kind.append(tuple(i * d + j for i, j in q))
        self.logical_z = tuple(range(d))
        self.logical_x = tuple(range(0, d * d, d))

    def sign_frame(self, signs):
        """Qubits whose Z string gives the X checks these signs (solve over GF(2))."""
        rows = [[sum(1 << q for q in c), int(s)] for c, s in zip(self.x, signs)]
        pivots = []
        for i in range(len(rows)):
            p = rows[i][0].bit_length() - 1
            pivots.append(p)
            for j in range(len(rows)):
                if j != i and rows[j][0] >> p & 1:
                    rows[j][0] ^= rows[i][0]
                    rows[j][1] ^= rows[i][1]
        return [p for p, (_, s) in zip(pivots, rows) if s]


def tables(code, theta, flipped=()):
    """Return (L_plus, L_minus, strings): one entry per syndrome.

    `strings[k]` is an X string (as an integer) that produces syndrome k's checks.
    """
    flipped, last = set(flipped), {}
    for c in code.x:
        last.setdefault(max(c), []).append(c)
    # Work with integers: `basis[k]` is the X string that bit k of the array index stands for.
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    a, basis = mx.ones((1,), dtype=mx.complex64), []
    # Each removed qubit can still appear in later checks; `rule` rewrites it.
    rule = {}

    def reduce(bits):
        # In the order the qubits were removed: a rule only brings in qubits removed later.
        for p, r in rule.items():
            if bits >> p & 1:
                bits ^= r
        return bits

    def shift(bits):
        """Index XOR that corresponds to multiplying by this X string."""
        return sum(1 << k for k, b in enumerate(basis) if bits & b)

    def split(m):
        """Halves of `a` with the lowest bit of m clear/set, the second shifted by m."""
        low = (m & -m).bit_length() - 1
        v = a.reshape(-1, 2, 1 << low)
        zero, one = v[:, 0], v[:, 1]
        hi = m >> (low + 1)
        if hi:
            one = _xor_rows(one, hi)
        return zero, one, low

    for q in range(code.n):
        t = -1j * (-s if q in flipped else s)
        a = mx.concatenate([c * a, mx.array(t, dtype=mx.complex64) * a])
        basis.append(1 << q)
        for check in last.get(q, ()):
            bits = reduce(sum(1 << i for i in check))
            zero, one, low = split(shift(bits))
            a = (zero + one).reshape(-1)
            rule[basis[low].bit_length() - 1] = bits
            basis.pop(low)
        mx.eval(a)
    zero, one, low = split(shift(reduce(sum(1 << i for i in code.logical_x))))
    plus, minus = (zero + one).reshape(-1), (zero - one).reshape(-1)
    basis.pop(low)
    mx.eval(plus, minus)
    return np.asarray(plus), np.asarray(minus), _strings(tuple(basis))


@functools.lru_cache(maxsize=2)
def _strings(basis):
    out = np.zeros(1, dtype=np.uint64)
    for b in basis:
        out = np.concatenate([out, out | np.uint64(b)])
    return out


def _xor_rows(v, m):
    """Reorder rows so that row i becomes row i ^ m."""
    cols, i = v.shape[1], 0
    while m:
        if m & 1:
            v = v.reshape(-1, 2, (1 << i) * cols)[:, ::-1].reshape(-1, cols)
        m >>= 1
        i += 1
    return v


def _parity(strings, qubits):
    m = np.uint64(sum(1 << q for q in qubits))
    return (np.bitwise_count(strings & m) & 1).astype(bool)


def sample(code, shots, rounds, p, seed=0, patterns=None):
    """Sample the memory experiment. Returns (detectors, observable, pattern_of_shot).

    X check signs are drawn at random, `shots // patterns` shots per drawn pattern. The
    shots that share a pattern are not fully independent, so error bars should use
    the pattern index.
    """
    rng = np.random.default_rng(seed)
    theta = 2 * math.asin(math.sqrt(p))
    patterns = patterns or min(shots, 256)
    per = shots // patterns
    dets, obs, owner = [], [], []
    for k in range(patterns):
        lp, lm, strings = tables(code, theta, code.sign_frame(rng.integers(0, 2, len(code.x))))
        cdf = []
        for lam in (lp, lm):
            w = np.cumsum(lam.real.astype(np.float64) ** 2 + lam.imag.astype(np.float64) ** 2)
            cdf.append(w / w[-1])
        u = np.full((2, per), math.sqrt(0.5), dtype=np.complex128)
        total = np.zeros(per, dtype=np.uint64)
        seen = [np.zeros((per, len(code.z)), dtype=bool)]
        for _ in range(rounds):
            minus = rng.random(per) < np.abs(u[1]) ** 2
            r = rng.random(per)
            s = np.where(minus, np.searchsorted(cdf[1], r, side="right"), np.searchsorted(cdf[0], r, side="right"))
            s = np.minimum(s, len(lp) - 1)
            u *= np.stack([lp[s], lm[s]])
            u /= np.sqrt((np.abs(u) ** 2).sum(axis=0))
            total ^= strings[s]
            true = np.stack([_parity(total, c) for c in code.z], axis=1)
            seen.append(true ^ (rng.random(true.shape) < p))
        seen.append(true)
        one = rng.random(per) < np.abs(u[0] - u[1]) ** 2 / 2
        h = np.stack(seen, axis=1)
        dets.append((h[:, 1:] ^ h[:, :-1]).reshape(per, -1))
        obs.append(one ^ _parity(total, code.logical_z))
        owner.append(np.full(per, k))
    return np.concatenate(dets), np.concatenate(obs), np.concatenate(owner)


def stim_circuit(code, rounds, p):
    """The same experiment with random X flips, with detectors in the same order."""
    import stim

    n, m = code.n, len(code.z)
    c = stim.Circuit()
    c.append("R", range(n))

    def parity(q, arg):
        t = []
        for i in q:
            t += [stim.target_z(i), stim.target_combiner()]
        c.append("MPP", t[:-1], arg)

    for r in range(rounds):
        c.append("X_ERROR", range(n), p)
        for q in code.z:
            parity(q, p)
        for k in range(m):
            c.append("DETECTOR", [stim.target_rec(k - m)] + ([stim.target_rec(k - 2 * m)] if r else []))
    c.append("M", range(n))
    for k, q in enumerate(code.z):
        c.append("DETECTOR", [stim.target_rec(i - n) for i in q] + [stim.target_rec(k - m - n)])
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(i - n) for i in code.logical_z], 0)
    return c


def failures(code, shots, rounds, p, seed=0, patterns=None):
    """(failure rate, standard error) for repeated errors, after decoding."""
    import pymatching

    match = pymatching.Matching.from_detector_error_model(stim_circuit(code, rounds, p).detector_error_model(decompose_errors=True))
    det, obs, owner = sample(code, shots, rounds, p, seed, patterns)
    wrong = match.decode_batch(det)[:, 0].astype(bool) ^ obs
    per_pattern = np.bincount(owner, weights=wrong) / np.bincount(owner)
    return float(wrong.mean()), float(per_pattern.std(ddof=1) / math.sqrt(len(per_pattern)))


def random_failures(code, shots, rounds, p, seed=0):
    """(failure rate, standard error) for random flips, from Stim."""
    import pymatching

    circuit = stim_circuit(code, rounds, p)
    match = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    det, obs = circuit.compile_detector_sampler(seed=seed).sample(shots, separate_observables=True)
    f = float((match.decode_batch(det)[:, 0].astype(bool) ^ obs[:, 0]).mean())
    return f, math.sqrt(max(f * (1 - f), 1 / shots) / shots)
