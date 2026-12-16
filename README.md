# FeynixQ

A simulator for qubits that runs on Apple GPUs, with a small error-correcting code you can run yourself. In development.

[![tests](https://github.com/ArunSiddardha/feynixq/actions/workflows/tests.yml/badge.svg)](https://github.com/ArunSiddardha/feynixq/actions/workflows/tests.yml)

![Error correction stops a repeated small error from building up](results/repeated_error.png)

## What it shows

Quantum gates can be slightly off in the same direction every time. These are called coherent errors. On one unprotected qubit they add up fast: with a 1% error per round, the bit is wrong 99.9% of the time after 16 rounds. Random flips with the same 1% rate give 13.8%.

A small surface code (9 data qubits, with 8 more to measure the checks) changes that. Measuring the checks every round breaks the build-up, so both kinds of error cause almost the same failure rate after 16 rounds: 6.3% and 6.0%.

They are not identical. At 24 rounds the repeated error is still slightly worse (9.5% against 8.8%).

## Larger codes

![In the larger codes, repeated errors act like random ones](results/code_sizes.png)

In the smallest code, repeated errors slowly pull ahead of random ones. With 25 and 49 data qubits that gap is gone. Failure rates after 48 rounds, with a 1% error per round:

| Data qubits | Same error every round | Random flips |
|---|---|---|
| 9 | 18.2% | 16.3% |
| 25 | 5.0% | 5.0% |
| 49 | 1.3% | 1.3% |

The comparison is not perfectly sharp. At 48 rounds it could miss a difference of about 2% of the rate for 25 data qubits, and about 5% for 49.

Storing the full state of 49 data qubits is impossible, so `feynixq/exact.py` uses the structure of this error model instead. Each round reduces to one logical qubit and a table with one entry per check pattern. The sampling is exact for this model, up to rounding. It does not work for general circuits.

## Earlier work

Error correction making repeated errors behave like random ones is a known effect. FeynixQ is a small, open way to see it and run it yourself.

- Beale et al., [Quantum Error Correction Decoheres Noise](https://link.aps.org/doi/10.1103/PhysRevLett.121.190501) (2018)
- Bravyi et al., [Correcting coherent errors with surface codes](https://arxiv.org/abs/1710.02270) (2018)
- Márton and Asbóth, [Coherent errors and readout errors in the surface code](https://quantum-journal.org/papers/q-2023-09-21-1116/) (2023). They find that coherent errors cause more failures than random ones below the threshold. The long runs here cover one error rate and three code sizes, so they do not test that result.

## How it is checked

| Check | Compared with |
|---|---|
| Amplitudes of 200 random circuits, 1 to 10 qubits | Qiskit |
| Detection and failure rates for random errors | Stim, 100,000 runs each |
| The 9-qubit method, amplitude by amplitude | A full 17-qubit circuit |
| The exact method with 9 data qubits | All 512 amplitudes |
| The exact method with 25 data qubits, over three rounds | All 33,554,432 amplitudes |

The 49-qubit case is too large to check against a full state. It uses the same code as the smaller sizes.

## Limits

- Only bit-flip type errors (X) on the data qubits, plus wrong check readings. Gates inside the check circuit are perfect.
- The decoder is PyMatching, set up for random errors in both cases.
- A repeated error you know about could also be calibrated away on hardware.

## Run it

Made for a Mac with Apple silicon, with Python 3.11 or newer. It also runs on Linux without a GPU, but much more slowly: install with `pip install "mlx[cpu]" -e ".[dev]"` instead. The automatic tests run that way.

```
git clone https://github.com/ArunSiddardha/feynixq.git
cd feynixq
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python examples/quickstart.py
```

The example takes a few seconds on an M3 Ultra and prints:

```
Three entangled qubits, 1000 measurements: {'000': 507, '111': 493}
Surface code, 16 rounds, random flips: 5.8% wrong
Surface code, 16 rounds, same error every round: 6.2% wrong
```

To run the tests and redraw the charts:

```
.venv/bin/python -m pytest
.venv/bin/python bench/compare_noise.py   # about 5 minutes on an M3 Ultra
.venv/bin/python bench/plot_noise.py
.venv/bin/python bench/long_runs.py 3     # then 5 and 7, up to 11 minutes each
.venv/bin/python bench/plot_sizes.py
```

## What is where

| File | What it does |
|---|---|
| `feynixq/sim.py` | State-vector simulator: gates, rotations, measurement |
| `feynixq/surface.py` | The surface code, both kinds of error, and decoding |
| `feynixq/exact.py` | The exact method for larger codes |
| `examples/quickstart.py` | The example above |
| `bench/` | Scripts that make the numbers and the charts |
| `tests/` | Checks against Qiskit, Stim and full states |

## Next

- An NVIDIA GPU version with CUDA-Q
- Errors inside the check circuit

## Licence

Copyright 2026 Arun Siddardha. Released under the [Apache License 2.0](LICENSE).
