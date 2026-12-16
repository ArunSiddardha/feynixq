# FeynixQ

State-vector simulation of qubits on GPUs. Early work, in progress.

Working now: a small simulator on Apple GPUs (MLX) with H, X, Y, Z, S, T, RX, RY, RZ, CX and CZ, plus measurement sampling. Its amplitudes match Qiskit on 200 random circuits of 1 to 10 qubits (`tests/test_sim.py`).

Planned: an NVIDIA GPU version with CUDA-Q, then noisy circuits for quantum error correction.

Run the tests: `.venv/bin/python -m pytest`
