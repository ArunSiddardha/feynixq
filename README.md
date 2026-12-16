# FeynixQ

A GPU simulator for qubits. In development. The code will be added here soon.

## Why

AI now spends a huge amount of money and power on GPUs. I work on making AI models run faster on them, and I want to find out which parts of that computing a quantum computer could one day take on, working alongside GPUs. Simulating qubits on GPUs is how I am starting, because it lets me test ideas before running them on quantum hardware.

## Where it is now

- State-vector simulation on Apple GPUs, using MLX
- Gates: H, X, Y, Z, S, T, RX, RY, RZ, CX and CZ, plus measurement sampling
- Results match Qiskit on 200 random circuits of 1 to 10 qubits

## Next

- An NVIDIA GPU version with CUDA-Q
- Noisy circuits for quantum error correction
