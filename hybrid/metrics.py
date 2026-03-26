import time
import numpy as np
from hpc_solver import fokker_planck
from train_ai import FPNet
import torch

# -----------------------------
# Measure Full HPC Time
# -----------------------------

start = time.time()
x, full_states = fokker_planck()
hpc_full_time = time.time() - start

# -----------------------------
# Measure Hybrid Time
# (HPC until checkpoint + AI)
# -----------------------------

checkpoint = 400

# HPC until checkpoint
start = time.time()
x, states = fokker_planck(nt=checkpoint)
hpc_partial_time = time.time() - start

# Load model
n = states.shape[1]
model = FPNet(n)
model.load_state_dict(torch.load("fp_model.pt"))
model.eval()

# AI rollout
current = torch.tensor(states[-1], dtype=torch.float32)

steps = len(full_states) - checkpoint

start = time.time()

for _ in range(steps):
    with torch.no_grad():
        current = model(current)

ai_time = time.time() - start

hybrid_time = hpc_partial_time + ai_time

# -----------------------------
# Speedup Metrics
# -----------------------------

speedup = hpc_full_time / hybrid_time

efficiency = speedup  # since P = 1

# Fraction replaced
f = (len(full_states) - checkpoint) / len(full_states)

# Relative speed of AI vs HPC per step
avg_hpc_step = hpc_full_time / len(full_states)
avg_ai_step = ai_time / (len(full_states) - checkpoint)

s = avg_hpc_step / avg_ai_step

# Amdahl's Law
amdahl_speedup = 1 / ((1 - f) + (f / s))

# -----------------------------
# Print Results
# -----------------------------

print("=== PERFORMANCE METRICS ===")
print(f"HPC Full Time: {hpc_full_time:.4f} sec")
print(f"Hybrid Time: {hybrid_time:.4f} sec")
print(f"AI Time Only: {ai_time:.4f} sec")

print("\n=== SPEEDUP ===")
print(f"Measured Speedup: {speedup:.4f}")
print(f"Efficiency: {efficiency:.4f}")

print("\n=== AMDHAL ANALYSIS ===")
print(f"Fraction replaced (f): {f:.4f}")
print(f"AI relative speed (s): {s:.2f}")
print(f"Amdahl Predicted Speedup: {amdahl_speedup:.4f}")