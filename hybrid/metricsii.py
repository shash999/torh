import time
import numpy as np
import torch
from hpc_solver import fokker_planck
from train_ai import FPNet

# -----------------------------
# SETTINGS
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = 400

print(f"Using device: {DEVICE}")

# -----------------------------
# 1. FULL HPC TIMING
# -----------------------------
start = time.time()
x, full_states = fokker_planck()
hpc_full_time = time.time() - start

# -----------------------------
# 2. HPC UNTIL CHECKPOINT
# -----------------------------
start = time.time()
x, states = fokker_planck(nt=CHECKPOINT)
hpc_partial_time = time.time() - start

# -----------------------------
# 3. LOAD MODEL
# -----------------------------
n = states.shape[1]

model = FPNet(n)
model.load_state_dict(torch.load("fp_model.pt", map_location=DEVICE))
model.to(DEVICE)
model.eval()

current = torch.tensor(states[-1], dtype=torch.float32).to(DEVICE)

steps = len(full_states) - CHECKPOINT

# -----------------------------
# 4. GPU WARM-UP (IMPORTANT)
# -----------------------------
with torch.no_grad():
    for _ in range(10):
        _ = model(current)

if DEVICE == "cuda":
    torch.cuda.synchronize()

# -----------------------------
# 5. AI TIMING (CORRECT)
# -----------------------------
start = time.time()

with torch.no_grad():
    for _ in range(steps):
        current = model(current)

if DEVICE == "cuda":
    torch.cuda.synchronize()

ai_time = time.time() - start

# -----------------------------
# 6. HYBRID TIME
# -----------------------------
hybrid_time = hpc_partial_time + ai_time

# -----------------------------
# 7. METRICS
# -----------------------------
speedup = hpc_full_time / hybrid_time
efficiency = speedup  # single device

# Fraction replaced
f = steps / len(full_states)

# Average step times
avg_hpc_step = hpc_full_time / len(full_states)
avg_ai_step = ai_time / steps if steps > 0 else 0

# Relative speed (how much faster AI step is vs HPC step)
s = avg_hpc_step / avg_ai_step if avg_ai_step > 0 else 0

# Amdahl's Law
amdahl_speedup = 1 / ((1 - f) + (f / s)) if s > 0 else 0

# Throughput
hpc_throughput = len(full_states) / hpc_full_time
ai_throughput = steps / ai_time if ai_time > 0 else 0

# -----------------------------
# 8. PRINT RESULTS
# -----------------------------
print("\n=== PERFORMANCE METRICS ===")
print(f"HPC Full Time        : {hpc_full_time:.6f} sec")
print(f"HPC (Checkpoint) Time: {hpc_partial_time:.6f} sec")
print(f"AI Time Only         : {ai_time:.6f} sec")
print(f"Hybrid Total Time    : {hybrid_time:.6f} sec")

print("\n=== SPEEDUP ===")
print(f"Measured Speedup     : {speedup:.4f}")
print(f"Efficiency           : {efficiency:.4f}")

print("\n=== AMDHAL ANALYSIS ===")
print(f"Fraction replaced (f): {f:.4f}")
print(f"Relative speed (s)   : {s:.2f}")
print(f"Amdahl Speedup       : {amdahl_speedup:.4f}")

print("\n=== THROUGHPUT ===")
print(f"HPC Steps/sec        : {hpc_throughput:.2f}")
print(f"AI Steps/sec         : {ai_throughput:.2f}")