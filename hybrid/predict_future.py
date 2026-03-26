import torch
import numpy as np
from train_ai import FPNet

states = np.load("states.npy")
future_true = np.load("future.npy")

n = states.shape[1]

model = FPNet(n)
model.load_state_dict(torch.load("fp_model.pt"))
model.eval()

current = torch.tensor(states[-1], dtype=torch.float32)

predictions = []

steps = len(future_true)

for _ in range(steps):
    with torch.no_grad():
        current = model(current)
        predictions.append(current.numpy())

predictions = np.array(predictions)

np.save("ai_future.npy", predictions)