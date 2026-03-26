import torch
import numpy as np
from lstm_def import FPLSTM

states = np.load("states.npy")
future_true = np.load("future.npy")

SEQ_LEN = 5
n = states.shape[1]

model = FPLSTM(n)
model.load_state_dict(torch.load("fp_lstm.pt"))
model.eval()

window = torch.tensor(
    states[-SEQ_LEN:], dtype=torch.float32
).unsqueeze(0)

predictions = []

steps = len(future_true)

for _ in range(steps):

    with torch.no_grad():
        next_state = model(window)

    next_state = next_state.squeeze(0)

    predictions.append(next_state.numpy())

    window = torch.cat(
        [window[:, 1:, :],
         next_state.unsqueeze(0).unsqueeze(0)],
        dim=1
    )

predictions = np.array(predictions)

np.save("ai_future.npy", predictions)