import torch
import torch.nn as nn
import numpy as np
from config import set_seed

set_seed()

data = np.load("states.npy")

SEQ_LEN = 5

X = []
Y = []

for i in range(len(data) - SEQ_LEN):
    X.append(data[i:i+SEQ_LEN])
    Y.append(data[i+SEQ_LEN])

X = torch.tensor(np.array(X), dtype=torch.float32)
Y = torch.tensor(np.array(Y), dtype=torch.float32)

class FPLSTM(nn.Module):

    def __init__(self, n):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n,
            hidden_size=128,
            batch_first=True
        )

        self.fc = nn.Linear(128, n)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

model = FPLSTM(X.shape[2])

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 50

for e in range(epochs):

    pred = model(X)
    loss = loss_fn(pred, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if e % 5 == 0:
        print(e, loss.item())

torch.save(model.state_dict(), "fp_lstm.pt")