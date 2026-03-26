import torch
import torch.nn as nn
import numpy as np
from config import set_seed

set_seed()

device = "cuda" if torch.cuda.is_available() else "cpu"
device = torch.device(device)

data = np.load("states.npy")

X = data[:-1]
Y = data[1:]

X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32)

X = X.to(device)
Y = Y.to(device)

class FPNet(nn.Module):

    def __init__(self, n):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n)
        )

    def forward(self, x):
        return self.net(x)

model = FPNet(X.shape[1]).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

epochs = 50

for e in range(epochs):

    pred = model(X)
    loss = loss_fn(pred, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if e % 11 == 0:
        print(e, loss.item())

torch.save(model.state_dict(), "fp_model.pt")