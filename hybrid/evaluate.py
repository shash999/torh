import numpy as np

true = np.load("future.npy")
pred = np.load("ai_future.npy")

mse = np.mean((true - pred) ** 2)
mae = np.mean(np.abs(true - pred))

print(f"MSE: {mse}")
print(f"MAE: {mae}")

#print("MSE Error:", mse)