import numpy as np
import matplotlib.pyplot as plt

true = np.load("future.npy")
pred = np.load("ai_future.npy")

errors = np.mean((true - pred)**2, axis=1)

plt.plot(errors)
plt.xlabel("Prediction Step")
plt.ylabel("MSE")
plt.title("Error Growth Over Time")
plt.show()