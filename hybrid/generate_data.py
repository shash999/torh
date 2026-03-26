import numpy as np
from hpc_solver import fokker_planck
from config import set_seed

set_seed()

x, states = fokker_planck()

checkpoint = 400

np.save("x.npy", x)
np.save("states.npy", states[:checkpoint])
np.save("future.npy", states[checkpoint:])

print("Checkpoint data saved")