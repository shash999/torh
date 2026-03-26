import numpy as np
import torch
import random

SEED = 68

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)