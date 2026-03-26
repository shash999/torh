import numpy as np

def drift(x):
    return -x

def fokker_planck(nx=2000, nt=3000, dt=0.001, D=0.1):

    x = np.linspace(-5, 5, nx)
    dx = x[1] - x[0]

    p = np.exp(-x**2)
    p /= np.sum(p)

    states = []

    for t in range(nt):

        dpdx = np.gradient(p, dx)
        d2pdx2 = np.gradient(dpdx, dx)

        A = drift(x)

        p_new = p - dt * np.gradient(A * p, dx) \
                + D * dt * d2pdx2

        p_new[p_new < 0] = 0
        p_new /= np.sum(p_new)

        p = p_new
        states.append(p.copy())

    return x, np.array(states)