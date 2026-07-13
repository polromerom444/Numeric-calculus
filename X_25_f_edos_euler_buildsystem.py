# Solution of the 1D parabolic equation u_t=nu*u_xx for x in (a,b), t in (0,T)
# with constant boundary conditions

import numpy as np
from scipy.sparse import diags
import matplotlib.pyplot as plt
# from fweulerbweuler import explicitDirichlet, implicitDirichlet

# Definicio del problema
a = 0
b = 1
finalT = 0.02
nu = 1.
sigma = -100.
BC = 'DD'
ua = 0
ub = 0
dt = 1e-5
# Discretitzacio
nOfIntervals = 100
nOfTimeSteps = int(finalT/dt)



def initialCondition(x):
    return 2*np.sin(np.pi*x)
    # return 1-2*np.abs(x-0.5)


def buildSystem(a, b, nOfIntervals, nu, sigma, BCtype, BCvalue_a, BCvalue_b):
    Dx = (b - a) / nOfIntervals
    if BCtype == 'DD':
        dm = nOfIntervals - 1
    elif BCtype == 'NN':
        dm = nOfIntervals + 1
    A = (nu/Dx**2) * diags([1, -2, 1], [-1, 0, 1], shape=(dm,dm)).toarray()
    A = A + sigma*np.eye(dm)
    F = np.zeros(dm)
    if BCtype == 'DD':
        F[0] = nu * BCvalue_a / Dx**2
        F[-1] = nu * BCvalue_b / Dx ** 2
    elif BCtype == 'NN':
        A[0, 1] = 2 * nu / Dx**2
        A[-1, -2] = 2 * nu / Dx**2
        F[0] = 2 * nu * BCvalue_a / Dx
        F[-1] = 2 * nu * BCvalue_b / Dx
    return A, F


def fwEuler(A, F, U0, T, nOfTimeSteps, BCtype, BCvalue_a, BCvalue_b):
    dm = len(U0)
    U = np.zeros((dm, nOfTimeSteps+1))
    U[:, 0] = U0
    if BCtype == 'DD':
        U[0, :] = BCvalue_a
        U[-1, :] = BCvalue_b
        ind = np.arange(1, dm-1)
    elif BCtype == 'NN':
        ind = np.arange(dm)

    Dt = T / nOfTimeSteps
    for n in range(nOfTimeSteps):
        Un = U[ind, n]
        U[ind, n+1] = Un + Dt*(A@Un + F)
    return U


A, F = buildSystem(a, b, nOfIntervals, nu, sigma, 'DD', ua, ub)
x = np.linspace(a, b, nOfIntervals+1)
U0 = initialCondition(x)
U = fwEuler(A, F, U0, finalT, nOfTimeSteps, 'DD', ua, ub)
n = nOfIntervals//2
res = U[n, -1]
print(f"Solució a x=0.5 i t=0.02 és: {res}")
print(f"Arrodonit a 3 x.s.c: {res:.3g}")

plt.figure(figsize=(10, 6))

# Plot Initial Condition (t=0)
plt.plot(x, U0, '--', label='Initial Condition ($t=0$)', color='gray', alpha=0.6)

# Plot Final Solution (t=T_final)
# Note: x has nOfIntervals+1 points, U has nOfIntervals+1 rows
plt.plot(x, U[:, -1], 'b-', linewidth=2, label=f'Solution at $t={finalT}$')

# --- 3. Formatting ---
plt.title(f'Solution of $u_t = \\varepsilon u_{{xx}} + \\sigma u$ (Forward Euler)', fontsize=14)
plt.xlabel('Position $x$', fontsize=12)
plt.ylabel('$u(x,t)$', fontsize=12)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.7)

'''
# Highlight the center point x=0.5
mid_idx = nOfIntervals // 2
plt.plot(x[mid_idx], U[mid_idx, -1], 'ro') 
plt.annotate(f'u(0.5) ≈ {U[mid_idx, -1]:.4f}', 
             xy=(x[mid_idx], U[mid_idx, -1]), 
             xytext=(x[mid_idx]-0.1, U[mid_idx, -1]+0.2),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=5))

plt.show()
'''
