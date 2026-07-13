
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve


# ---------- DADES DEL PROBLEMA ----------
h = 0.5
alpha = 1.0
t0 = 0.0
Y0 = alpha

# ---------- CONSTANTS DEL METODE ----------
sqrt3 = np.sqrt(3)

c1 = 0.5 - sqrt3 / 6
c2 = 0.5 + sqrt3 / 6

a11 = 0.25
a12 = 0.25 - sqrt3 / 6
a21 = 0.25 + sqrt3 / 6
a22 = 0.25

# ---------- FUNCIO f I DERIVADA ----------
def f(t, y):
    return y**2

def fy(t, y):
    return 2*y

# ---------- RESIDU ----------
def F(k):
    k1, k2 = k

    y1 = Y0 + h * (a11 * k1 + a12 * k2)
    y2 = Y0 + h * (a21 * k1 + a22 * k2)

    F1 = k1 - f(t0 + c1 * h, y1)
    F2 = k2 - f(t0 + c2 * h, y2)

    return np.array([F1, F2])

# ---------- JACOBIANA ----------
def J(k):
    k1, k2 = k

    y1 = Y0 + h * (a11 * k1 + a12 * k2)
    y2 = Y0 + h * (a21 * k1 + a22 * k2)

    fy1 = fy(t0 + c1 * h, y1)
    fy2 = fy(t0 + c2 * h, y2)

    J11 = 1 - h * a11 * fy1
    J12 = - h * a12 * fy1
    J21 = - h * a21 * fy2
    J22 = 1 - h * a22 * fy2

    return np.array([[J11, J12],
                     [J21, J22]])

# ---------- METODE DE NEWTON ----------
k = np.array([0.0, 0.0])   # k^(0)

ks = [k.copy()]

for i in range(5):
    delta = np.linalg.solve(J(k), -F(k))
    k = k + delta
    ks.append(k.copy())

# ---------- RESULTATS ----------
k3 = ks[3]
k4 = ks[4]
k5 = ks[5]

print("k3 =", k3)
print("k4 =", k4)
print("k5 =", k5)

# ---------- APROXIMACIO Y1 ----------
Y1 = Y0 + h/2 * (k[0] + k[1])
print("Y1 ≈", Y1)
