import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

def Euler(f, initialTime, finalTime, alpha, nOfSteps): 
    h = (finalTime-initialTime)/nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps+1)  # FIX
    y = np.zeros((nOfSteps+1,len(alpha)))
    y[0,:] = alpha
    for i in range(nOfSteps):
        y[i+1,:] = y[i,:] + h*f(t[i], y[i,:])    
    return t, y

def RK4(f, initialTime, finalTime, alpha, nOfSteps): 
    h = (finalTime-initialTime)/nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps+1)  # FIX
    y = np.zeros((nOfSteps+1,len(alpha)))
    y[0,:] = alpha
    for i in range(nOfSteps): 
        k1 = f(t[i], y[i,:])
        k2 = f(t[i] + h/2, y[i,:] + (h/2)*k1)
        k3 = f(t[i] + h/2, y[i,:] + (h/2)*k2)
        k4 = f(t[i] + h, y[i,:] + h*k3)
        y[i+1,:] = y[i,:] + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
    return t, y

def odef(t, u): 
    l = len(u)
    M1 = -2*np.eye(l)
    for i in range(l-1): 
        M1[i+1][i] = 1
        M1[i][i+1] = 1
    M2 = -100*np.eye(l)
    A = (1/((1/n+1)**2))*M1 + M2
    return A@u

def ini(x):
    return 2*np.sin(np.pi*x)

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
n = 11
x = np.linspace(0,1,n)
U0 = ini(x)
t, U = RK4(odef, a, b, U0, nOfIntervals)


