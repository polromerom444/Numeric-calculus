import numpy as np
from scipy.sparse import diags
import matplotlib.pyplot as plt

def edpeuler(f,a,b,tfi,alpha,m, v):
    n = len(alpha)
    deltax2 = ((b-a)/(n-1))**2
    deltat = tfi/m
    U = np.zeros((m+1,n))
    U[0,:] = alpha
    F0 = f(a)
    F1= f(b)
    for i in range(1,m+1):
        U[i,0] = F0
        U[i,1] = U[i-1,1] + v*deltat*(-2*U[i-1,1] + U[i-1,2] + F0)/deltax2
        U[i,n-2] = U[i-1,n-2]+ v*deltat*(U[i-1,n-3] -2*U[i-1,n-2] +F1)/deltax2
        U[i,n-1] = F1
        for j in range(2,n-2):
            U[i,j] = U[i-1,j] + v*deltat*(U[i-1,j-1] -2*U[i-1,j] + U[i-1,j+1])/deltax2
    return U , v*deltat/(deltax2)

def ini(x):
    return 2*np.sin(np.pi*x)

n = 11
n2 = 2*n +1
xx1 = np.linspace(0,1,n)
xx2 = np.linspace(0, 1,n2)
delta1X2 = (1/n-1)**2 
delta2X2 = (1/n2-1)**2
alpha1 = ini(xx1)
alpha2 = ini(xx2)
m1 = int(0.02*(-4/delta1X2 -100) /(-2)) +1
m2 = int(0.02*(-4/delta2X2 -100) /(-2)) +1
Y1 , r = edpeuler(ini, 0, 1,0.02, alpha1, m1, 1)
Y2 , r = edpeuler(ini, 0, 1,0.02, alpha2, m2, 1)
print(xx1[int(n/2)])
Er = abs((Y1[-1,int(n/2)] - Y2[-1,int(n2/2)])/ Y2[-1,int(n2/2)])

while Er > 0.5e-3:
    n += 2
    n2 = 2*n +1
    xx1 = np.linspace(0,1,n)
    xx2 = np.linspace(0, 1,n2)
    delta1X2 = (1/n-1)**2 
    delta2X2 = (1/n2-1)**2
    alpha1 = ini(xx1)
    alpha2 = ini(xx2)
    m1 = int(0.02*(-4/delta1X2 -100) /(-2)) +1
    m2 = int(0.02*(-4/delta2X2 -100) /(-2)) +1
    Y1 , r = edpeuler(ini, 0, 1,0.02, alpha1, m1, 1)
    Y2 , r = edpeuler(ini, 0, 1,0.02, alpha2, m2, 1)

    Er = abs((Y1[-1,int(n/2)] - Y2[-1,int(n2/2)])/ Y2[-1,int(n2/2)])
print(n)
print(Er)