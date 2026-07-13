from quadraturaGauss import quadraturaGauss
import numpy as np
import scipy
import matplotlib.pyplot as plt

def calculapesos(a, b, x): 
    n = len(x)
    
    A = np.zeros((n,n))
    y = np.zeros(n)
    for k in range(n): 
        for i in range(n): 
            A[k][i] = x[i]**k
        y[k] = (b**(k+1)-a**(k+1))/(k+1)
    w = np.linalg.solve(A, y)
    return w
def f(x): 
    return np.exp(-x*x)

def g(x): 
    return 1/(1+16*x*x)

def newtonsimple(f, a, b,n):
    x = np.linspace(a,b,n)
    suma = 0
    w = calculapesos(a, b, x)
    for i in range(n): 
        suma += w[i]*f(x[i])
    return suma

a = -1
b = 1
error = np.zeros(14)
iex1 = np.sqrt(np.pi)*scipy.special.erf(1)
iex2 = np.arctan(4)/2
for n in range(1,15): 

    iaprox = newtonsimple(f, a, b,n)
    #print(iaprox)

    #print(iex)
    #print(np.abs(iex-iaprox))
    
    error[n-1] = np.abs(iex1-iaprox)


plt.semilogy(range(1, len(error)+1), error, marker='o')
plt.grid(True)
plt.show()
