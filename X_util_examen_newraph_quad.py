import numpy as np
import matplotlib.pyplot as plt
from differentiation import derivadaNumerica,hessianaNumerica

def f(x): 
    a = x[0] + x[1] - 1
    b = x[0] + x[1]*x[2]**2 - 1/3
    c = x[0] + x[1]*x[2]**4 - 1/5
    return np.array([a,b,c])
          
def df1(x): 
    return np.array([1, 1, 0])

def df2(x): 
    return np.array([1, x[2]**2, 2*x[1]*x[2]])

def df3(x): 
    return np.array([1, x[2]**4, 4*x[1]*x[2]**3])
    

def J(x):
    #return np.array([df1(x), df2(x), df3(x)])
    # derivada numèrica per cada f_i
    n = len(x)
    m = len(f(x))
    Jnum = np.zeros((m, n))
    for i in range(m):
        fi = lambda x_: f(x_)[i]  # funció escalar
        Jnum[i,:] = derivadaNumerica(fi, x)
    return Jnum

def newton_raphson(x0, tol, maxiter, J, f): 
    r = []
    for i in range(maxiter):
        if  i > 0 and r[i-1]<tol: 
            break
        x1 = x0 + np.linalg.solve(J(x0), -f(x0))
        r.append(np.abs(np.linalg.norm(x0-x1))/np.linalg.norm(x1))
        x0 = x1
    return x1, r[0:i+1]
        
    return x1, r[0:i+1]


tol = 10**(-9)

x0 = np.array([0.5, 0.5, 0.5], dtype=float)


x, r0 = newton_raphson(x0, tol, 100, J, f)


plt.semilogy(range(1, len(r0)+1), r0, marker='o')

plt.grid(True)
plt.show()

print(x, r0)

I1 = 2*x[0]*1 + 2*x[1]*(x[2])**4 
I2 = 2*x[0]*1 + 2*x[1]*(x[2])**6
print(I1)
print(I2)
