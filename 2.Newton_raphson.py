
import numpy as np
import matplotlib.pyplot as plt

def f(x): 
    a = 6*x[0] - 2*np.cos(x[1]*x[2]) - 1
    b = 9*x[1] + np.sqrt(x[0]**2+np.sin(x[2])+ 1.06) + 0.9
    c = 60*x[2] + 3*np.exp(x[0]*x[1]) + 10*np.pi - 3
    sol = np.array([a,b,c])
    return sol
          
def df1(x): 
    a = 6
    b = -2*x[2]*np.sin(x[1]*x[2])
    c = -2*x[1]*np.sin(x[1]*x[2])
    sol = np.array([a,b,c])
    return sol
    
def df2(x): 
    a = 1/(2*np.sqrt(x[0]**2+np.sin(x[2])+ 1.06))*2*x[0]
    b = 9
    c = 1/(2*np.sqrt(x[0]**2+np.sin(x[2])+ 1.06))*np.cos(x[2])
    sol = np.array([a,b,c])
    return sol

def df3(x): 
    a = 3*x[1]*np.exp(x[0]*x[1])
    b = 3*x[0]*np.exp(x[0]*x[1])
    c = 60
    sol = np.array([a,b,c])
    return sol

def J(x):
    return np.array([df1(x), df2(x), df3(x)])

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

x0 = [0, 0, 0]
x1 = [1, 1, 1]
x2 = [5, 5, 5]
x3 = [-15, 15, -15]

x0, r0 = newton_raphson(x0, tol, 100, J, f)
x1, r1 = newton_raphson(x1, tol, 100, J, f)
x2, r2 = newton_raphson(x2, tol, 100, J, f)
x3, r3 = newton_raphson(x3, tol, 100, J, f)

plt.semilogy(range(1, len(r0)+1), r0, marker='o')
plt.semilogy(range(1, len(r1)+1), r1, marker='o')
plt.semilogy(range(1, len(r2)+1), r2, marker='o')
plt.semilogy(range(1, len(r3)+1), r3, marker='o')
plt.grid(True)
plt.show()


print(x0, r0)
