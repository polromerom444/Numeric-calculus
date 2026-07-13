import numpy as np
import matplotlib.pyplot as plt
from differentiation import derivadaNumerica,hessianaNumerica
from scipy.optimize import minimize


xk = np.array([0, 0.2, 0.4, 0.6, 0.8, 1])
fk = np.array([1.8, 2, 1.8, 1.3, 0.64, 0.16])

def p(c):
    return c[0] + c[1]*np.sin(c[2]*xk+c[3])

def E(c):
    return np.sum((fk-p(c))**2)


def newton_raphson(x_0, tol_x = 1e-8, niter=20):
    x = x_0
    errors = []
   
    for i in range (1, niter + 1):
        x_sol = np.linalg.solve(hessianaNumerica(E, x), -derivadaNumerica(E, x))
        x_new = x + x_sol
       


        r_k = (np.linalg.norm(x - x_new)) / (np.linalg.norm(x_new))
       
        if abs(r_k) <= tol_x:
            break
        errors.append(r_k)
        x = x_new
    
    return x, errors

c_0 = np.array([1, 1, 3, 1])

c, errors = newton_raphson(c_0)

# res = minimize(E, c_0)
# print(res.x)
print("Valors aproximats: ", c)
xx = np.linspace(0, 1, 100)
yy = c[0] + c[1]*np.sin(c[2]*xx + c[3])
plt.scatter(xk, fk, label="Dades")
plt.plot(xx, yy, label="Aproximació MQ")
plt.title("Aproximació per mínims quadrats")
plt.grid(True)
plt.legend()
plt.show()