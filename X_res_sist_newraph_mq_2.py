
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize 
from differentiation import derivadaNumerica, hessianaNumerica

x = np.array([0, 0.2, 0.4, 0.6, 0.8, 1])
f = np.array([1.8, 2, 1.8, 1.3, 0.64, 0.16])

c0 = (1, 1, 3, 1)


def p(c): 
    return c[0] + c[1]*np.sin(c[2]*x+c[3])

def E(c): 
    return np.sum((f-p(c))**2)

res = minimize(E, c0)
# print(res.x)
print("Valors aproximats: ", res.x)
xx = np.linspace(0, 1, 100)
yy = res.x[0] + res.x[1]*np.sin(res.x[2]*xx + res.x[3])
plt.scatter(x, f, label="Dades")
plt.plot(xx, yy, label="Aproximació MQ")
plt.title("Aproximació per mínims quadrats")
plt.grid(True)
plt.legend()
plt.show()