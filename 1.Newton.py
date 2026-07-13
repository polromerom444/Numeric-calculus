# -*- coding: utf-8 -*-
"""
Spyder Editor

This is a temporary script file.
"""
import numpy as np
import matplotlib.pyplot as plt

def f(x): 
    return x**5 - 4*x**4 + 7*x**3 - 21*x**2 + 6*x + 18

def df(x): 
    return 5*x**4 - 16*x**3 + 21*x**2 - 42*x + 6

n = 5


def newton(x0,f,df):
    r = []
    x1 = x0 -f(x0)/df(x0)
    while((abs(x1-x0)/abs(x1)) > 1e-9  or abs(f(x0)) > 1e-9):
        x1 = x0 -f(x0)/df(x0)
        r.append(abs((x0-x1)/x1))
        x0 = x1
    return x0 , r


x = np.linspace(-1, 4, 100)
plt.plot(x, f(x))
plt.axhline(y=0)
plt.grid(True)
plt.show()
 
x0 = -1
x, r = newton(x0,f,df)
print(x)
plt.semilogy(range(1, len(r)+1), r, marker='o')

x = 2
x, r = newton(x,f,df)
print(x)

plt.semilogy(range(1, len(r)+1), r, marker='o')


x = 3
x, r = newton(x,f,df)
print(x)

plt.semilogy(range(1, len(r)+1), r, marker='o')


x = 2.5
x, r = newton(x,f,df)
print(x)

plt.semilogy(range(1, len(r)+1), r, marker='o')
plt.grid(True)
plt.show()

