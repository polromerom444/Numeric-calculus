import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def odef1(t,y):
    return np.array([-y])

def odef2(t, y): 
    return np.array([np.sqrt(t*y)])

def odef3(t, y): 
    return np.array([y[1], 2*y[0] + 2*t*y[1]])

def Euler(f, initialTime, finalTime, alpha, nOfSteps): 
    h = (finalTime-initialTime)/nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps+1)  # FIX
    y = np.zeros((nOfSteps+1,len(alpha)))
    y[0,:] = alpha
    for i in range(nOfSteps):
        y[i+1,:] = y[i,:] + h*f(t[i], y[i,:])    
    return t, y

#######PROBLEMA 1 ############################
y0 = np.array([1.])#initial condition y(0)
a = 0.
b = 1.
yEx_b= np.exp(-b)

E = []
for i in range(1,100,2): 
    t, y = Euler(odef1, a, b, y0, i)
    E.append(np.abs(yEx_b - y[-1]))

# Plots
plt.plot(t,y,'*-')
plt.title('Euler method')
plt.show()
plt.loglog(range(1, len(E)+1), E, marker = 'o')
endError = np.linalg.norm(yEx_b - y[-1])
plt.show()
print('Error final time = %0.1e' %(endError) )

#######PROBLEMA 2 ############################
y0 = np.array([1.])#initial condition y(0)
a = 1.
b = 2.
yEx_b= (1/9)*(4 + (b)**3 + 4*(b)**(3/2))


E = []
for i in range(1,100,2): 
    t, y = Euler(odef2, a, b, y0, i)
    E.append(np.abs(yEx_b - y[-1]))

# Plots
plt.plot(t,y,'*-')
plt.title('Euler method')
plt.show()
plt.loglog(range(1, len(E)+1), E, marker = 'o')
endError = np.linalg.norm(yEx_b - y[-1])
print('Error final time = %0.1e' %(endError) )
plt.show()

#######PROBLEMA 1 ############################
y0 = np.array([1.,0.])#initial condition y(0)
a = 0.
b = 1.
yEx_b= np.exp(b**2)

E = []
for i in range(1,100,2): 
    t, y = Euler(odef3, a, b, y0, i)
    E.append(np.abs(yEx_b - y[-1,0]))

# Plots
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
plt.title("Euler method (n = 99)")
plt.grid()
plt.show()
plt.loglog(range(1, len(E)+1), E, marker = 'o')
endError = np.linalg.norm(yEx_b - y[-1,0])
plt.show()
print('Error final time = %0.1e' %(endError) )
