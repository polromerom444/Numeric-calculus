import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve



def odef(t,y):
    return np.array([y[1], 2*y[1]-2*y[0]])
#    return np.array([y[0]+y[1], 2*y[0]*y[1]])

A = np.array([[0., 1.], [-2., 2.]])
def odef2(t, y): 
    return A@y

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



y0 = np.array([0.,1.])#initial condition y(0)
a = 0.
b = 1.
yEx_b= np.exp(b)*np.sin(b)

###### per m = 10 passos ######
E = []
steps = range(1,10)
for n in steps:
    t, y = Euler(odef, a, b, y0, n)
    E.append(abs(yEx_b - y[-1,0]))

# Plots
# Plot de la solució de l'últim n
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
plt.title("Euler method")
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
plt.title("Convergència d'Euler")
plt.grid()
plt.show()

####### per m = 20 passos ######

E = []
steps = range(1,20)
for n in steps:
    t, y = Euler(odef, a, b, y0, n)
    E.append(abs(yEx_b - y[-1,0]))


# Plots
# Plot de la solució de l'últim n
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
plt.title("Euler method")
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
plt.title("Convergència d'Euler")
plt.grid()
plt.show()

##################################RK 4 #################### repetim tot
E = []
steps = range(1,11)
for n in steps:
    t, y = RK4(odef, a, b, y0, n)
    E.append(abs(yEx_b - y[-1,0]))
error10 = E[-1]
# Plots
# Plot de la solució de l'últim n
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
plt.title("RK4")
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
plt.title("Convergència d'RK4")
plt.grid()
plt.show()

####### per m = 20 passos ######

E = []
steps = range(1,21)
for n in steps:
    t, y = RK4(odef, a, b, y0, n)
    E.append(abs(yEx_b - y[-1,0]))

error20 = E[-1]
# Plots
# Plot de la solució de l'últim n
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
plt.title("RK4")
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
plt.title("Convergència d'RK4")
plt.grid()
plt.show()
print(error10)
print(error20)
print(error10/error20)


#####################EULER ENREREE#############################
def EulerEnrere(A, initialTime, finalTime, alpha, nOfSteps):
    h = (finalTime - initialTime) / nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps + 1)
    y1 = np.zeros((nOfSteps+1,len(alpha)))
    y1[0,:] = alpha
    
    # M = I - h*A (Matriu constant per al mètode implícit)
    # Només cal calcular M una vegada fora del bucle.
    M = np.eye(len(alpha)) - h*A
    
    for i in np.arange(0,nOfSteps):
        # Resolució del sistema lineal: M * y[i+1] = y[i]
        y1[i+1,:] = np.linalg.solve(M, y1[i,:])
        
    return t, y1


y0 = np.array([0.,1.])#initial condition y(0)
a = 0.
b = 1.
yEx_b= np.exp(b)*np.sin(b)

###### Càlcul de Convergència amb Euler Enrere ######
E = []
steps = range(1,50)
# NOTA: La crida ha de passar la matriu A, no la funció odef.
for n in steps:
    t, y = EulerEnrere(A, a, b, y0, n) 
    E.append(abs(yEx_b - y[-1,0]))

# Plots de Solució (últim n=9)
plt.figure()
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
# Títol corregit
plt.title("Euler Enrere Solució (N=9)") 
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.figure()
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
# Títol corregit
plt.title("Convergència d'Euler Enrere (Ordre 1)") 
plt.grid()
plt.show()

#######################ARA FEM-HO EULER ENRERE PER UN SISTEMA GENERIC (NO LINEAL)
def EulerEnrere2(f, initialTime, finalTime, alpha, nOfSteps): 
    h = (finalTime-initialTime)/nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps+1)  # FIX
    y = np.zeros((nOfSteps+1,len(alpha)))
    y[0,:] = alpha
    for i in range(nOfSteps):
        def g(y_next): 
            return y[i,:] + h*f(t[i+1], y_next) - y_next
        yaprox = y[i,:] + h*f(t[i], y[i,:])
        y[i+1,:] = fsolve(g, yaprox)
    return t, y

def EulerEnrere3(f, a, b, alpha, nOfSteps):
    h = (b - a)/nOfSteps
    y = np.zeros((nOfSteps + 1, len(alpha)))
    t = np.arange(a, b + h, h)
    y[0, :] = alpha
    
    for i in np.arange(0, nOfSteps):
        ti = t[i + 1]
        yi = y[i, :]
        gi = lambda y: yi + h*f(ti, y) - y
        y[i + 1, :] = fsolve(gi, np.zeros(len(alpha)))
    
    return t, y

y0 = np.array([0.,1.])#initial condition y(0)
a = 0.
b = 1.
yEx_b= np.exp(b)*np.sin(b)

###### Càlcul de Convergència amb Euler Enrere ######
E = []
steps = range(1,21)
# NOTA: La crida ha de passar la matriu A, no la funció odef.
for n in steps:
    t, y = EulerEnrere2(odef, a, b, y0, n) 
    E.append(abs(yEx_b - y[-1,0]))
error20 = E[-1]
# Plots de Solució (últim n=9)
plt.figure()
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
# Títol corregit
plt.title("Euler Enrere Solució (N=9)") 
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.figure()
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
# Títol corregit
plt.title("Convergència d'Euler Enrere (Ordre 1)") 
plt.grid()
plt.show()

####### doble pasos ###################
E = []
steps = range(1,41)
# NOTA: La crida ha de passar la matriu A, no la funció odef.
for n in steps:
    t, y = EulerEnrere3(odef, a, b, y0, n) 
    E.append(abs(yEx_b - y[-1,0]))
error40 = E[-1]
# Plots de Solució (últim n=9)
plt.figure()
plt.plot(t, y[:,0], 'o-')
plt.plot(t, y[:,1], 'o-')
plt.legend(["y1","y2"])
# Títol corregit
plt.title("Euler Enrere Solució (N=9)") 
plt.grid()
plt.show()

# Plot de l'error en escala log-log
plt.figure()
plt.loglog(steps, E, marker='o')
plt.xlabel("Nombre de passos")
plt.ylabel("Error en y1(b)")
# Títol corregit
plt.title("Convergència d'Euler Enrere (Ordre 1)") 
plt.grid()
plt.show()

print(error20)
print(error40)
print(error20/error40)





