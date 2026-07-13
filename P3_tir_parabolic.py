import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve


def odef(t,x): 
    v = np.array([x[2],x[3]])
    mod = np.linalg.norm(v)
    return np.array([x[2], x[3], -R*mod*x[2], -R*mod*x[3]+g])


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

R = 0.00132
g = -9.8
x0 = np.array([0.,0.,100.*np.cos(np.pi/4),100*np.sin(np.pi/4)])
#####################################QUESTIÓ 1 ########################################
print('####### QUESTIO 1 ############')
a = 0.
b = 10.
t, x1 = Euler(odef, a, b, x0, 20)
t, x2 = RK4(odef, a, b, x0, 20)
print(f"Coordenades del punt amb mètode Euler: x = {x1[-1][0]}, y = {x1[-1][1]}")
print(f"Coordenades del punt amb mètode RK4: x = {x2[-1][0]}, y = {x2[-1][1]}")

# Plots
# Plot de la solució de l'últim n
plt.plot(x1[:,0], x1[:,1], '*-')
plt.plot(x2[:,0], x2[:,1], 'o-')
plt.legend(["EULER","RK4"])
plt.title("TRAJECTÒRIA PROJECTIL per m = 20")
plt.grid()
plt.show()

#Repetim per m = 100
t, x1 = Euler(odef, a, b, x0, 100)
t, x2 = RK4(odef, a, b, x0, 100)
plt.plot(x1[:,0], x1[:,1], '*-')
plt.plot(x2[:,0], x2[:,1], 'o-')
plt.legend(["EULER","RK4"])
plt.title("TRAJECTÒRIA PROJECTIL per m = 100")
plt.grid()
plt.show()
#####################################QUESTIÓ 2 ########################################
print()
print('####### QUESTIO 2 ############')
t, x1E = Euler(odef, a, b, x0, 200)
t, x1RK = RK4(odef, a, b, x0, 200)

t, x2E = Euler(odef, a, b, x0, 400)
t, x2RK = RK4(odef, a, b, x0, 400)

xmE = np.array([x1E[-1,0],x1E[-1,1]])
x2mE = np.array([x2E[-1,0],x2E[-1,1]])
xmRK = np.array([x1RK[-1,0],x1RK[-1,1]])
x2mRK = np.array([x2RK[-1,0],x2RK[-1,1]])

E_Euler = np.linalg.norm(xmE - x2mE)
r_Euler = E_Euler/np.linalg.norm(x2mE)

E_RK4 = np.linalg.norm(xmRK - x2mRK)
r_RK4 = E_RK4/np.linalg.norm(x2mRK)

print(f"E_Euler: {E_Euler}")
print(f"r_Euler: {r_Euler}")
print(f"E_RK4: {E_RK4}")
print(f"r_RK4: {r_RK4}")

#####################################QUESTIÓ 3 ########################################
print()
print('####### QUESTIO 3 ############')
vE_Euler = []
vr_Euler = []
vE_RK4 = []
vr_RK4 = []

steps = np.array([2**i for i in range(1, 12)])

for m in steps: 

    t, x1E = Euler(odef, a, b, x0, m)
    t, x1RK = RK4(odef, a, b, x0, m)

    t, x2E = Euler(odef, a, b, x0, 2*m)
    t, x2RK = RK4(odef, a, b, x0, 2*m)

    xmE = np.array([x1E[-1,0],x1E[-1,1]])
    x2mE = np.array([x2E[-1,0],x2E[-1,1]])
    xmRK = np.array([x1RK[-1,0],x1RK[-1,1]])
    x2mRK = np.array([x2RK[-1,0],x2RK[-1,1]])

    vE_Euler.append(np.linalg.norm(xmE - x2mE))
    vr_Euler.append((vE_Euler[-1]/np.linalg.norm(x2mE)))

    vE_RK4.append(np.linalg.norm(xmRK - x2mRK))
    vr_RK4.append((vE_RK4[-1]/np.linalg.norm(x2mRK)))
    

plt.title('Gràfica convergència error absolut')
plt.loglog(steps, vE_Euler, marker = 'o', base = 2, label = 'Euler')
##PER A RK4 HEM DE MULTIPLICAR STEPS*4, ja que per cada step fem 4 avaluacions de f,
#tot i que no afecti el pendent, fa que la gràfica de RK4 es desplaçi a la dreta
plt.loglog(4*steps, vE_RK4, marker = 'o', base = 2, label = 'RK4')
plt.xlabel("Número d'avaluacions de la funció (Cost)")
plt.ylabel("Error Relatiu Estimat")
plt.legend()
plt.grid(True, which="both", ls="-")
plt.show()

plt.title('Gràfica convergència error relatiu')
plt.loglog(steps, vr_Euler, marker = 'o', base = 2, label = 'Euler')
#AQUI FEM EL MATEIX QUE ABANS, AVALUACIONS = 4*STEPS
plt.loglog(4*steps, vr_RK4, marker = 'o', base = 2, label = 'RK4')
plt.xlabel("Número d'avaluacions de la funció (Cost)")
plt.ylabel("Error Relatiu Estimat")
plt.legend()
plt.grid(True, which="both", ls="-")
plt.show()

steps = np.array([2**i for i in range(1, 12)])

s1 = np.log(steps[-1])
s2 = np.log(steps[-2])
#AQUI EL MATEIX, TOT I QUE NO CALDRIA PERQUE NO AFECTA AL PENDENT, les avaluacions són 4*step
s1RK = np.log(4*steps[-1])
s2RK = np.log(4*steps[-2])
pendent_Euler_abs = (np.log(vE_Euler[-1])-np.log(vE_Euler[-2]))/(s1-s2)
pendent_Euler_rel = (np.log(vr_Euler[-1])-np.log(vr_Euler[-2]))/(s1-s2)
pendent_RK4_abs = (np.log(vE_RK4[-1])-np.log(vE_RK4[-2]))/(s1RK-s2RK)
pendent_RK4_rel = (np.log(vr_RK4[-1])-np.log(vr_RK4[-2]))/(s1RK-s2RK)

print('pendent_Euler_abs: ', pendent_Euler_abs)
print('pendent_Euler_rel: ', pendent_Euler_rel)
print('pendent_RK4_abs: ', pendent_RK4_abs)
print('pendent_RK4_rel: ', pendent_RK4_rel)

#####################################QUESTIÓ 4 ########################################
print()
print('####### QUESTIO 4 ############')

#PER DEFECTE atol = 1e-6 (absolut) i rtol = 1e-3 (relatiu)
sol = solve_ivp(odef, [a, b], x0)
n_avaluacions = sol.nfev
y = sol.y
print(f"El número d'avaluacions per assolir un error absolut de 1e-6 i un error relatiu de 1e-3 és {n_avaluacions}")
print(f"Coordenades del punt amb mètode RK45: x = {y[0][-1]}, y = {y[1][-1]}")
t, x1 = Euler(odef, a, b, x0, 20)
t, x2 = RK4(odef, a, b, x0, 20)
plt.plot(x1[:,0], x1[:,1], '*-')
plt.plot(x2[:,0], x2[:,1], 'o-')
plt.plot(y[0], y[1], 'o-')
plt.legend(["EULER","RK4", "RK45"])
plt.title("TRAJECTÒRIA PROJECTIL COMPARACIÓ MÈTODES")
plt.grid()
plt.show()

# atol = 1e-10 (absolut) i rtol = 1e-12 (relatiu)
sol = solve_ivp(odef, [a, b], x0, atol = 1e-10, rtol = 1e-12)
n_avaluacions = sol.nfev
y = sol.y
print(f"El número d'avaluacions per assolir un error absolut de 1e-15 i un error relatiu de 1e-12 és {n_avaluacions}")
print(f"Coordenades del punt amb mètode RK45: x = {y[0][-1]}, y = {y[1][-1]}")


###TORNO A DIBUIXAR GRÀFIQUES AMB BASE 10 PER TROBAR ERRROR 1e-6

plt.title('Gràfica convergència error absolut2')
plt.loglog(steps, vE_Euler, marker = 'o', base = 10, label = 'Euler')
##PER A RK4 HEM DE MULTIPLICAR STEPS*4, ja que per cada step fem 4 avaluacions de f,
#tot i que no afecti el pendent, fa que la gràfica de RK4 es desplaçi a la dreta
plt.loglog(4*steps, vE_RK4, marker = 'o', base = 10, label = 'RK4')
plt.xlabel("Número d'avaluacions de la funció (Cost)")
plt.ylabel("Error Relatiu Estimat")
plt.legend()
plt.grid(True, which="both", ls="-")
plt.show()

plt.title('Gràfica convergència error relatiu2')
plt.loglog(steps, vr_Euler, marker = 'o', base = 10, label = 'Euler')
#AQUI FEM EL MATEIX QUE ABANS, AVALUACIONS = 4*STEPS
plt.loglog(4*steps, vr_RK4, marker = 'o', base = 10, label = 'RK4')
plt.xlabel("Número d'avaluacions de la funció (Cost)")
plt.ylabel("Error Relatiu Estimat")
plt.legend()
plt.grid(True, which="both", ls="-")
plt.show()

#####################################QUESTIÓ 5 ########################################
print()
print('####### QUESTIO 5 ############')
a = 0
b = 30
R = 0.00132
g = -9.8

x0 = np.array([0.,0.,100.*np.cos(np.pi/4),100*np.sin(np.pi/4)])

def terra(t, y):
    return y[1]

terra.terminal = True   # atura la simulació quan passa
terra.direction = -1    # només quan baixa (de positiva a 0)

sol = solve_ivp(odef, [a, b], x0, events=terra)

y = sol.y

# temps i posició final quan toca terra
t_ground = sol.t_events[0][0]
x_ground = sol.y_events[0][0][0]

print("El projectil toca terra a t =", t_ground, "s")
print("Distància horitzontal recorreguda =", x_ground, "m")

b = 11.8
sol = solve_ivp(odef, [a, b], x0, events=terra)
y = sol.y
t, x1 = Euler(odef, a, b, x0, 20)
t, x2 = RK4(odef, a, b, x0, 20)

plt.plot(x1[:,0], x1[:,1], '*-')
plt.plot(x2[:,0], x2[:,1], 'o-')
plt.plot(y[0], y[1], 'o-')
plt.legend(["EULER","RK4", "RK45 (solve_ivp)"])
plt.title("GRÀFICA TRAJECTÒRIA FINS TOCAR TERRA")
plt.grid()
plt.show()

#####################################QUESTIÓ 6 ########################################
print()
print('####### QUESTIO 6 ############')

#Creem una funció que fagi de caixa negre i retorni la distancia x en la que toca el terra
#Definim la funcio dist(theta) = f(theta) - 500, on f es la funcio caixa negra esmentada
#Llavors el problema es tradueix en resoldre un zero de la funcio dist

def dist(theta): 
    a = 0.
    b = 20.
    x0 = np.array([0.,0.,100.*np.cos(theta),100*np.sin(theta)], dtype = object)
    sol = solve_ivp(odef, [a, b], x0, events=terra)
    x_ground = sol.y_events[0][0][0]
    '''
    if theta <= np.pi/2: 
        return x_ground - 500
    return x_ground + 500
    '''
    return np.abs(x_ground - 500)

##CÀLCUL DE SOLUCIONS AMB DIFERENTS C.I.
theta0 = np.pi/4
theta_optima = fsolve(dist, theta0)
print(theta_optima)

theta0 = np.pi/8
theta_optima = fsolve(dist, theta0)
print(theta_optima)

theta0 = np.pi/12
theta_optima = fsolve(dist, theta0)
print(theta_optima)

theta0 = np.pi/3
theta_optima = fsolve(dist, theta0)
print(theta_optima)


xx = np.linspace(0, np.pi/2, 1000)
yy = []
for x in xx: 
    yy.append(dist(x))
yy = np.array(yy)
plt.axhline(0, color='black', linestyle='-', linewidth=1)
plt.plot(xx, yy, 'o-')

plt.title("GRÀFICA DISTÀNCIA SEGONS L'ANGLE")
plt.grid()
plt.show()
