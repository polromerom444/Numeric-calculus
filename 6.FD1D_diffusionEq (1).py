# Solution of the 1D parabolic equation u_t=nu*u_xx for x in (a,b), t in (0,T)
# with constant boundary conditions

import numpy as np
from scipy.sparse import diags
import matplotlib.pyplot as plt
# from fweulerbweuler import explicitDirichlet, implicitDirichlet

# Definicio del problema
a = 0
b = 1
finalT = .1
nu = 1
BC = 'DD'
ua = 0
ub = 0
# Discretitzacio
nOfIntervals = 10
nOfTimeSteps = 20



def initialCondition(x):
    return 2*np.sin(np.pi*x)
    # return 1-2*np.abs(x-0.5)


def buildSystem(a, b, nOfIntervals, nu, BCtype, BCvalue_a, BCvalue_b):
    Dx = (b - a) / nOfIntervals
    if BCtype == 'DD':
        dm = nOfIntervals - 1
    elif BCtype == 'NN':
        dm = nOfIntervals + 1
    A = (nu/Dx**2) * diags([1, -2, 1], [-1, 0, 1], shape=(dm,dm)).toarray()
    F = np.zeros(dm)
    if BCtype == 'DD':
        F[0] = nu * BCvalue_a / Dx**2
        F[-1] = nu * BCvalue_b / Dx ** 2
    elif BCtype == 'NN':
        A[0, 1] = 2 * nu / Dx**2
        A[-1, -2] = 2 * nu / Dx**2
        F[0] = 2 * nu * BCvalue_a / Dx
        F[-1] = 2 * nu * BCvalue_b / Dx
    return A, F


def fwEuler(A, F, U0, T, nOfTimeSteps, BCtype, BCvalue_a, BCvalue_b):
    dm = len(U0)
    U = np.zeros((dm, nOfTimeSteps+1))
    U[:, 0] = U0
    if BCtype == 'DD':
        U[0, :] = BCvalue_a
        U[-1, :] = BCvalue_b
        ind = np.arange(1, dm-1)
    elif BCtype == 'NN':
        ind = np.arange(dm)

    Dt = T / nOfTimeSteps
    for n in range(nOfTimeSteps):
        Un = U[ind, n]
        U[ind, n+1] = Un + Dt*(A@Un + F)
    return U

def bwEuler(A, F, U0, T, nOfTimeSteps, BCtype, BCvalue_a, BCvalue_b):
    dm = len(U0)
    U = np.zeros((dm, nOfTimeSteps+1))
    U[:, 0] = U0
    if BCtype == 'DD':
        U[0, :] = BCvalue_a
        U[-1, :] = BCvalue_b
        ind = np.arange(1, dm-1)
    elif BCtype == 'NN':
        ind = np.arange(dm)

    Dt = T / nOfTimeSteps
    for n in range(nOfTimeSteps):
        Un = U[ind, n]
        K = np.eye(len(A[0, :])) - Dt*A
        b = Un+Dt*F
        U[ind, n+1] = np.linalg.solve(K, b)
    return U

# for i in range(2, 17, 2): 
#     nOfIntervals = 10*i
#     nOfTimeSteps = 40*(i**2)
    
A, F = buildSystem(a, b, nOfIntervals, nu, 'DD', ua, ub)
x = np.linspace(a, b, nOfIntervals+1)
U0 = initialCondition(x)
U_fw = fwEuler(A, F, U0, finalT, nOfTimeSteps, 'DD', ua, ub)
    
n = nOfIntervals//2
m_values = np.array([10*(2**m) for m in range (7)])

for i in m_values:
    A, F = buildSystem(a, b, i, nu, 'DD', ua, ub)
    x = np.linspace(a, b, i+1)
    U0 = initialCondition(x)
    U_fw = fwEuler(A, F, U0, finalT, nOfTimeSteps, 'DD', ua, ub)
    U_bw = bwEuler(A, F, U0, finalT, nOfTimeSteps, 'DD', ua, ub)
    print(U_fw[n,-1])
    print(U_bw[n, -1])

    plt.plot(x, U_fw)
    plt.grid(True)
    plt.title("Euler")
    plt.show()
    
    plt.plot(x, U_bw)
    plt.title("Euler enrere")
    plt.show()


# Q1: Dona un resultat raonable
# Q2: nu=4 sortim de la regió d'estabilitat i el mètode no és estable i amb nu=0.25 no sortim de la
# regió d'estabilitat
# Q3: En aquest cas, continuem a la regió d'estabilitat (1*(10)/100 = 0.1)/Continua sent estable, en augmentar el temps
# la temperatura s'estabilitza/si incrementem la T final, la \delta t també incrementa
# Q4: Necessitem 40*2² passos
# Q5: Si T=.5, estem fent l'interval inicial 5 cops més grans, per tant, cada step és 5 cops més gran
#  => steps = 5*steps, ídem per T=1, T=2 / La solució és estable
# Q6: 1.245, hem comprovat amb diferents intervals i steps per assegurar 3 x.s.c
# EULER ENRERE:
# Q3: Observem el comportament esperat ja que el mètode d'Euler no és estable i euler enrere sí, perquè
#     és incondicionalment estable
# Q4: 0.25 --> els dos mètodes són estables, 1 --> també són estables, 4 --> euler no estable i euler enrere sí
# Q5: SI incrementem nOfTimeSteps els dos mètodes convergeixen a la mateixa solució, si incrementem nOfIntervals,
#     no convergeixen cap al mateix valor, perquè Euler no és estable
#     No convergeixen cap a la mateixa solució, perquè només estem modificant un dels dos paràmetres numèrics dels que
#     depèn l'error. Sabem que E \approx c_1 \Delta x² + c_2\Delta t, per tant, si fem un dels errors (espaial o temporal)
#     tendint cap a zero, la solució tendirà cap a la solució més l'error restant que no modifiquem.