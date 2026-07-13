import numpy as np
import matplotlib.pyplot as plt

from mesh            import X,T,Nint,plotMesh,dofsToCoords,coordsToDofs
from differentiation import derivadaNumerica,hessianaNumerica
from distortion      import calculaDistorsioMalla

#------------------------------------------------------------------------------
#
# Completar el codi per determinar la posicio dels nodes interiors que
# minimitza la distorsio de la malla. 
# Abans de fer servir el metode de Newton, cal completar la funcio
# calculaDistorsioMalla
#  ...
#  ...
#  ...
#
#------------------------------------------------------------------------------

# Plot initial mesh configuration
plotMesh(X,'Initial mesh')
res = calculaDistorsioMalla(X, T)
print('Distorsio inicial: ',res)


def newton_raphson(x0, tol, maxiter, F): 
    r = []
    for i in range(maxiter): 
        if (np.linalg.norm(derivadaNumerica(F,x0))) < tol:
            break
        x1 = x0 + np.linalg.solve(hessianaNumerica(F,x0), -derivadaNumerica(F,x0))
        r.append(np.abs(np.linalg.norm(x0-x1))/np.linalg.norm(x1))
        X = dofsToCoords(x0)
        plotMesh(X, f"iteració: {i}")
        x0 = x1
    return x0, r

def F(y): 
    return calculaDistorsioMalla(dofsToCoords(y), T)

# Convert your mesh coordinates to a vector with the dofs
y = coordsToDofs(X)
# Convert you vector with the dofs back to mesh coordinates
X = dofsToCoords(y)

tol = 1e-9
maxiter = 100

#Comprovem el que ens diu l'enunciat de la pràctica dels valors inicials de jacobiana i residu
print('Primera component vector residu:',derivadaNumerica(F, y)[0])
print('Primera component de la matriu jacobiana:',hessianaNumerica(F, y)[0][0])

y, r = newton_raphson(y, tol, maxiter, F)
X = dofsToCoords(y)
res = calculaDistorsioMalla(X, T)
print('Posició final primer node interior', X[0])
print('Distorsio final: ',res)
plotMesh(X,'Final mesh')
plt.title("Gràfica de convergència")
plt.semilogy(range(1, len(r)+1), r, marker='o')


