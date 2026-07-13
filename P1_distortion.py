import numpy as np
import matplotlib.pyplot as plt
from mesh import X, T, Nint

A = np.array([[1, -np.sqrt(3.) / 3], [0, 2 * np.sqrt(3.) / 3]],dtype=float)

def ntri(X, T, e): 
    Te1 = X[T[e, 1]] - X[T[e, 0]]
    Te2 = X[T[e, 2]] - X[T[e, 0]]
    Te = np.array([Te1,Te2])
    Dphi = (Te.T)@A
    
    return ((np.linalg.norm(Dphi, 'fro'))**2)/(2*(np.abs(np.linalg.det(Dphi))))


def calculaDistorsioMalla(X, T): 
    #raise Exception('CODE HERE THE DISTORTION OF THE MESH')
    Ntri = len(T)
    someNumber=0.0
    for e in range(Ntri): 
        someNumber = someNumber + (ntri(X, T, e))**2

    return np.sqrt(someNumber)
