import numpy as np


n = 9
M = np.zeros((n,n))

A = np.zeros((n,n))
I = np.eye(n)

for i in range(n):
    A[i][i] = -2

for i in range(n-1):
    A[i+1][i] = 1
    A[i][i+1] = 1
 
deltaX = 1/(n+1)
M = (1/(deltaX**2))*A -100*I

vaps = np.linalg.eigvals(M)
print(vaps)
print('VAP MÍNIM: ', vaps[0])