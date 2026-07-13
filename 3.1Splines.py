import numpy as np
import matplotlib.pyplot as plt
import scipy.interpolate

dataX = np.array([0, 1, 3, 4, 5, 7])
dataY = np.array([1, 1.25, 1, 0.5, 0, 0.4])


def calculaDerivada(x,y):
    n = len(dataX) -1
    der = np.zeros(n+1)
    der[0] = (dataY[1] - dataY[0]) / (dataX[1] - dataX[0])
    # for i in range(1,len(dataX)-1):
    #    der[i] = (dataY[i+1] - dataY[i-1]) / (dataX[i+1] - dataX[i-1])
    i = np.arange(1, n)
    der[i] = (dataY[i+1] - dataY[i-1]) / (dataX[i+1] - dataX[i-1])
    der[n] = (dataY[-1] - dataY[-2]) / (dataX[-1] - dataX[-2])
    return der

#------------------------------------------------------------
# Spline cubic amb aproximació de les derivades
#------------------------------------------------------------
der = calculaDerivada(dataX, dataY)

#dataY = np.zeros(len(dataX))
#der = np.zeros(len(dataX))
#dataY[2] = 1 #tercer el. de la base
#der[3] = 1
#l'element de la base es la funcio blava i posar 1 alla on volem i la resta 0
splineCubicC1 = scipy.interpolate.CubicHermiteSpline(dataX, dataY, der)
print('Coeficients del spline: ', splineCubicC1.c)

x = np.arange(0,7.02,0.05)
y1 = splineCubicC1(x)
dy1 = splineCubicC1(x, nu = 1)   # primera derivada del spline
d2y1 = splineCubicC1(x, nu = 2)  # segona derivada del spline
plt.plot(dataX, dataY,'k*')
plt.plot(x,y1,label = 'S')
plt.plot(x,dy1,label = 'dS')
plt.plot(x,d2y1, label = 'd2S')
plt.title('Spline cubic C1 i les seves derivades')
plt.grid()
plt.legend()
plt.show()

n = len(dataX) 
h = np.zeros(n-1)
t = np.zeros(n-1)

for i in range(n-1): 
    h[i] = dataX[i+1]-dataX[i]
    t[i] = dataY[i+1]-dataY[i]
    
lamb = np.zeros(n-2)
mu = np.zeros(n-2)
e = np.zeros(n-2)

for i in range(n-2): 
    lamb[i] = h[i+1]/(h[i+1]+h[i])
    mu[i] = h[i]/(h[i+1]+h[i])
    e[i] = (3/(h[i+1]+h[i]))*((h[i+1]/h[i])*t[i] + (h[i]/h[i+1])*t[i+1])
#print(lamb, mu, e)

A = np.zeros((n,n))
for i in range(n-2): 
    A[i][i+1] = 2
    A[i][i] = lamb[i]
    A[i][i+2] = mu[i]
A[n-2][0] = 2
A[n-2][1] = 1
A[n-1][n-2] = 1
A[n-1][n-1] = 2
e = np.append(e, 3*t[0]/h[0])   
e = np.append(e, 3*t[n-2]/(h[n-2]))
#e = np.append(e, 3*t[n-2]*(2*h[n-2] -1))


der = np.linalg.solve(A, e)    
splineCubicC1 = scipy.interpolate.CubicHermiteSpline(dataX, dataY, der)
print('Coeficients del spline: ', splineCubicC1.c)

x = np.arange(0,7.02,0.05)
y1 = splineCubicC1(x)
dy1 = splineCubicC1(x, nu = 1)   # primera derivada del spline
d2y1 = splineCubicC1(x, nu = 2)  # segona derivada del spline
plt.plot(dataX, dataY,'k*')
plt.plot(x,y1,label = 'S')
plt.plot(x,dy1,label = 'dS')
plt.plot(x,d2y1, label = 'd2S')
plt.title('Spline cubic C2 i les seves derivades')
plt.grid()
plt.legend()
plt.show() 

##per comprovar usar la funcio 
#splineCubicC2 = scipy.interpolate.CubicSpline(dataX,dataY, bc_type=((2,0.0),(2,0.0)))  
# i fer igual que en el c1 arrange x, y1, dy1, d2y1.....


