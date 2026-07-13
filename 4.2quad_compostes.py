from quadraturaGauss import quadraturaGauss
import numpy as np
import scipy
import matplotlib.pyplot as plt
from quad_simple import newtonsimple

def trapeziCompost(f,a,b,m): 
    x = np.linspace(a, b, m+1)
    h = (b-a)/(m) 
    
    suma = 0
    for i in range(1,m): 
        suma += f(x[i])
    I = (h/2)*(f(a) + 2*suma + f(b))
    return I


def SimpsonCompost(f,a,b,m): 
    x = np.linspace(a, b, 2*m+1)
    h = (b-a)/(2*m)
    
    suma = 0
    for i in range(m): 
        suma += f(x[2*i-2])+4*f(x[2*i-1]) +f(x[2*i])   
    
    return (h/3)*(suma)


def GaussCompost(f,a,b, m, n): 
    pts = np.linspace(a, b, m+1)
    z, w = quadraturaGauss(n)

    suma = 0
    for i in range(m): 
        a = pts[i]
        b = pts[i+1]
        x = (b-a)/2*z + (a+b)/2
        suma += (b-a)/2*np.sum(w*f(x))
    return suma
    
    
    

def f(x): 
    return np.exp(-x*x)

def g(x): 
    return 1/(1+16*x*x)
    
    
a = -1
b = 1
it = 10
eT = np.zeros(it)
eS = np.zeros(it)
eG = np.zeros(it)
iex1 = np.sqrt(np.pi)*scipy.special.erf(1)
iex2 = np.arctan(4)/2

print(trapeziCompost(f, a, b, 100))
print(SimpsonCompost(f, a, b, 100))
print(GaussCompost(f, a, b, 11,12))


for m in range(1,it+1): 
    n = 3
    trapezi = trapeziCompost(f, a, b, m)
    simpson = SimpsonCompost(f, a, b, m)
    gauss = GaussCompost(f, a, b, m, n)

    #print(np.abs(iex-iaprox))
    
    eT[m-1] = np.abs(iex1-trapezi)
    eS[m-1] = np.abs(iex1-simpson)
    eG[m-1] = np.abs(iex1-gauss)

plt.semilogy(range(1, len(eT)+1), eT, marker='o',label = 'trapezi')
plt.semilogy(range(1, len(eS)+1), eS, marker='o',label = 'simpson')
plt.semilogy(range(1, len(eG)+1), eG, marker='o',label = 'gauss')
plt.legend()
plt.grid(True)
plt.show()

leT = np.log10(eT)
leS = np.log10(eS)
leG = np.log10(eG)
xx = np.linspace(1, 11, 10)
xxx = np.log10(xx)
plt.plot(xxx, leT, marker='o', label='T-C')
plt.plot(xxx, leS, marker='o', label='S-C')
plt.plot(xxx, leG, marker='o', label='G-C (3 punts)')

plt.xlabel('log(nombre de punts)')
plt.ylabel('log(Error relatiu)')
plt.title("Convergència de mètodes d'integració numèrica")
plt.grid(True)
plt.legend()
plt.show()

