import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import Polynomial
from numpy.polynomial.polynomial import polymul, polyval
# import scipy 
from scipy import integrate


# Probem settings
a = -1
b = 1
def f(x):
    return 1/(1+25*(x**2))



#------------------------------------------------------------
# Exemple: aproximem un conjunt de numPts punts (dataX, dataY)
# mitjançant un polinomi i amb el criteri de mínims quadrats
#------------------------------------------------------------
numPts = 101
degree2 = 2
degree4 = 4
degree6 = 6
degree8 = 8
degree10 = 10
dataX = np.linspace(-1,1, numPts)
dataY = f(dataX)

# Obtenim els coeficients del polinomi i l'avaluem en els punts que fem servir per dibuixar
poly2 = Polynomial.fit(dataX,dataY,degree2)
xx2 = np.linspace(-1,1, 101)
yy2 = poly2(xx2)

poly4 = Polynomial.fit(dataX,dataY,degree4)
xx4 = np.linspace(-1,1, 101)
yy4 = poly4(xx4)

poly6 = Polynomial.fit(dataX,dataY,degree6)
xx6 = np.linspace(-1,1, 101)
yy6 = poly6(xx6)

poly8 = Polynomial.fit(dataX,dataY,degree8)
xx8 = np.linspace(-1,1, 101)
yy8 = poly8(xx8)

poly10 = Polynomial.fit(dataX,dataY,degree10)
xx10 = np.linspace(-1,1, 101)
yy10 = poly10(xx10)

vpoly = np.array([poly2, poly4, poly6, poly8, poly10])
vxx = np.array([xx2, xx4, xx6, xx8, xx10])
vyy = np.array([yy2, yy4, yy6, yy8, yy10])
deg = [2, 4, 6, 8, 10]

# Representem gràficament els resultats
plt.plot(dataX, dataY, 'k', label = 'f(x) = 1/(1+25x^2)')
plt.plot(xx2, yy2, label='grau = {}'.format(degree2))
plt.plot(xx4, yy4, label='grau = {}'.format(degree4))
plt.plot(xx6, yy6, label='grau = {}'.format(degree6))
plt.plot(xx8, yy8, label='grau = {}'.format(degree8))
plt.plot(xx10, yy10, label='grau = {}'.format(degree10))

plt.title('Polinomi mínims quadrats')
plt.legend()
plt.show()

# I calculem l'error de l'aproximació

for i in range(len(vpoly)):
    aproxY = vpoly[i](dataX)
    E = np.sqrt(np.sum( (dataY - aproxY)**2))
    func = lambda x: (f(x) - vpoly[i](x))**2
    # r = np.sqrt(scipy.integrate.quad(func, a, b))
    r = np.sqrt(integrate.quad(func, a, b))
    print('\nMínims quadrats amb ' + str(numPts) + ' punts i un polinomi de grau ' + str(deg[i]))
    print('E = ' + str(E) + ', int(res(x)) = ' + str(r[0]))
#################fins aqui POLINOMI DE MINIMS QUADRATS ######################

################# POLINOMI INTERPOLADOR ########################################
plt.plot(dataX, dataY, 'k', label = 'f(x) = 1/(1+25x^2)')
for i in range(5):
    numPts = deg[i]+1
    degree = deg[i]
    dataX = np.linspace(-1,1, numPts)
    dataY = f(dataX)
    poly = Polynomial.fit(dataX,dataY,degree)
    xx = np.linspace(-1,1, 100)
    yy = poly(xx)
    plt.plot(xx, yy, label='grau = {}'.format(degree))
    plt.title('Interpolador grau')
    plt.legend()

    # I calculem l'error de l'aproximació
    aproxY = poly(dataX)
    E = np.sqrt(np.sum( (dataY - aproxY)**2))
    func = lambda x: (f(x) - poly(x))**2
    # r = np.sqrt(scipy.integrate.quad(func, a, b))
    r = np.sqrt(integrate.quad(func, a, b))
    print('\nMínims quadrats amb ' + str(numPts) + ' punts i un polinomi de grau ' + str(degree))
    print('E = ' + str(E) + ', int(res(x)) = ' + str(r[0]))

plt.show()

##########################################################################################

####################################LEGENDRE#################################################3
p0 = np.polynomial.legendre.leg2poly([1])
p1 = np.polynomial.legendre.leg2poly([0,1])
p2 = np.polynomial.legendre.leg2poly([0,0,1])
p3 = np.polynomial.legendre.leg2poly([0,0,0,1])
p4 = np.polynomial.legendre.leg2poly([0,0,0,0,1])
p5 = np.polynomial.legendre.leg2poly([0,0,0,0,0,1])
p6 = np.polynomial.legendre.leg2poly([0,0,0,0,0,0,1])
p7 = np.polynomial.legendre.leg2poly([0,0,0,0,0,0,0,1])
p8 = np.polynomial.legendre.leg2poly([0,0,0,0,0,0,0,0,1])
p9 = np.polynomial.legendre.leg2poly([0,0,0,0,0,0,0,0,0,1])
p10 = np.polynomial.legendre.leg2poly([0,0,0,0,0,0,0,0,0,0,1])



plt.plot(np.linspace(-1,1,100), f(np.linspace(-1,1,100)), color ="k")
for i in range(2,11,2):
    c = np.zeros(i+1)
    for j in range(i):
        r = np.zeros(j+1)
        r[-1] = 1
        p = np.polynomial.legendre.leg2poly(r)
        func = lambda x: (1/(1+25*(x**2)))* Polynomial(p)(x)
        integral = integrate.quad(func, a, b)[0]
        prod= polymul(p,p) 
        func = lambda x: Polynomial(prod)(x)
        norma = integrate.quad(func,-1,1)[0]
        c[j] = integral/norma
    p = np.polynomial.legendre.leg2poly(c)
    poly = lambda x: Polynomial(p)(x)
    xx = np.linspace(-1,1,100)
    yy = poly(xx)
    plt.plot(xx,yy, label = 'grau = {}'.format(i))
    plt.title("Legendre")
    plt.legend()
    print("Legendre meu",c, "\n")
plt.show()

print('Coef. del polinomi de Legendre de grau 2: ',p2)
print('Coef. del polinomi de Legendre de grau 3: ',p3)
# # Calculem els coeficients del polinomi p2*p2
prod = polymul(p2, p2)
# # i fem servir la funció Polynomial per convertir-lo en una funció polinòmica
func = lambda x: Polynomial(prod)(x)
# # La funció scipy.integrate.quad aproxima integrals definides
# # (el resultat és una tupla amb el valor de la integral i una estimació de l'error)
res = integrate.quad(func, a, b)
print('<p2,p2> = ', res[0])
prod = polymul(p2, p3)
func = lambda x: Polynomial(prod)(x)
res = integrate.quad(func, a, b)
#res = scipy.integrate.quad(func, a, b)
print('<p2,p3> = ', res[0])





plt.plot(np.linspace(-1,1,100), f(np.linspace(-1,1,100)), color ="k")
for i in range(2,11,2):
    c = np.zeros(i+1)
    for j in range(i):
        r = np.zeros(j+1)
        r[-1] = 1
        p = np.polynomial.chebyshev.cheb2poly(r)
        func = lambda x: (1/(np.sqrt(1-x**2)))*(1/(1+25*(x**2)))* Polynomial(p)(x)
        integral = integrate.quad(func, a, b)[0]
        prod= polymul(p,p) 
        func = lambda x: (1/(np.sqrt(1-x**2)))*Polynomial(prod)(x)
        norma = integrate.quad(func,-1,1)[0]
        c[j] = integral/norma
    p = np.polynomial.chebyshev.cheb2poly(c)
    poly = lambda x: Polynomial(p)(x)
    xx = np.linspace(-1,1,100)
    yy = poly(xx)
    plt.plot(xx,yy)
    plt.title("Chev")
    plt.legend()
    print("Legendre meu",c, "\n")

p1 = np.polynomial.chebyshev.cheb2poly([0,1])
p4 = np.polynomial.chebyshev.cheb2poly([0,0,0,1])
print('Coef. del polinomi de Chebyshev de grau 1: ',p1)
print('Coef. del polinomi de Chebyshev de grau 4: ',p4)
prod = polymul(p1, p1)
# # En aquest cas multipliquem el producte de polinomis pel pes (1 / sqrt(1+x^2))
# # per poder definir correctament el producte escalar
func = lambda x: Polynomial(prod)(x) * (1/np.sqrt((1 - x**2)))
res = integrate.quad(func, a, b)
print('<p1,p1> = ', res[0])
prod = polymul(p1, p4)
func = lambda x: Polynomial(prod)(x) * (1/np.sqrt((1 - x**2)))
res = integrate.quad(func, a, b)
print('<p1,p4> = ', res[0])
