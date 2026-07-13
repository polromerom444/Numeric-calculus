import numpy as np
import scipy
import matplotlib.pyplot as plt

def f(x): 
    return np.sin(np.exp(2*x))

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
    for i in range(1,m+1): 
        suma += f(x[2*i-2])+4*f(x[2*i-1]) +f(x[2*i])   
    
    return (h/3)*(suma)

########################### QUESTIÓ 1 ##########################
print('------- QUESTIÓ 1 -----------')

m = np.array([4,8,16,32])

a = 0
b = 2

I = scipy.integrate.quad(f, a, b)[0]
eT = np.zeros(4)
eS = np.zeros(4)

for i in range(4):     
    xt = trapeziCompost(f, a, b, m[i])
    xs = SimpsonCompost(f, a, b,m[i])


    print(f"L'aproximació de trapezi compost amb {m[i]} subintervals és: {xt}")
    print(f"L'aproximació de simpson compost amb {m[i]} subintervals és: {xs}")

    #print(iex)
    #print(np.abs(iex-iaprox))
    
    eT[i] = np.abs(I-xt)/(np.abs(I))
    eS[i] = np.abs(I-xs)/(np.abs(I))

plt.loglog(range(1, len(eT)+1), eT, marker='o', label = 'trapezi')
plt.loglog(range(1, len(eS)+1), eS, marker='o', label = 'simpson')
plt.title("Evolució de l'error")
plt.xlabel("log(nombre de punts)")
plt.ylabel("log(Error)")
plt.legend()
plt.grid(True)
plt.show()

########################### QUESTIÓ 2 ##########################
print()
print('------- QUESTIÓ 2 -----------')
m = 512
n = 512
xt = trapeziCompost(f, a, b, m)
xs = SimpsonCompost(f, a, b, n)
kt = (np.abs(I - xt)/np.abs(I))*m**2
ks = (np.abs(I - xs)/np.abs(I))*n**4
e = (1/2)*1e-6
m_esp = np.sqrt(kt/e)
n_esp = (ks/e)**(1/4)
print(f"subintervals per trapezi: {m_esp}")
print(f"subintervals per simpson: {n_esp}")

m = int(m_esp)+ 1
n = int(n_esp)+ 1
xt2 = trapeziCompost(f, a, b, m)
xs2 = SimpsonCompost(f, a, b, n)
print(f"L'aproximació de scipy és: {I}")
print(f"L'aproximació de trapezi compost amb {m} subintervals és: {xt2}")
print(f"L'aproximació de simpson compost amb {n} subintervals és: {xs2}")
print(f"L'error obtingut amb trapezi compost amb {m} subintervals és: {np.abs(xt2 - I)/np.abs(I)}")
print(f"L'error obtingut amb simpson compost amb {n} subintervals és: {np.abs(xs2 - I)/np.abs(I)}")
########################## QUESTIÓ 4 + 5 ##############################
print()
print('------- QUESTIÓ 4 + 5 -----------')
print('MÈTODE SIMPSON ADAPTATIU')

###SIMPSON ADAPADPTATIVA###### 

###### CAS 1: ERROR ABSOLUT MENOR QUE 1e-3 
def SimpsonAdaptativa(f, a, b, tol): 
    #afegim els punts que ens defineixen subintervals a la llista si encara no hi són
    if a not in punts: 
        punts.append(a)
    if b not in punts: 
        punts.append(b)
    act = SimpsonCompost(f, a, b, 1)
    esq = SimpsonCompost(f, a, (a+b)/2, 1)
    dre = SimpsonCompost(f, (a+b)/2, b, 1)
    error = np.abs(act - (esq + dre))
    if(error < tol*(b-a)): 
        return act
    return SimpsonAdaptativa(f, a, (a+b)/2, tol) + SimpsonAdaptativa(f, (a+b)/2, b, tol)

tol = (1/2)*(1e-3)

punts = []

xadapt = SimpsonAdaptativa(f, a, b, tol)
error = np.abs(xadapt - I)

print(f"L'aproximació de Simpson Adaptativa amb un error absolut menor que 1e-3 és: {xadapt}")
print(f"I, l'error és: {error}")
punts.sort()
n_intervals = len(punts)-1
print(f"El nombre de subintervals per aconseguir un error menor que 1e-3 amb simpson adaptatiu és: {n_intervals}")

z = np.zeros(len(punts))
plt.scatter(punts, z, label="Punts")

xx = np.linspace(0,2,2000)
yy = f(xx)
plt.plot(xx,yy)
plt.grid(True)
plt.legend()
plt.title('Gràfica error menor que 1e-3')
plt.show()


###### CAS 2: ERROR ABSOLUT MENOR QUE 1e-6
def SimpsonAdaptativa(f, a, b, tol): 
    #afegim els punts que ens defineixen subintervals a la llista si encara no hi són
    if a not in punts: 
        punts.append(a)
    if b not in punts: 
        punts.append(b)
    act = SimpsonCompost(f, a, b, 1)
    esq = SimpsonCompost(f, a, (a+b)/2, 1)
    dre = SimpsonCompost(f, (a+b)/2, b, 1)
    error = np.abs(act - (esq + dre))
    if(error < tol*(b-a)): 
        return act
    return SimpsonAdaptativa(f, a, (a+b)/2, tol) + SimpsonAdaptativa(f, (a+b)/2, b, tol)

tol = (1/2)*(1e-6)

punts = []

xadapt = SimpsonAdaptativa(f, a, b, tol)
error = np.abs(xadapt - I)
error_rel = error/np.abs(I)
print(f"L'aproximació de Simpson Adaptativa amb un error absolut menor que 1e-6 és: {xadapt}")
print(f"I, l'error absolut és: {error} i el relatiu que usarem després: {error_rel}")
punts.sort()

z = np.zeros(len(punts))

plt.scatter(punts, z, label="Punts")

xx = np.linspace(0,2,2000)
yy = f(xx)
plt.plot(xx,yy)
plt.grid(True)
plt.title('Gràfica error menor que 1e-6')
plt.legend()
plt.show()
n_intervals = len(punts)-1
print(f"El nombre de subintervals per aconseguir un error menor que 1e-6 amb simpson adaptatiu és: {n_intervals}")

########################## QUESTIÓ 6 ##############################
print()
print('------- QUESTIÓ 6 -----------')
#RESPONEM A LES DOS PREGUNTES SEGÜENTS: 
#(1)Quants subintervals necessitariem amb simpson compost per obtindre la tolerancia assolida per l'adaptatiu?
e = error_rel
n_esp = (ks/e)**(1/4)
print(f"Si volem amb simpson compost un error de {e} necessitarem {n_esp} subintervals")

#(2)Quin error assoleix el simpson compost si fem el mateix nombre de subintervals que necessita l'adaptatiu?
xs = SimpsonCompost(f, a, b, 333)
errorf = np.abs(xs - I)
print(f"Si calculem l'aproximació amb simposon compost i 333 intervals llavors obtenim un error absolut de {errorf} ")