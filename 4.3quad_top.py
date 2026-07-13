
import numpy as np
import math
import matplotlib.pyplot as plt
from scipy import special, integrate
from quadraturaGauss import quadraturaGauss

#------------------------------------------------------------------------------
# EXERCICI 1
# definir la funció que calculi els pesos de la quadratura
#------------------------------------------------------------------------------

def calcul_pesos(a, b, x):
    n = len(x) - 1  
    dreta = np.array([(b**(k+1) - a**(k+1))/(k+1) for k in range (n + 1)])
    V = np.vander(x, N=n+1, increasing=True) #matriu de Vandermonde
    M = V.T
    pesos = np.linalg.solve(M, dreta)
    return pesos

#------------------------------------------------------------------------------
# EXERCICI 2
# a) aproximar I (integral) mitjançant la quadratura de Newton-Cotes
#    tancada amb 5 punts i avaluar l'error d'aproximació
# b) dibuixar gràfica de convergència del log de l'error en funció del
#    log del número de punts, per n = 1, 2, ..., 14. S'observa el 
#    comportament esperat?
#------------------------------------------------------------------------------

#definicio de la funcio a integrar
def f(x):
    return(np.exp(-x**2))

#limits d'integracio
a = -1
b = 1

# ===============================================
# --- Apartat 2.a) ---
# ===============================================
print("--- Apartat 2.a) ---")

# 1. Calcular el valor "exacte" de referència
# L'enunciat suggereix dues maneres:
valor_exacte_erf = np.sqrt(np.pi) * special.erf(1)
valor_exacte_quad, err_quad = integrate.quad(f, a, b)

# Farem servir el de 'quad' que és un mètode numèric d'alta precisió
valor_referencia = valor_exacte_quad

print(f"Valor exacte (amb scipy.special.erf): {valor_exacte_erf}")
print(f"Valor exacte (amb scipy.integrate.quad): {valor_referencia}")

# 2. Aproximació amb Newton-Cotes tancada de 5 punts
# 5 punts vol dir que n = 4 (grau del polinomi)
num_punts_a = 5

# Generem els 5 nodes equiespaiats (incloent extrems 'a' i 'b')
x_nodes_a = np.linspace(a, b, num_punts_a)

# Calculem els pesos corresponents a aquests nodes
pesos_a = calcul_pesos(a, b, x_nodes_a)

# 3. Calculem la integral aproximada: Suma(w_i * f(x_i))
# Avaluem la funció 'f' en els nodes
f_nodes_a = f(x_nodes_a)
# Calculem el producte escalar (dot product) dels pesos pels valors de f
integral_aprox_a = np.dot(pesos_a, f_nodes_a)

# 4. Avaluem l'error de l'aproximació
error_a = np.abs(integral_aprox_a - valor_referencia)

print(f"\nNodes (n=4): {x_nodes_a}")
# print(f"Pesos (n=4): {pesos_a}") # Descomenta si vols veure els pesos
print(f"Valor aproximat de la integral (n=4): {integral_aprox_a}")
print(f"Error absolut (n=4):   {error_a:.2e}") 
# .2e formata en notació científica

# ===============================================
# --- Apartat 2.b) ---
# ===============================================

# Rang de 'n' (grau del polinomi)
n_min = 1
n_max = 14
llista_n = list(range(n_min, n_max + 1))

# El nombre de punts és N = n + 1
llista_num_punts = [n + 1 for n in llista_n]
llista_errors = []

for n in llista_n:
    num_punts = n + 1
    
    # 1. Generar nodes
    x_nodes = np.linspace(a, b, num_punts)
    
    # 2. Calcular pesos
    pesos = calcul_pesos(a, b, x_nodes)
    
    # 3. Calcular aproximació
    f_nodes = f(x_nodes)
    integral_aprox = np.dot(pesos, f_nodes)
    
    # 4. Calcular i desar l'error
    error = np.abs(integral_aprox - valor_referencia)
    llista_errors.append(error)

# 5. Dibuixar la gràfica amb escales logarítmiques
log_num_punts = np.log(llista_num_punts)
log_errors = np.log(llista_errors)

plt.figure(figsize=(10, 6))
# Marquem els punts amb 'o' i els unim amb línies '-'
plt.plot(log_num_punts, log_errors, 'o-', label='Error Newton-Cotes')
plt.xlabel("log(Nombre de punts, $N=n+1$)")
plt.ylabel("log(Error absolut)")
plt.title("Convergència de Newton-Cotes per $f(x) = e^{-x^2}$")
# Afegim etiquetes a l'eix X per veure el nombre de punts
plt.xticks(log_num_punts, labels=[f"N={N}" for N in llista_num_punts], rotation=45, ha='right')
plt.grid(True, which="both", ls="--") # reixeta major i menor
plt.legend()
plt.tight_layout() 
# Ajusta la gràfica a la finestra
plt.show()

'''
S'observa el comportament esperat?

NO.

En general amb el mètode de Newton-Cotes té una convergència inicial per a valors
baixos de n (de n = 1 fins a n = 7 o 8 aprox.) l'error disminueix ràpidament
que és el que intuïtivament un s'espera. Però per a valors alts de n 
(generalment a partir de n = 8 o n = 9) l'error comença a créixer dràsticament
i el logaritme de l'error puja ràpidament.

Per què passa això? (El comportament "esperat" en anàlisi numèrica):
Això és un exemple clàssic del Fenomen de Runge. 
Encara que la quadratura de Newton-Cotes es basa a integrar exactament 
un polinomi de grau  que passa pels punts, té dos problemes:
• Nodes equiespaiats: Forçar un polinomi de grau alt a passar per 
  punts equiespaiats provoca grans oscil·lacions prop dels extrems 
  de l'interval (fenomen de Runge).
• Pesos negatius: Per a , alguns dels pesos  que calcula la funció calcul_pesos 
  es tornen negatius i molt grans en valor absolut.
  
En el nostre cas, la gràfica NO divergeix.
El fenòmen de Runge és selectiu, la nostra funció (la campana de Gauss) 
és excepcionalmet bona, és analítica a tot el pla complex (és una funció "entera"). 
Les seves derivades de qualsevol ordre estan perfectament controlades 
i tendeixen a zero als extrems.

La nostra gràfica ens demostra que per a funcions analítiques prou bones
com e^{-x^2}, la interpolació polinòmica amb nodes equiespaiats sí que
convergeix, i ho fa molt ràpidament.
'''

#------------------------------------------------------------------------------
# EXERCICI 3
# repetir l'apartat anterior considerant I2.
# s'observa el mateix comportament? té sentit augmentar el num de pts per
# reduir l'error?
#------------------------------------------------------------------------------

def f(x):
    return(1 / (1 + 16*(x**2)))

# Límits d'integració (són els mateixos)
a = -1
b = 1

# 1. Calcular el valor "exacte" de referència
# L'enunciat ens diu que és (1/2) * atan(4)
valor_referencia = 0.5 * math.atan(4)

# Comprovació (opcional) amb scipy.integrate.quad
valor_quad, err_quad = integrate.quad(f, a, b)

print("--- Apartat 3 ---")
print(f"Valor exacte (amb math.atan): {valor_referencia}")
print(f"Valor exacte (amb scipy.quad): {valor_quad}")

# 2. Generar la gràfica de convergència (n=1 a 14)

# Rang de 'n' (grau del polinomi)
n_min = 1
n_max = 14
llista_n = list(range(n_min, n_max + 1))

# El nombre de punts és N = n + 1
llista_num_punts = [n + 1 for n in llista_n]
llista_errors = []

for n in llista_n:
    num_punts = n + 1
    
    # 1. Generar nodes
    x_nodes = np.linspace(a, b, num_punts)
    
    # 2. Calcular pesos
    pesos = calcul_pesos(a, b, x_nodes)
    
    # 3. Calcular aproximació
    f_nodes = f(x_nodes)
    integral_aprox = np.dot(pesos, f_nodes)
    
    # 4. Calcular i desar l'error
    error = np.abs(integral_aprox - valor_referencia)
    llista_errors.append(error)

# 5. Dibuixar la gràfica amb escales logarítmiques
log_num_punts = np.log(llista_num_punts)
log_errors = np.log(llista_errors)

plt.figure(figsize=(10, 6))
# Marquem els punts amb 'o' i els unim amb línies '-'
plt.plot(log_num_punts, log_errors, 'o-', label='Error Newton-Cotes')
plt.xlabel("log(Nombre de punts, $N=n+1$)")
plt.ylabel("log(Error absolut)")
# Canviem el títol per a la nova funció
plt.title("Convergència de Newton-Cotes per $f(x) = 1/(1+16x^2)$")
plt.xticks(log_num_punts, labels=[f"N={N}" for N in llista_num_punts], rotation=45, ha='right')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()
plt.show()

'''
1. S'observa el mateix comportament?
No, en absolut. És el comportament radicalment oposat.
En la gràfica anterior l'error sempre disminuïa. 
La línia (en escala logarítmica) tenia una tendència clara cap avall, 
de forma suau i predictible. Més punts sempre significava un resultat millor.
• En aquesta gràfica el comportament és erràtic, inestable i divergent. 
L'error puja i baixa de forma salvatge.


Té sentit augmentar el nombre de punts per reduir l'error?
No, no sempre. Per a aquesta funció, és contraproduent.
• Té sentit si passem de 2 a 8 punts, ja que l'error disminueix.
• No té sentit si passem de 10 a 14 punts. Com mostra la gràfica, 
afegir més punts a partir de cert llindar fa que l'error augmenti (i molt!). 
L'aproximació és cada cop pitjor.

Per a aquesta funció, el mètode de Newton-Cotes tancat amb punts equiespaiats 
és inestable i divergeix per a un nombre alt de punts.
'''
# Per intentar millorar l’aproximació, calcularem les integrals fent servir quadratures de Gauss.

#------------------------------------------------------------------------------
# EXERCICI 4
# Calcula les integrals I1 i I2 fent servir 5 punts d'integració.
# S'obté un error més petit? Podem assegurar que sempre és així?
#------------------------------------------------------------------------------

# Funció I_1 (Gaussiana)
def f1(x):
    return np.exp(-x**2)

# Funció I_2 (Runge)
def f2(x):
    return 1.0 / (1.0 + 16.0 * x**2)

# Valors exactes de referència
valor_I1_exacte = np.sqrt(np.pi) * special.erf(1)
valor_I2_exacte = 0.5 * math.atan(4)

# Límits d'integració
a = -1
b = 1
num_punts = 5

z, w = quadraturaGauss(num_punts)

# --- Càlcul per a I_1 (Gaussiana) ---
# 1. Avalua la funció f1 en els nodes de Gauss 'z'
f1_nodes_gauss = f1(z)
# 2. Calcula la suma ponderada (producte escalar)
aprox_I1_gauss = np.dot(w, f1_nodes_gauss)
error_I1_gauss = np.abs(aprox_I1_gauss - valor_I1_exacte)

# --- Càlcul per a I_2 (Runge) ---
# 1. Avalua la funció f2 en els nodes de Gauss 'z'
f2_nodes_gauss = f2(z)
# 2. Calcula la suma ponderada
aprox_I2_gauss = np.dot(w, f2_nodes_gauss)
error_I2_gauss = np.abs(aprox_I2_gauss - valor_I2_exacte)

print("--- Resultats Quadratura de Gauss (5 punts) ---")
print(f"Integral I_1 (Gauss): {aprox_I1_gauss:.12f} | Error: {error_I1_gauss:.2e}")
print(f"Integral I_2 (Gauss): {aprox_I2_gauss:.12f} | Error: {error_I2_gauss:.2e}")

# ==========================================================
# --- Comparació amb Newton-Cotes (de l'Exercici 2a) ---
# ==========================================================

# Càlcul de l'error de NC amb 5 punts (n=4) per a les dues funcions
x_nc = np.linspace(a, b, num_punts)
w_nc = calcul_pesos(a, b, x_nc)

# Error per I_1
aprox_I1_nc = np.dot(w_nc, f1(x_nc))
error_I1_nc = np.abs(aprox_I1_nc - valor_I1_exacte)

# Error per I_2
aprox_I2_nc = np.dot(w_nc, f2(x_nc))
error_I2_nc = np.abs(aprox_I2_nc - valor_I2_exacte)

print("\n--- Comparació d'errors (Gauss vs. Newton-Cotes) ---")
print(f"Error I_1 (Gaussiana): \t {error_I1_gauss:.2e} (Gauss) \t vs \t {error_I1_nc:.2e} (Newton-Cotes)")
print(f"Error I_2 (Runge): \t {error_I2_gauss:.2e} (Gauss) \t vs \t {error_I2_nc:.2e} (Newton-Cotes)")

'''
S'obté un error més petit?
• Per a I1 (Gaussiana): SÍ. I de manera espectacular.
L'error de Gauss és unes 300 vegades més petit que el de Newton-Cotes. 
Això és el que s'espera per a una funció "bona" i suau.
• Per a I2 (Runge): NO! l'error de Gauss és lleugerament més gran que el de Newton-Cotes.

Encara que la teoria diu que la quadratura de Gauss-Legendre és "superior", 
això no vol dir que per a qualsevol funció i qualsevol nombre de punts n 
l'error sigui sempre més petit.

Perquè ha passat això?
Això és una CASUALITAT (un fluke) per a n = 5
I2 és difícil d'integrar i la subestimació de Newton-Cotes
està una mica més a prop del valor real que la sobreestimació de Gauss.

No podem assegurar que Gauss sigui millor per a cada específic, 
però sí podem assegurar que és un mètode estable i convergent, 
mentre que Newton-Cotes amb punts equiespaiats no ho és. 
El nostre segon resultat és una excepció fantàstica que demostra aquest matís.
'''

#------------------------------------------------------------------------------
# EXERCICI 5
# Considera la integral I1 i dibuixa la gràfica de convergència per les
# quadratures de Gauss junt amb la que ja tenies de Newton-Cotes.
# S'observa el comportament esperat?
#------------------------------------------------------------------------------

# --- Definició de la funció I_1 ---
def f1(x):
    return np.exp(-x**2)

# Límits d'integració
a = -1
b = 1

# Valor exacte de referència
valor_referencia = np.sqrt(np.pi) * special.erf(1)

print("--- Apartat 5 ---")
print(f"Valor exacte (referència) I_1: {valor_referencia}")

# Rang de 'n' (grau del polinomi)
n_min = 1
n_max = 14
llista_n = list(range(n_min, n_max + 1))

# El nombre de punts és N = n + 1
llista_num_punts = [n + 1 for n in llista_n]

llista_errors_nc = []
llista_errors_gauss = []

# Èpsilon de màquina per evitar log(0)
machine_epsilon = np.finfo(float).eps

for n in llista_n:
    num_punts = n + 1
    
    # --- 1. Càlcul amb Newton-Cotes (NC) ---
    x_nodes_nc = np.linspace(a, b, num_punts)
    w_nc = calcul_pesos(a, b, x_nodes_nc)
    aprox_nc = np.dot(w_nc, f1(x_nodes_nc))
    error_nc = np.abs(aprox_nc - valor_referencia)
    # Afegim l'error (assegurant que no sigui 0 absolut)
    llista_errors_nc.append(max(error_nc, machine_epsilon))
    
    # --- 2. Càlcul amb Gauss-Legendre (Gauss) ---
    # La teva funció ja rep el nombre de punts (num_punts = nIP)
    z_gauss, w_gauss = quadraturaGauss(num_punts) 
    aprox_gauss = np.dot(w_gauss, f1(z_gauss))
    error_gauss = np.abs(aprox_gauss - valor_referencia)
    # Afegim l'error (assegurant que no sigui 0 absolut)
    llista_errors_gauss.append(max(error_gauss, machine_epsilon))

# --- 3. Dibuixar la gràfica ---
log_num_punts = np.log(llista_num_punts)
log_errors_nc = np.log(llista_errors_nc)
log_errors_gauss = np.log(llista_errors_gauss)

plt.figure(figsize=(12, 7))
# Gràfica de Newton-Cotes (la que ja tenies)
plt.plot(log_num_punts, log_errors_nc, 'o-', label='Error Newton-Cotes (Equiespaiats)')
# Gràfica de Gauss-Legendre (la nova)
plt.plot(log_num_punts, log_errors_gauss, 's-', label='Error Gauss-Legendre (Òptims)')

plt.xlabel("log(Nombre de punts, $N=n+1$)")
plt.ylabel("log(Error absolut)")
plt.title("Comparativa de Convergència per $I_1 = e^{-x^2}$")
plt.xticks(log_num_punts, labels=[f"N={N}" for N in llista_num_punts], rotation=45, ha='right')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()
plt.show()

'''
S'observa el comportament esperat?
Sí
'''

#------------------------------------------------------------------------------
# EXERCICI 6
# Repeteix l'apartat anterior amb I2
#------------------------------------------------------------------------------

# --- Definició de la funció I_2 (Runge) ---
def f2(x):
    return 1.0 / (1.0 + 16.0 * x**2)

# Límits d'integració
a = -1
b = 1

# Valor exacte de referència
valor_referencia = 0.5 * math.atan(4)

print("--- Apartat 6 ---")
print(f"Valor exacte (referència) I_2: {valor_referencia}")

# Rang de 'n' (grau del polinomi)
n_min = 1
n_max = 14
llista_n = list(range(n_min, n_max + 1))

# El nombre de punts és N = n + 1
llista_num_punts = [n + 1 for n in llista_n]

llista_errors_nc = []
llista_errors_gauss = []

# Èpsilon de màquina per evitar log(0)
machine_epsilon = np.finfo(float).eps

for n in llista_n:
    num_punts = n + 1
    
    # --- 1. Càlcul amb Newton-Cotes (NC) ---
    x_nodes_nc = np.linspace(a, b, num_punts)
    w_nc = calcul_pesos(a, b, x_nodes_nc)
    aprox_nc = np.dot(w_nc, f2(x_nodes_nc)) # <-- Canvi a f2
    error_nc = np.abs(aprox_nc - valor_referencia)
    llista_errors_nc.append(max(error_nc, machine_epsilon))
    
    # --- 2. Càlcul amb Gauss-Legendre (Gauss) ---
    z_gauss, w_gauss = quadraturaGauss(num_punts) 
    aprox_gauss = np.dot(w_gauss, f2(z_gauss)) # <-- Canvi a f2
    error_gauss = np.abs(aprox_gauss - valor_referencia)
    llista_errors_gauss.append(max(error_gauss, machine_epsilon))


# --- 3. Dibuixar la gràfica ---
log_num_punts = np.log(llista_num_punts)
log_errors_nc = np.log(llista_errors_nc)
log_errors_gauss = np.log(llista_errors_gauss)

plt.figure(figsize=(12, 7))
# Gràfica de Newton-Cotes (la que ja tenies)
plt.plot(log_num_punts, log_errors_nc, 'o-', label='Error Newton-Cotes (Equiespaiats)')
# Gràfica de Gauss-Legendre (la nova)
plt.plot(log_num_punts, log_errors_gauss, 's-', label='Error Gauss-Legendre (Òptims)')

plt.xlabel("log(Nombre de punts, $N=n+1$)")
plt.ylabel("log(Error absolut)")
plt.title("Comparativa de Convergència per $I_2 = 1/(1+16x^2)$") # <-- Canvi de títol
plt.xticks(log_num_punts, labels=[f"N={N}" for N in llista_num_punts], rotation=45, ha='right')
plt.grid(True, which="both", ls="--")
plt.legend()
plt.tight_layout()
plt.show()

'''
S'observa el comportament esperat?

Sí, de fet és una demostració gràfica de perquè la quadratura de Gauss
és superior.
'''