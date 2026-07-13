import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

A = np.array([[-1., 1.], [-1., -4.]])
def odef(t,y):
    return A@y + np.array([t+1, t+10])

A = np.array([[-1., 1.], [-10., -40.]])
def odef2(t,y):
    return A@y + np.array([t+1, t+10])

def Euler(f, initialTime, finalTime, alpha, nOfSteps): 
    h = (finalTime-initialTime)/nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps+1)  # FIX
    y = np.zeros((nOfSteps+1,len(alpha)))
    y[0,:] = alpha
    for i in range(nOfSteps):
        y[i+1,:] = y[i,:] + h*f(t[i], y[i,:])    
    return t, y


def EulerEnrere2(f, initialTime, finalTime, alpha, nOfSteps): 
    h = (finalTime-initialTime)/nOfSteps
    t = np.linspace(initialTime, finalTime, nOfSteps+1)  # FIX
    y = np.zeros((nOfSteps+1,len(alpha)))
    y[0,:] = alpha
    for i in range(nOfSteps):
        def g(y_next): 
            return y[i,:] + h*f(t[i+1], y_next) - y_next
        yaprox = y[i,:] + h*f(t[i], y[i,:])
        y[i+1,:] = fsolve(g, yaprox)
    return t, y

y0 = np.array([1.,1.])#initial condition y(0)
a = 0.
b = 10.

###bee
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve

# --- DEFINICIÓ DE LES FUNCIONS ---

def Euler(f, t_span, y0, n_steps):
    t0, tf = t_span
    h = (tf - t0) / n_steps
    t = np.linspace(t0, tf, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0, :] = y0
    
    for i in range(n_steps):
        y[i+1, :] = y[i, :] + h * f(t[i], y[i, :])
    return t, y

def EulerEnrere(f, t_span, y0, n_steps):
    t0, tf = t_span
    h = (tf - t0) / n_steps
    t = np.linspace(t0, tf, n_steps + 1)
    y = np.zeros((n_steps + 1, len(y0)))
    y[0, :] = y0
    
    for i in range(n_steps):
        # Definim l'equació g(y_next) = 0 que volem resoldre
        # y_{n+1} - y_n - h * f(t_{n+1}, y_{n+1}) = 0
        def g(y_next):
            return y_next - y[i, :] - h * f(t[i+1], y_next)
        
        # Fem servir Euler endavant com a "guess" inicial per ajudar fsolve
        guess = y[i, :] + h * f(t[i], y[i, :])
        y[i+1, :] = fsolve(g, guess)
    return t, y

# --- DEFINICIÓ DELS PROBLEMES ---

# Problema 1 i 2: Lineals
def linear_ode(t, y, M):
    # Vector font: [x + 1, x + 10]
    source = np.array([t + 1, t + 10])
    return M @ y + source

# Problema 4: No Lineal
def nonlinear_ode(t, y):
    y1, y2 = y
    # La matriu donada a l'enunciat multiplicada pel vector [y1, y2]
    # Resultat: [y2^2 - y1^2, y1^2 - 4y2^2]
    dy1 = y2**2 - y1**2
    dy2 = y1**2 - 4 * y2**2
    return np.array([dy1, dy2])

# --- EXECUCIÓ ---

# Paràmetres comuns
y0 = np.array([1., 1.])
steps_list = [5, 10, 20, 40]

# ==========================================
# EXERCICI 1: Matriu M1 (Euler Endavant)
# ==========================================
print("--- EXERCICI 1: Matriu M1 ---")
M1 = np.array([[-1., 1.], [-1., -4.]])
t_span_1 = (0, 10)

plt.figure(figsize=(10, 5))
for n in steps_list:
    # Utilitzem lambda per passar M1 a la funció genèrica
    f_m1 = lambda t, y: linear_ode(t, y, M1)
    t, y = Euler(f_m1, t_span_1, y0, n)
    plt.plot(t, y[:, 0], '.-', label=f'y1 (n={n})')
    # Opcional: plot y2 si vols, però pot quedar molt ple
    
plt.title("Ex 1: Euler Endavant - Matriu M1")
plt.xlabel("Temps")
plt.ylabel("Solució")
plt.legend()
plt.grid()
plt.show()

# ==========================================
# EXERCICI 2: Matriu M2 (Euler Endavant - Inestable)
# ==========================================
print("--- EXERCICI 2: Matriu M2 ---")
M2 = np.array([[-1., 1.], [-10., -40.]])

plt.figure(figsize=(10, 5))
for n in steps_list:
    f_m2 = lambda t, y: linear_ode(t, y, M2)
    t, y = Euler(f_m2, t_span_1, y0, n)
    plt.plot(t, y[:, 0], '.-', label=f'y1 (n={n})')

plt.title("Ex 2: Euler Endavant - Matriu M2 (Stiff)")
plt.ylim(-20, 20) # Limitem eixos perquè explotarà
plt.legend()
plt.grid()
plt.show()

# Càlcul de passos necessaris per Ex 2:
vals_propis = np.linalg.eigvals(M2)
lambda_min = np.min(vals_propis) # El més negatiu
h_max = -2.0 / lambda_min
n_min_steps = (10 - 0) / h_max
print(f"Valor propi més negatiu (M2): {lambda_min:.2f}")
print(f"Pas de temps màxim (h) per estabilitat: {h_max:.4f}")
print(f"Nombre mínim de passos necessaris: {np.ceil(n_min_steps)}")

# ==========================================
# EXERCICI 3: Matriu M2 (Euler Enrere - Estable)
# ==========================================
print("--- EXERCICI 3: Euler Enrere ---")

plt.figure(figsize=(10, 5))
for n in steps_list:
    f_m2 = lambda t, y: linear_ode(t, y, M2)
    t, y = EulerEnrere(f_m2, t_span_1, y0, n)
    plt.plot(t, y[:, 0], '.-', label=f'y1 (n={n})')

plt.title("Ex 3: Euler Enrere - Matriu M2")
plt.legend()
plt.grid()
plt.show()

# ==========================================
# EXERCICI 4: No lineal
# ==========================================
print("--- EXERCICI 4: Problema No Lineal ---")
t_span_nl = (0, 5)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Euler Endavant
for n in steps_list:
    t, y = Euler(nonlinear_ode, t_span_nl, y0, n)
    ax1.plot(t, y[:, 0], '.-', label=f'n={n}')
ax1.set_title("Ex 4: No Lineal (Euler Endavant)")
ax1.set_ylim(-2, 2) # Per veure si explota
ax1.grid()
ax1.legend()

# Euler Enrere
for n in steps_list:
    t, y = EulerEnrere(nonlinear_ode, t_span_nl, y0, n)
    ax2.plot(t, y[:, 0], '.-', label=f'n={n}')
ax2.set_title("Ex 4: No Lineal (Euler Enrere)")
ax2.grid()
ax2.legend()

plt.show()

