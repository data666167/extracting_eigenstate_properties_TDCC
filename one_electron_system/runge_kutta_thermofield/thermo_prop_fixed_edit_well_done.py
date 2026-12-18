import numpy as np
import thermofield_utils_prop as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap
# evil shit



def euler_solver(T_initial,T_final,number_of_steps,H,N,reference_partial_occ,n_el):
    kb = 1
    sin_theta = np.sqrt(reference_partial_occ)
    cos_theta = np.sqrt(1-reference_partial_occ)
    n_orbs = len(reference_partial_occ)
 
    # initialize the temperature values for graphing
    beta_final = 1/(kb*T_final)
    dtau = beta_final/number_of_steps 
    beta_values = np.linspace(dtau, beta_final, number_of_steps) 

    # initial partition func 
    t_0 = n_orbs*np.log(1+((n_el/n_orbs)/(1-(n_el/n_orbs))))
    T_ai = T_initial
    real_temp_values = 1. / (kb * beta_values)
    
    U = np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai)
    internal_energy_results = []
    occupation_results = []
    partial_occ_results = []
    partition_results = []
    chemical_pot = []
 
    for i in range(number_of_steps):
        # integration kernel
        dT_ai,mu = th.fermi_thermofield_prop(T_ai,H,N,reference_partial_occ)
        t_0 -= dtau*((np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai))-(mu * n_el)) # trace condition N_tilde[ij]
        T_ai -= dtau*dT_ai 
         
        # properties 
        U_t = (np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai))
        RDM_t = (np.einsum('p,q,pq->pq', sin_theta, sin_theta, np.eye(n_orbs)) +
                  np.einsum('p,q,pq->pq', cos_theta, sin_theta, T_ai))
        assert np.isclose(RDM_t.T,RDM_t).all()        
 
        partial_occupations_t = np.flip(np.linalg.eigvalsh(RDM_t))
        total_occupation_t = np.trace(RDM_t)
        
        # Append results
        partition_results.append(np.exp(t_0))
        internal_energy_results.append(U_t)
        occupation_results.append(total_occupation_t)
        partial_occ_results.append(partial_occupations_t)
        chemical_pot.append(mu)
        print(i)
    return(real_temp_values,internal_energy_results,occupation_results,partial_occ_results,partition_results,chemical_pot)


def fermi_thermofield_prop(t,y,H,N,partial_occupation):
    """ The derivative of the T_1 amplitudes  

    Parameters
    ----------
    dT_ai : np.array
        Some value of time   
    H : np.array
        1 electron hamiltonian 
    reference_state : int
        Number of electron to create the reference configuration used to the initial value problem of the coupled TDCC odes
        ex. reference_state = 2, has corresponding occupation number vector (1,1,0,0)
    thermofield : bool, optional
        Parameter for whether the hamiltonian used is the thermofield hamiltonian such that the correct partition of the hamiltonian 
        is used, by default False

    Returns
    -------
    np.array
        the flattened array containing the derivative of the T_ai and T_0 for a given time step, the 2 derivatives are concatenated 
        to make a 1d array  
    """  
    t_0 = y[0] 
    T_ai = y[1:].reshape((H['h_ai'].shape))
    
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)
    
    dT_N = np.zeros(np.shape(T_ai))    
    dT_N += N['n_ai']
    dT_N += np.einsum('ac,ci->ai', N['n_ab'], T_ai)
    dT_N -= np.einsum('ki,ak->ai', N['n_ij'], T_ai)
    dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], T_ai, T_ai)            
    
    dT_H = np.zeros(np.shape(T_ai))
    dT_H += H['h_ai']
    dT_H += np.einsum('ac,ci->ai', H['h_ab'], T_ai)
    dT_H -= np.einsum('ki,ak->ai', H['h_ij'], T_ai)
    dT_H -= np.einsum('kc,ak,ci->ai', H['h_ia'], T_ai,T_ai)
      
    mu = np.einsum('p,p,pp->', cos, sin, dT_H)
    mu /=np.einsum('p,p,pp->', cos, sin, dT_N)

    n_el = np.sum(partial_occupation)

    dT_ai = -(dT_H - mu*dT_N) 
    dt_0 = -((np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai))-(mu * n_el))

    y_dt = np.concatenate((np.array([dt_0]),dT_ai.flatten())) 
    
    return (y_dt)


hamiltonian = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

# initialization  
n_el = 3
n_orbs = np.shape(hamiltonian)[0]
mu,n_p = th.fermi_dirac_mu(hamiltonian,reference_temp=10,number_electrons=n_el)

H_tilde_dict = th.h_tilde(hamiltonian,n_p)
N_tilde_dict = th.n_tilde(n_p)
 
init_density = (n_el/len(n_p))*np.eye(len(n_p))
T_1_init = th.initialize_tamplitude(init_density,n_p)
t_0_init = n_orbs*np.log(1+((n_el/n_orbs)/(1-(n_el/n_orbs))))
y_init = np.concatenate((np.array([t_0_init]),T_1_init.flatten()))

init_temp = 0.1 
final_temp = 1000
stepsize = 0.01

temp_range_thermo = np.linspace(init_temp,final_temp,100000)

# Imaginary time range propagation 
# imag_time = 1/(temp_range_thermo) # include units
imag_time = np.flip(np.linspace(1/init_temp,0,1000))
#np.flip(imag_time) # flip because time must have order smallest to largest

y_sol = scp.integrate.solve_ivp(fermi_thermofield_prop,(0,imag_time[-1]),y_init,
                                t_eval=(imag_time),args=(H_tilde_dict,N_tilde_dict,n_p),
                                method='DOP853',rtol=1e-12,atol=1e-13)

# Post processing
t_0_values = (np.exp(np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))])))
t_ai_values = np.array([y_sol.y.T[i][1:].reshape((H_tilde_dict['h_ai'].shape)) for i in range(len(y_sol.t))])

sin_theta = np.sqrt(n_p)
cos_theta = np.sqrt(1-n_p)

occ_thermo = []
U_thermo = []
for t_mat in t_ai_values:
    RDM = (np.einsum('p,q,pq->pq', sin_theta, sin_theta, np.eye(n_orbs)) +
                    np.einsum('p,q,pq->pq', cos_theta, sin_theta, t_mat))
    U = (np.trace(H_tilde_dict['h_ij']) +  np.einsum('ia,ai->',H_tilde_dict['h_ia'],t_mat))
    
    occ_thermo.append(np.flip(np.linalg.eigvalsh(RDM)))
    U_thermo.append(U)

chem_pot_thermo = []
for t_mat in t_ai_values:
 
    dT_N = np.zeros_like(t_mat)
    dT_N += N_tilde_dict['n_ai']
    dT_N += np.einsum('ac,ci->ai', N_tilde_dict['n_ab'], t_mat)
    dT_N -= np.einsum('ki,ak->ai', N_tilde_dict['n_ij'], t_mat)
    dT_N -= np.einsum('kc,ak,ci->ai', N_tilde_dict['n_ia'], t_mat, t_mat)

    dT_H = np.zeros_like(t_mat)
    dT_H += H_tilde_dict['h_ai']
    dT_H += np.einsum('ac,ci->ai', H_tilde_dict['h_ab'], t_mat)
    dT_H -= np.einsum('ki,ak->ai', H_tilde_dict['h_ij'], t_mat)
    dT_H -= np.einsum('kc,ak,ci->ai', H_tilde_dict['h_ia'], t_mat, t_mat)

    mu = np.einsum('p,p,pp->', cos_theta, sin_theta, dT_H) / np.einsum('p,p,pp->', cos_theta, sin_theta, dT_N)
    chem_pot_thermo.append(mu)

beta,U_anal,occ_anal,Z_anal,chem_pot_anal,dens_mats = th.analytic_results(.1,1000,hamiltonian,n_el)
mu_int = scp.integrate.cumulative_simpson(chem_pot_thermo,x=y_sol.t)
chem_pot_thermo = np.block([np.array(0),mu_int])-np.log((1-(n_el/n_orbs))/(n_el/n_orbs))
# breakpoint()

kB_eV = 8.617333262e-5
e_el = np.sum(np.linalg.eigvalsh(hamiltonian)[:n_el])
entropy_thermo = (np.log(t_0_values.flatten()) + (np.array(U_thermo))*beta - n_el*chem_pot_thermo)
entropy_anal = (np.log(Z_anal) + (np.array(U_anal))*beta - (n_el*np.array(chem_pot_anal)))
arr1 = np.stack(occ_thermo, axis=0)   # shape (N, 5)
arr2 = np.stack(occ_anal, axis=0)   # shape (N, 5)
entropy_based_partial_occ_thermo = -np.sum(arr1*np.log(arr1)+(1-arr1)*np.log(1-arr1),axis=1)
entropy_based_partial_occ_anal = -np.sum(arr2*np.log(arr2)+(1-arr2)*np.log(1-arr2),axis=1) 

# breakpoint()
helmholtz_thermo = -(1/(y_sol.t))*np.log(t_0_values.flatten())  + n_el*np.array(chem_pot_thermo/beta)
helmholtz_anal =  -(1/np.array(beta))*np.log(Z_anal) + n_el*(np.array(chem_pot_anal)/beta)
 

idx = list(range(0, len(beta),10))
if idx[-1] != len(beta) - 1:
    idx.append(len(beta) - 1)
fig, axs = plt.subplots(4,figsize =(8,10) ,sharex=True)
l1, = axs[0].plot(y_sol.t, np.log(t_0_values.flatten()), label="Thermofield CCS") 
l2, = axs[0].plot(beta, np.log(Z_anal), 'rx', label="Exact",markevery=5)

axs[1].plot(y_sol.t, U_thermo, label="Thermofield CCS")
axs[1].plot(beta, U_anal, 'rx', label="Exact",markevery=5)
axs[2].plot(y_sol.t, helmholtz_thermo, label="Thermofield CCS")
axs[2].plot(beta, helmholtz_anal, 'rx', label="Exact",markevery=5)
axs[2].set_ylim(-100, 0)

axs[3].plot(y_sol.t, entropy_thermo, label="Thermofield CCS")
axs[3].plot(beta, entropy_anal, 'rx', label="Exact",markevery=5)
# axs[3].plot(y_sol.t, entropy_based_partial_occ_thermo, label="Thermofield CCS")
# axs[3].plot(beta, entropy_based_partial_occ_anal, 'rx', label="Exact",markevery=5)
# axs[3].set_ylim(4, 10)

axs[3].set_xlabel(r'$\beta$ eV$^{-1}$')
axs[3].set_xlim(0, 1)
axs[0].set_ylabel(r'$\log(Z)$')
axs[1].set_ylabel(r'$U$')
axs[2].set_ylabel(r'$F$')
axs[3].set_ylabel(r'$S/kb$')
plt.show()

breakpoint()
plt.plot(y_sol.t,np.array(chem_pot_thermo),label='Thermofield CCS')
# plt.plot(y_sol.t,mu_int,label=' int mu CCS')
plt.plot(beta,np.array(chem_pot_anal),'rx',label = 'Exact',markevery=50)
# plt.hlines(0.0547386331449945,0,10,'r')
plt.xlabel(r'$\beta$ eV$^{-1}$')
plt.ylabel(r'$\alpha$')
# plt.legend()
# plt.ylim(0,10)
plt.xlim(0,4)
plt.show()
breakpoint()
ig, ax = plt.subplots()

arr1 = np.stack(occ_thermo, axis=0)   # shape (N, 5)
arr2 = np.stack(occ_anal, axis=0)   # shape (N, 5)

entropy_based_partial_occ_thermo = -np.sum(arr1*np.log(arr1)+(1-arr1)*np.log(1-arr1),axis=1)
entropy_based_partial_occ_anal = -np.sum(arr2*np.log(arr2)+(1-arr2)*np.log(1-arr2),axis=1) 
# First list, all 5 lines same color, one legend label
# Second list, different color, one legend label
color1 = "tab:blue"
for j in range(arr1.shape[1]):
    if j == 0:
        ax.plot(y_sol.t, arr1[:, j], color=color1, label="Thermofield CCS")
    else:
        ax.plot(y_sol.t, arr1[:, j],color=color1)

for j in range(arr2.shape[1]):
    if j == 0:
        ax.plot(beta, arr2[:, j], 'rx',markevery=50, label="Exact")
    else:
        ax.plot(beta, arr2[:, j], 'rx',markevery=50)

ax.set_xlabel(r"$\beta$ eV$^{-1}$ ")
ax.set_ylabel("Partial orbital occupation")
ax.set_xlim(0,9)
# ax.legend()
plt.show()

breakpoint()
# tnoe trials
def tnoe_qauntities(Hamiltonian,n_el):
    num_orbs = np.shape(hamiltonian)[0]
    d1 = np.eye(num_orbs)
    f = n_el/num_orbs
    fbar = 1-f 

    # zeroth order qauntities 
    h0 = f*np.trace(hamiltonian)
    d0 = f*np.trace(d1)
    
    H = {'h0':h0,'h1':Hamiltonian}
    D = {'d0':d0,'d1':d1}

    # Thermal initial qauntities
    t_0_init = np.trace(np.log(1+(f/fbar))*d1)
    t_1_init = np.zeros_like(Hamiltonian, dtype=float)
    
    init_qauntities = (t_0_init,t_1_init)
    static_qauntities = (H,D,f,fbar)
    return (init_qauntities,static_qauntities)

def tnoe_prop(t,y,static_qauntities):

    H,D,f,fbar = static_qauntities 
    n_el = D['d0']
    # breakpoint()
    t_0 = y[0] 
    T_ai = y[1:].reshape((H['h1'].shape))
    
    dT_H = np.zeros_like(T_ai)  
    dT_H += fbar*f*H['h1']
    dT_H += fbar*np.einsum('ac,ci->ai', H['h1'], T_ai)
    dT_H -= f*np.einsum('ak,ki->ai', T_ai, H['h1'])
    dT_H -= np.einsum('ak,kc,ci->ai',  T_ai,H['h1'],T_ai)

    dT_D1 = np.zeros_like(T_ai)
    dT_D1 += fbar*f*D['d1']
    dT_D1 += fbar*T_ai
    dT_D1 -= f*T_ai
    dT_D1 -= np.einsum('ak,kc,ci->ai',  T_ai,D['d1'],T_ai)

    alpha = np.trace(dT_H)/np.trace(dT_D1)


    dt_0 = -(H['h0'] +  np.einsum('ia,ai->',H['h1'],T_ai)-(alpha * n_el))
    dT_ai = -(dT_H -alpha*dT_D1)

    y_dt = np.concatenate((np.array([dt_0]),dT_ai.flatten()))

    return (y_dt)

tnoe_init_T, tnoe_static = tnoe_qauntities(hamiltonian,n_el)
tnoe_t0, tnoe_t1 = tnoe_init_T
breakpoint()
tnoe_y_init = np.concatenate((np.array([tnoe_t0]),tnoe_t1.flatten()))

tnoe_y_sol = scp.integrate.solve_ivp(tnoe_prop,(0,imag_time[-1]),tnoe_y_init,
                                t_eval=(imag_time),args=(tnoe_static,),
                                method='DOP853',rtol=1e-12,atol=1e-13)

# Post processing
tnoe_t_0_values = (np.exp(np.array([tnoe_y_sol.y.T[i][:1] for i in range(len(tnoe_y_sol.t))])))
tnoe_t_ai_values = np.array([tnoe_y_sol.y.T[i][1:].reshape((hamiltonian.shape)) for i in range(len(tnoe_y_sol.t))])

H,D,f,fbar = tnoe_static
tnoe_occ = []
tnoe_Us = []

for t_mat in tnoe_t_ai_values:
    RDM_tnoe = (f*D['d1']+t_mat)
    U_tnoe = (H['h0'] + np.einsum('kc,ck->',H['h1'],t_mat))
    
    tnoe_occ.append(np.flip(np.linalg.eigvalsh(RDM_tnoe)))
    tnoe_Us.append(U_tnoe)

alphas = []
for t_mat in tnoe_t_ai_values:

    dT_H = np.zeros_like(t_mat)  
    dT_H += fbar*f*H['h1']
    dT_H += fbar*np.einsum('ac,ci->ai', H['h1'], t_mat)
    dT_H -= f*np.einsum('ak,ki->ai', t_mat, H['h1'])
    dT_H -= np.einsum('ak,kc,ci->ai',  t_mat,H['h1'],t_mat)

    dT_D1 = np.zeros_like(t_mat)
    dT_D1 += fbar*f*D['d1']
    dT_D1 += fbar*t_mat
    dT_D1 -= f*t_mat
    dT_D1 -= np.einsum('ak,kc,ci->ai',  t_mat,D['d1'],t_mat)

    alpha = np.trace(dT_H)/np.trace(dT_D1)

    alphas.append(alpha)

mu_tnoe = scp.integrate.cumulative_simpson(alphas,x=y_sol.t)
chem_pot_tnoe = np.block([np.array(0),mu_tnoe])-np.log(fbar/f)
tnoe_occs = np.stack(tnoe_occ)

# Z 
plt.plot(y_sol.t, np.exp(e_el*beta)*(t_0_values.flatten()), label="Thermofield CCS")
plt.plot(y_sol.t, np.exp(e_el*beta)*(tnoe_t_0_values.flatten()),'--',label="TNOE CCS")
plt.plot(beta, np.exp(e_el*beta)*(Z_anal), 'rx', label="Exact",markevery=5)
plt.ylabel(r'$\log(Z)$')
plt.legend()
plt.show()


plt.plot(y_sol.t, U_thermo, label="Thermofield CCS")
plt.plot(y_sol.t,tnoe_Us,'--',label="TNOE CCS")
plt.plot(beta, U_anal, 'rx', label="Exact",markevery=5)
plt.ylabel(r'$U$')
plt.legend()
plt.show()

plt.plot(y_sol.t,np.array(chem_pot_thermo),label='Thermofield CCS')
plt.plot(y_sol.t,chem_pot_tnoe)
plt.plot(beta,np.array(chem_pot_anal),'rx',label = 'Exact',markevery=50)
plt.xlabel(r'$\beta$ eV$^{-1}$')
plt.ylabel(r'$\alpha$')
plt.legend()
plt.ylim(-0.5,0.4)
plt.xlim(0,4)
plt.show()

color1 = "tab:blue"
color2 = "tab:orange"
fig, ax = plt.subplots()
for j in range(arr1.shape[1]):
    if j == 0:
        ax.plot(y_sol.t, arr1[:, j], color=color1, label="Thermofield CCS")
    else:
        ax.plot(y_sol.t, arr1[:, j],color=color1)

for j in range(tnoe_occs.shape[1]):
    if j == 0:
        ax.plot(y_sol.t, tnoe_occs[:, j], color=color2, label="tnoe ccs")
    else:
        ax.plot(y_sol.t, tnoe_occs[:, j],color=color2)

for j in range(arr2.shape[1]):
    if j == 0:
        ax.plot(beta, arr2[:, j], 'rx',markevery=50, label="Exact")
    else:
        ax.plot(beta, arr2[:, j], 'rx',markevery=50)


ax.set_xlabel(r"$\beta$ eV$^{-1}$ ")
ax.set_ylabel("Partial orbital occupation")
ax.set_xlim(0,9)
ax.legend()
plt.show()



breakpoint()
