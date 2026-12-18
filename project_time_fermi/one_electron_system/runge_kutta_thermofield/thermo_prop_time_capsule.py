import numpy as np
import thermofield_utils_prop_capsule as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap

# This version is not written in terms of beta for plotting purposes  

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
mu,n_p = th.fermi_dirac_mu(hamiltonian,reference_temp=100,number_electrons=n_el)

breakpoint()
H_tilde_dict = th.h_tilde(hamiltonian,n_p)
N_tilde_dict = th.n_tilde(n_p)
 
init_density = (n_el/len(n_p))*np.eye(len(n_p))
T_1_init = th.initialize_tamplitude(init_density,n_p)
t_0_init = n_orbs*np.log(1+((n_el/n_orbs)/(1-(n_el/n_orbs))))
y_init = np.concatenate((np.array([t_0_init]),T_1_init.flatten()))

init_temp = 0.07
final_temp = 1000
stepsize = 0.01
temp_range_thermo = np.arange(init_temp,final_temp,stepsize)

kB_eV = 8.617333262e-5
    
# Imaginary time range propagation 
imag_time = 1/(temp_range_thermo) # include units
imag_time = np.flip(imag_time) # flip because time must have order smallest to largest
breakpoint()
y_sol = scp.integrate.solve_ivp(fermi_thermofield_prop,(0,imag_time[-1]),y_init,
                                t_eval=(imag_time),args=(H_tilde_dict,N_tilde_dict,n_p),
                                method='DOP853',rtol=1e-12,atol=1e-13)
breakpoint()
# Post processing
t_0_values = np.flip(np.exp(np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))])))
t_ai_values = np.flip(np.array([y_sol.y.T[i][1:].reshape((H_tilde_dict['h_ai'].shape)) for i in range(len(y_sol.t))]),0)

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


entropy_thermo = np.log(t_0_values.flatten()) + np.array(U_thermo)/temp_range_thermo
helmholtz_thermo = np.array(U_thermo ) - temp_range_thermo*entropy_thermo
breakpoint()
helmholtz_thermo_2 = - temp_range_thermo*np.log(t_0_values.flatten()) + np.array(chem_pot_thermo)*3

# anal calcs 
temp,U_anal,occ_anal,Z_anal,chem_pot_anal,dens_mats = th.analytic_results(.56,1000,hamiltonian,n_el)
entropy_anal = np.log(Z_anal) + U_anal/temp
helmholtz_anal = U_anal - temp*entropy_anal
helmholtz_anal_2 = -temp*np.log(Z_anal) + np.array(chem_pot_anal)*3

kb = 0.695034800 # cm
# kb = 8.617333262E-5 # eV/K


# plotting 
fig, axs = plt.subplots(4,figsize =(8,10) ,sharex=True)

l1, = axs[0].plot(temp_range_thermo/kb, t_0_values, label="Thermofield CCS")
l2, = axs[0].plot(temp/kb, Z_anal, 'rx', label="Exact", markevery=5)
axs[0].set_ylim(-1,160000000)

axs[1].plot(temp_range_thermo/kb, U_thermo, label="Thermofield CCS")
axs[1].plot(temp/kb, U_anal, 'rx', label="Exact", markevery=5)
axs[2].plot(temp_range_thermo/kb, helmholtz_thermo, label="Thermofield CCS")
axs[2].plot(temp_range_thermo/kb, helmholtz_thermo_2,':',label="Thermofield CCS_2")
axs[2].plot(temp/kb, helmholtz_anal, 'rx', label="Exact", markevery=5)
axs[2].plot(temp/kb, helmholtz_anal_2, 'bx', label="Exact_2", markevery=5)
axs[3].plot(temp_range_thermo/kb, entropy_thermo, label="Thermofield CCS")
axs[3].plot(temp/kb, entropy_anal, 'rx', label="Exact", markevery=5)

axs[3].set_xlabel('Temperature (K)')
axs[2].set_ylim(-8, -50)
axs[3].set_xlim(0, 10)

axs[0].set_ylabel(r'$Z$')
axs[1].set_ylabel(r'$U$')
axs[2].set_ylabel(r'$F$')
axs[3].set_ylabel(r'$S/k_B$')

plt.show()

plt.plot(temp_range_thermo/kb,np.array(chem_pot_thermo),label='Thermofield CCS')
plt.plot(temp/kb,np.array(chem_pot_anal),label = 'Exact')
plt.xlabel('Temperature (K)')
plt.ylabel(r'$\mu$')
# plt.xlim(0,10)
plt.legend()
plt.show()

ig, ax = plt.subplots()

arr1 = np.stack(occ_thermo, axis=0)   # shape (N, 5)
arr2 = np.stack(occ_anal, axis=0)   # shape (N, 5)

# First list, all 5 lines same color, one legend label
color1 = "tab:blue"
for j in range(arr1.shape[1]):
    if j == 0:
        ax.plot(temp_range_thermo/kb, arr1[:, j], color=color1, label="Thermofield CCS")
    else:
        ax.plot(temp_range_thermo/kb, arr1[:, j], color=color1)

# Second list, different color, one legend label
for j in range(arr2.shape[1]):
    if j == 0:
        ax.plot(temp/kb, arr2[:, j], 'rx', markevery = 5, label="Exact")
    else:
        ax.plot(temp/kb, arr2[:, j], 'rx', markevery = 5)

ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Partial orbital occupation")
ax.set_xlim(0,10)
ax.legend()
plt.show()

breakpoint()
