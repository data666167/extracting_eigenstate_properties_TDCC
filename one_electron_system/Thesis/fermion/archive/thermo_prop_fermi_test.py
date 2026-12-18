import numpy as np
import thermofield_utils_thesis as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap
# This old and not to be used for thermal propagation 
hamiltonian = np.array([[-6 , 1 , 0.5 , .3  , .25 , .2],
[ 1 , -6 ,  1  , 0.5 , .3  , .25],
[.5 ,  1 ,  15 , 1  ,  0.5 , .3],
[.3 , 0.5 , 1  , 18 ,  1   , 0.5],
[0.25 , 0.3 , 0.5 , 1 , 28 ,   1],
[0.2 , .25 , .3 , 0.5 ,  1  ,   31]])

# hamiltonian = np.array(
#     [[-1, 0.7, 0.3, 1,2],
#     [ 0.7, -3, 0.7, 0.75,0.8], 
#     [ 0.3,  0.7, 3, 0.6,0.75],
#     [ 1,  0.75, 0.6, 2,0.2],
#     [ 2,  0.8, 0.75,.2,4]])

  
n_el = 2
breakpoint()
mu,n_p = th.fermi_dirac_mu(hamiltonian,reference_temp=100,number_electrons=n_el)
H_tilde_dict = th.h_tilde(hamiltonian,n_p)

  
# prepare number operator
N_tilde_dict = th.n_tilde(n_p)

# initial bogoliubov t_amplitude is given by 
init_density = (n_el/len(n_p))*np.eye(len(n_p))
# breakpoint()
T_1 = th.initialize_tamplitude(init_density,n_p)
# breakpoint()

# def fermi_thermofield_prop(dT_ai:np.array,H:np.array,N:np.array,partial_occupation:np.array) ->  Tuple[np.array, float]:
#     """ The derivative of the T_1 amplitudes  

#     Parameters
#     ----------
#     dT_ai : np.array
#         Some value of time   
#     H : np.array
#         1 electron hamiltonian 
#     reference_state : int
#         Number of electron to create the reference configuration used to the initial value problem of the coupled TDCC odes
#         ex. reference_state = 2, has corresponding occupation number vector (1,1,0,0)
#     thermofield : bool, optional
#         Parameter for whether the hamiltonian used is the thermofield hamiltonian such that the correct partition of the hamiltonian 
#         is used, by default False

#     Returns
#     -------
#     np.array
#         the flattened array containing the derivative of the T_ai and T_0 for a given time step, the 2 derivatives are concatenated 
#         to make a 1d array  
#     """  
    
#     sin = np.sqrt(partial_occupation)
#     cos = np.sqrt(1-partial_occupation)
    
#     dT_N = np.zeros(np.shape(dT_ai))    
#     dT_N += N['n_ai']
#     dT_N += np.einsum('ac,ci->ai', N['n_ab'], dT_ai)
#     dT_N -= np.einsum('ki,ak->ai', N['n_ij'], dT_ai)
#     dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], dT_ai, dT_ai)            
    
#     dT_H = np.zeros(np.shape(dT_ai))
#     dT_H += H['h_ai']
#     dT_H += np.einsum('ac,ci->ai', H['h_ab'], dT_ai)
#     dT_H -= np.einsum('ki,ak->ai', H['h_ij'], dT_ai)
#     dT_H -= np.einsum('kc,ak,ci->ai', H['h_ia'], dT_ai,dT_ai)
      
#     mu = np.einsum('p,p,pp->', cos, sin, dT_H)
#     mu /=np.einsum('p,p,pp->', cos, sin, dT_N)
#     # mu = 0
#     # breakpoint()
#     dT_ai = (dT_H - mu*dT_N) 
#     # breakpoint()
#     return (dT_ai,mu)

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


kb = 0.695034800
temp_eu, U,occ,pocc,Z,chem_pot_TFCC = euler_solver(T_1,T_final=0.6,number_of_steps=10000,H=H_tilde_dict
                                     ,N=N_tilde_dict,reference_partial_occ=n_p,n_el=n_el)

temp,U_fermi,occ_anal,Z_anal,chem_pot_anal,dens_mats = th.analytic_results(0.6,1000,hamiltonian,n_el)
breakpoint()

entropy_eu = np.log(Z) + U/temp_eu
helmholtz_eu = U - temp_eu*entropy_eu 

entropy_anal = np.log(Z_anal) + U_fermi/temp
helmholtz_anal = U_fermi - temp*entropy_anal

plt.plot(temp_eu,U,label='shit')
plt.plot(temp,U_fermi,label='Exact')
plt.title('Int energy')
plt.legend()
plt.show()

plt.title('Z')
plt.plot(temp_eu,Z)
plt.plot(temp,Z_anal)
plt.legend()
plt.show()

fig, axs = plt.subplots(4,figsize =(8,10) ,sharex=True)

l1, = axs[0].plot(temp_eu/kb, Z, label="Thermofield CCS")
l2, = axs[0].plot(temp/kb, Z_anal, 'rx', label="Exact", markevery=1)

axs[1].plot(temp_eu/kb, U, label="Thermofield CCS")
axs[1].plot(temp/kb, U_fermi, 'rx', label="Exact", markevery=1)
axs[2].plot(temp_eu/kb, helmholtz_eu, label="Thermofield CCS")
axs[2].plot(temp/kb, helmholtz_anal, 'rx', label="Exact", markevery=1)
axs[3].plot(temp_eu/kb, entropy_eu, label="Thermofield CCS")
axs[3].plot(temp/kb, entropy_anal, 'rx', label="Exact", markevery=1)

axs[3].set_xlabel('Temperature (K)')
axs[2].set_ylim(-8, -50)
axs[3].set_xlim(0, 1000)

# use only these two handles for the legend
axs[0].legend([l1, l2], ["Thermofield CCS", "Exact"], loc="best")

axs[0].set_ylabel(r'$Z$')
axs[1].set_ylabel(r'$U\ (\mathrm{cm}^{-1})$')
axs[2].set_ylabel(r'$F\ (\mathrm{cm}^{-1})$')
axs[3].set_ylabel(r'$S/k_B\ (\mathrm{cm}^{-1})$')
plt.show()
breakpoint()
from matplotlib.lines import Line2D

# pocc, occ_anal have shape (10000, 5)

lines_ccs = plt.plot(temp_eu/kb, np.array(pocc), color='C0')   # list of 5 Line2D
lines_exact = plt.plot(temp/kb, np.array(occ_anal), 'rx', markevery=5)  # 5 Line2D

# pick one line from each group as handle
line_handle  = lines_ccs[0]
rx_handle    = lines_exact[0]

plt.xlim(0, 10)
plt.xlabel('Temperature (K)')
plt.ylabel('Partial orbital occupation')
plt.legend([line_handle, rx_handle], ['Thermofield CCS', 'Exact'])
plt.show()

breakpoint()
plt.plot(temp_eu/kb,np.array(chem_pot_TFCC),label='Thermofield CCS')
plt.plot(temp/kb,np.array(chem_pot_anal),label = 'Exact')
plt.xlabel('Temperature (K)')
plt.ylabel(r'$\mu$')
plt.xlim(0,1000)
# plt.ylim(0,4)
plt.legend()
plt.show()

plt.plot(temp_eu/kb,np.array(chem_pot_TFCC),label='Thermofield CCS')
plt.plot(temp/kb,np.array(chem_pot_anal),label = 'Exact')
plt.xlabel('Temperature (K)')
plt.ylabel(r'$\mu$')
plt.xlim(0,1000)
# plt.ylim(0,4)
plt.legend()
plt.show()

# this shit breaks 
from matplotlib.lines import Line2D
lines = plt.plot(temp_eu/kb, pocc, color='C0')   
line_handle = lines[0]
rx_handle, = plt.plot(temp/kb, occ_anal, 'rx',markevery=5)
plt.xlim(0, 10)
plt.legend([line_handle, rx_handle], ['Thermofield CCS', 'Exact'])
plt.xlabel('Temperature (K)')
plt.ylabel('Partial orbital occupation')
plt.show()
breakpoint()


