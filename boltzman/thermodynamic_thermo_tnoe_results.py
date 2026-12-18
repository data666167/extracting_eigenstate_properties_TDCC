import numpy as np
import matplotlib.pyplot as plt
from . import boltz_utils as bz

# beta range
beta = np.linspace(0,2,1000)

hamiltonian = bz.random_symmetric_non_degenerate_int(10,seed=3)
physical_hilbert_space_dim = hamiltonian.shape[0]

# Analytical results
beta_anal, int_eng_anal, occ_anal, Z_anal = bz.analytic_results_boltzmann(beta,hamiltonian) 

# Thermofield results  
H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)
beta_thermo, partition_results_thermo, t_ai_t_thermo = bz.de_solver(T_init,beta,H_tilde)
 
# TNOE results
Tnoe_dict = bz.tnoe_quantities(hamiltonian)
beta_tnoe, partition_results_tnoe,t_ai_t_tnoe =bz.tnoe_thermal_solver(None,beta,Tnoe_dict)

 
# Thermofield and analytical post processing 
# Calculate thermofield internal energy 
internal_energy_tnoe =[]
internal_energy_thermo =[]
for i in range(len(beta)):
    U_thermo = (np.trace(H_tilde['h_ij']) +  (np.einsum('ia,ai->',H_tilde['h_ia'],t_ai_t_thermo[i])))
    U_tnoe =  Tnoe_dict[0] + np.einsum('pr,rs,sp->',Tnoe_dict[1],t_ai_t_tnoe[i],Tnoe_dict['d0']) 
    internal_energy_thermo.append(U_thermo)
    internal_energy_tnoe.append(U_tnoe)

entropy_anal = np.log(Z_anal) + int_eng_anal*beta
entropy_thermo = np.log(partition_results_thermo.flatten()*physical_hilbert_space_dim) + np.array(internal_energy_thermo)*beta_thermo
entropy_tnoe = np.log(partition_results_tnoe.flatten()*physical_hilbert_space_dim) + np.array(internal_energy_thermo)*beta_tnoe

helmholtz_energy_anal =  -np.log(Z_anal)/beta
helmholtz_energy_thermo = -np.log(partition_results_thermo.flatten()*physical_hilbert_space_dim)/beta_thermo
helmholtz_energy_tnoe = -np.log(partition_results_tnoe.flatten()*physical_hilbert_space_dim)/beta_tnoe


fig, axs = plt.subplots(4, 1,sharex=True)
axs[0].plot(beta_thermo, np.log10(partition_results_thermo.flatten()*physical_hilbert_space_dim))
axs[0].plot(beta_tnoe, np.log10(partition_results_tnoe.flatten()*physical_hilbert_space_dim),'-.')
axs[0].plot(beta_anal, np.log10(Z_anal),'rx',markevery=10)
axs[0].set_ylabel(r'log$_{10}$Z', fontsize=14)
axs[0].tick_params(axis='both', which='major', labelsize=12)

axs[1].plot(beta_thermo, internal_energy_thermo)
axs[1].plot(beta_tnoe, internal_energy_tnoe,'-.')
axs[1].plot(beta_anal, int_eng_anal,'rx',markevery=10)
axs[1].set_ylabel(r'U', fontsize=14)
axs[1].tick_params(axis='both', which='major', labelsize=12)

axs[2].plot(beta_thermo[1:], helmholtz_energy_thermo[1:])
axs[2].plot(beta_tnoe[1:], helmholtz_energy_tnoe[1:],'-.')
axs[2].plot(beta_anal[1:], helmholtz_energy_anal[1:],'rx',markevery=10,)
axs[2].set_ylabel(r'F', fontsize=14)
axs[2].tick_params(axis='both', which='major', labelsize=12)

axs[3].plot(beta_thermo, entropy_thermo)
axs[3].plot(beta_tnoe, entropy_tnoe,'-.')
axs[3].plot(beta_anal, entropy_anal,'rx',markevery=10)
axs[3].set_ylabel(r'S', fontsize=14)
axs[3].tick_params(axis='both', which='major', labelsize=12)
axs[3].set_xlim(0, 0.5)
axs[3].set_xlabel(r'Temperature (K)')
plt.show()

breakpoint()






