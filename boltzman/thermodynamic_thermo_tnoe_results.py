import numpy as np
import matplotlib.pyplot as plt
from . import boltz_utils as bz

# beta range
beta = np.linspace(0,2,1000)

hamiltonian = bz.random_symmetric_non_degenerate_int(10,seed=3)
physical_hilbert_space_dim = hamiltonian.shape[0]

# Analytical results
temps, int_eng_anal, occ_anal, Z_anal = bz.analytic_results_boltzmann(beta,hamiltonian) 

# Thermofield results  
H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)
real_temp_values, partition_results,t_ai_t =bz.de_solver(T_init,beta,H_tilde)
 
# Thermofield and analytical post processing 
# Calculate thermofield internal energy 
U_t =[]
for i in range(len(real_temp_values)):
    U = (np.trace(H_tilde['h_ij']) +  (np.einsum('ia,ai->',H_tilde['h_ia'],t_ai_t[i])))
    U_t.append(U)

entropy_thermo = np.log(partition_results.flatten()*physical_hilbert_space_dim) + np.array(U_t)*beta
entropy_anal = np.log(Z_anal) + int_eng_anal*beta

Helmholtz_energy_anal =  -np.log(Z_anal)/beta
Helmholtz_energy_thermo = -np.log(partition_results.flatten()*physical_hilbert_space_dim)/beta

fig, axs = plt.subplots(4, 1,sharex=True)

axs[0].plot(real_temp_values, np.log10(partition_results.flatten()*physical_hilbert_space_dim))
axs[0].plot(temps, np.log10(Z_anal),'rx',markevery=10)
axs[0].set_ylabel(r'log$_{10}$Z', fontsize=14)
axs[0].tick_params(axis='both', which='major', labelsize=12)

axs[1].plot(real_temp_values, U_t,label='Thermofield CCS')
axs[1].plot(temps, int_eng_anal,'rx',markevery=10,label='ED')
axs[1].set_ylabel(r'U', fontsize=14)
axs[1].tick_params(axis='both', which='major', labelsize=12)

axs[2].plot(real_temp_values[1:], Helmholtz_energy_thermo[1:])
axs[2].plot(temps[1:],Helmholtz_energy_anal[1:],'rx',markevery=10,)
axs[2].set_ylabel(r'F', fontsize=14)
axs[2].tick_params(axis='both', which='major', labelsize=12)

axs[3].plot(real_temp_values, entropy_thermo,label="Thermofield CCSD")
axs[3].plot(temps, entropy_anal,'rx',markevery=10,label="ED",)
axs[3].set_ylabel(r'S', fontsize=14)
axs[3].tick_params(axis='both', which='major', labelsize=12)
axs[3].set_xlim(0, 0.5)
axs[3].set_xlabel(r'Temperature (K)')
# axs[3].legend()

plt.show()

# TNOE propagation
Tnoe_dict = bz.tnoe_quantities(hamiltonian)
tnoe_real_temp_values, tnoe_partition_results,tnoe_t_ai_t =bz.tnoe_thermal_solver(None,beta,Tnoe_dict)

# Tnoe post processing 
# Calculate tnoe internal energy
U_tnoe =[]
for i in range(len(beta)):
    U =  Tnoe_dict[0] + np.einsum('pr,rs,sp->',Tnoe_dict[1],tnoe_t_ai_t[i],Tnoe_dict['d0']) 
    U_tnoe.append(U)

entropy_tnoe = np.log(tnoe_partition_results.flatten()*physical_hilbert_space_dim) + np.array(U_tnoe)*beta
Helmholtz_energy_tnoe = -np.log(tnoe_partition_results.flatten()*physical_hilbert_space_dim)/beta

fig, axs = plt.subplots(4, 1,sharex=True)

axs[0].plot(real_temp_values, np.log10(partition_results.flatten()*physical_hilbert_space_dim))
axs[0].plot(tnoe_real_temp_values, np.log10(tnoe_partition_results.flatten()*physical_hilbert_space_dim),':')
axs[0].plot(temps, np.log10(Z_anal),'rx')
axs[0].set_ylabel(r'log$_{10}$Z', fontsize=14)
axs[0].tick_params(axis='both', which='major', labelsize=12)

axs[1].plot(real_temp_values, entropy_thermo,label="Thermofield CCSD")
axs[1].plot(tnoe_real_temp_values, entropy_tnoe,':',label="Thermofield CCSD")
axs[1].plot(temps, entropy_anal,'rx',label="ED",)
axs[1].set_ylabel(r'S', fontsize=14)
axs[1].tick_params(axis='both', which='major', labelsize=12)
axs[1].legend()

axs[2].plot(real_temp_values, Helmholtz_energy_thermo)
axs[2].plot(tnoe_real_temp_values, Helmholtz_energy_tnoe,':')
axs[2].plot(temps,Helmholtz_energy_anal,'rx',)
axs[2].set_ylabel(r'F', fontsize=14)
axs[2].tick_params(axis='both', which='major', labelsize=12)

axs[3].plot(real_temp_values, U_t,label='Thermofield CCS')
axs[3].plot(tnoe_real_temp_values, U_tnoe,':',label='Thermofield CCS')
axs[3].plot(temps, int_eng_anal,'rx',label='ED')
axs[3].set_ylabel(r'U', fontsize=14)
axs[3].tick_params(axis='both', which='major', labelsize=12)
axs[3].set_xlabel(r'Temperature (K)')
axs[3].set_xlim(0, 0.5)

plt.show()

# internal energy error checking 
# np.abs(np.array(U_t)-int_eng_anal)
# np.abs(np.array(U_tnoe)-int_eng_anal)

breakpoint()






