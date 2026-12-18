import numpy as np
import thermofield_funcs_imag as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap


# simple 3x3 system 
# hamiltonian = np.array([[1,1,2,5],[0,2,2,5],[0,0,3,2],[0,0,2,2]])
# hamiltonian = (hamiltonian+hamiltonian.T)/2

hamiltonian = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])
n_el = 1

hamiltonian = np.array(
    [[-1, 0.7 ],
    [ 0.7, -3 ]])

# mu,n_p = th.fermi_dirac_mu(hamiltonian,reference_temp=100,number_electrons=n_el)
n_p = 0.5*np.ones(2)
H_tilde_dict = th.h_tilde(hamiltonian,n_p)

  
# prepare number operator
N_tilde_dict = th.n_tilde(n_p)

# initial bogoliubov t_amplitude is given by 
init_density = (n_el/len(n_p))*np.eye(len(n_p),dtype=complex)
# breakpoint()
T_1 = th.initialize_tamplitude(init_density,n_p)
# breakpoint()

def euler_solver(T_initial,T_final,number_of_steps,H,N,reference_partial_occ,n_el):
    kb = 1
    sin_theta = np.sqrt(reference_partial_occ)
    cos_theta = np.sqrt(1-reference_partial_occ)
    n_orbs = len(reference_partial_occ)
 
    # initialize the temperature values for graphing
    beta_final = 1/(kb*T_final)
    dtau = beta_final/number_of_steps 
    # breakpoint()
    beta_values = np.linspace(dtau, beta_final, number_of_steps) 
    # initial partition func 
    # breakpoint()
    t_0 = n_orbs*np.log(1+((n_el/n_orbs)/(1-(n_el/n_orbs))))
    # breakpoint()
    # t_0 = n_orbs*np.log((n_el/n_orbs)) 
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
        t_0 -= 1j*dtau*((np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai))-(mu * n_el)) # trace condition N_tilde[ij]
        T_ai -= 1j*dtau*dT_ai 
         
        # properties 
        U_t = (np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai))
        # RDM_t = (np.einsum('p,q,pq->pq', sin_theta, sin_theta, np.eye(n_orbs)) +
        #           np.einsum('p,q,pq->pq', cos_theta, sin_theta, T_ai))
        # assert np.isclose(RDM_t.T,RDM_t).all()        
        # if i == 1000:
        #     breakpoint()
        # partial_occupations_t = np.flip(np.linalg.eigvalsh(RDM_t))
        # total_occupation_t = np.trace(RDM_t)
        if np.any(np.isnan(T_ai)):
            breakpoint()
        print(i,1/beta_values[i],'  ',T_ai)
        print(t_0)
        # Append results
        partition_results.append(np.exp(t_0))
        internal_energy_results.append(U_t)
        # occupation_results.append(total_occupation_t)
        # partial_occ_results.append(partial_occupations_t)
        chemical_pot.append(mu)
    return(real_temp_values,internal_energy_results,occupation_results,partial_occ_results,partition_results,chemical_pot)

temp_final = 100
temp_eu, U,occ,pocc,Z,chem_pot_TFCC = euler_solver(T_1,T_final=0.1,number_of_steps=10000,H=H_tilde_dict
                                     ,N=N_tilde_dict,reference_partial_occ=n_p,n_el=n_el)

temp,U_fermi,occ_anal,Z_anal,chem_pot_anal,dens_mats = th.analytic_results(0.1,1000,hamiltonian,n_el)

entropy_eu = np.log(Z) + U/temp_eu
helmholtz_eu = U - temp_eu*entropy_eu #-(temp_eu)*np.log(Z)

entropy_anal = np.log(Z_anal) + U_fermi/temp
helmholtz_anal = U_fermi - temp*entropy_anal #-(temp)*np.log(Z_anal)

# plt.plot(temp_eu,U,label='shit')
# plt.plot(temp,U_fermi,label='Exact')
# plt.title('Int energy')
# plt.legend()
# plt.show()
# plt.title('F')
# plt.plot(temp_eu,helmholtz_eu)
# plt.plot(temp,helmholtz_anal)
# plt.legend()
# plt.show()


fig, axs = plt.subplots(2,sharex=True)
# axs[0].plot(temp_eu, Z,label="Thermofield CCS", color='C0')
# axs[0].plot(temp, Z_anal,'rx',label="ED",markevery=30)
# axs[0].set_ylabel(r'Z', fontsize=14)
# axs[0].tick_params(axis='x', which='both', labelbottom=False)
# # axs[0].set_xlim(0, 50)
# # axs[0].set_ylim(0, 100)
# axs[0].legend()

axs[0].plot(temp_eu, U,label="Thermofield CCS", color='C0')
axs[0].plot(temp, U_fermi,'rx',label="ED",markevery=30)
axs[0].set_ylabel(r'U', fontsize=14)
axs[0].tick_params(axis='x', which='both', labelbottom=False)

# axs[1].plot(temp_eu,chem_pot_TFCC,label="Thermofield CCS", color='C0')
# axs[1].plot(temp, chem_pot_anal,'rx',label="ED",markevery=30)
# axs[1].set_ylabel(r'$\mu$', fontsize=14)
# axs[1].tick_params(axis='x', which='both')
# axs[1].set_ylim(0,4)
# axs[1].set_xlim(0,50)
# axs[1].set_xlabel('Temperature (K)')

axs[1].plot(temp_eu,Z,label="Thermofield CCS", color='C0')
axs[1].plot(temp, Z_anal,'rx',label="ED")#,markevery=30)
axs[1].set_ylabel(r'$Z$', fontsize=14)
axs[1].tick_params(axis='x', which='both')
# axs[1].set_ylim(0,4)
axs[1].set_xlim(0,50)
axs[1].set_xlabel('Temperature (K)')

fig.savefig(f"one_electron_system/thermofield/fermi_thermo_U_mu.png",dpi=600, bbox_inches='tight')
plt.show()
breakpoint()





fig, axs = plt.subplots(3, 1, sharex=False)

axs[0].plot(temp_eu, entropy_eu,label="Thermofield CCS", color='C0')
axs[0].plot(temp, entropy_anal,'rx',label="ED",markevery=30)
axs[0].set_ylabel(r'S', fontsize=14)
axs[0].tick_params(axis='x', which='both', labelbottom=False)
axs[0].set_xlim(0, 50)
axs[0].legend()

axs[1].plot(temp_eu, pocc, color='C0')
axs[1].plot(temp, occ_anal, 'rx',markevery=30)
axs[1].set_ylabel(r'$n_i$', fontsize=14)
axs[1].tick_params(axis='both', which='major', labelsize=12)
axs[1].set_xlabel('Temperature (K)')
axs[1].set_xlim(0, 50)

axs[2].plot(temp_eu, helmholtz_eu,label="Thermofield CCS", color='C0')
axs[2].plot(temp, helmholtz_anal,'rx',label="ED",markevery=5)
axs[2].set_ylabel(r'F', fontsize=14)
axs[2].tick_params(axis='both', which='major', labelsize=12)
axs[2].set_ylim(-40,-13)
axs[2].set_xlabel('Temperature (K)')
axs[2].set_xlim(.5, 4.7)

fig.tight_layout()  # auto-resolves most overlap
# Optionally, add if still cut off:
plt.subplots_adjust(bottom=0.15)

fig.savefig(f"one_electron_system/thermofield/fermi_thermo_S_F_Occ.png",dpi=600, bbox_inches='tight')
plt.show()

breakpoint()

# fig, axs = plt.subplots(4, 1, sharex=True)
# line, = axs[0].plot(temp_eu,Z, label='Thermofield', color='C0')
# cross, = axs[0].plot(temp,Z_anal, 'rx', label='ED',markevery = 5)

# # Plot again on second subplot, same color
# axs[1].plot(temp_eu, chem_pot_TFCC, color='C0')
# axs[1].plot(temp, chem_pot_anal, 'rx',markevery=5)

# axs[2].plot(temp_eu, helmholtz_eu, color='C0')
# axs[2].plot(temp, helmholtz_anal, 'rx',markevery=5)

# axs[3].plot(temp_eu, occ, color='C0')

# for ax, label in zip(axs, ["Partition function",
#                         "chemical potential",
#                         "helmholtz free energy",
#                         "Particle number"]):
#     ax.set_ylabel('\n'.join(textwrap.wrap(label, 15)), labelpad=10)

# # Add shared xlabel once for all
# fig.supxlabel('Temperature (K)')
# plt.xlim(0,50)
# # Only one legend for all
# fig.legend([line, cross], ['Thermofield CCSD', 'ED'], loc='upper right')
# # plt.tight_layout(rect=[0,0,1,0.95])
# fig.savefig(f"one_electron_system/fermi_thermo_Z_Mu_F_.svg", bbox_inches='tight')
# plt.show()


# fig, axs = plt.subplots(3, 1, sharex=True)
# line, = axs[0].plot(temp_eu,U, label='Thermofield', color='C0')
# cross, = axs[0].plot(temp,U_fermi, 'rx', label='ED',markevery = 5)

# # Plot again on second subplot, same color
# axs[1].plot(temp_eu, entropy_eu, color='C0')
# axs[1].plot(temp, entropy_anal, 'rx',markevery=5)

# axs[2].plot(temp_eu, pocc, color='C0')
# axs[2].plot(temp, occ_anal, 'rx',markevery=5)


# for ax, label in zip(axs, ["Internal energy",
#                         "Entropy",
#                         "Partial occupation"]):
#     ax.set_ylabel('\n'.join(textwrap.wrap(label, 15)), labelpad=10)

# # Add shared xlabel once for all
# fig.supxlabel('Temperature (K)')

# # Only one legend for all
# fig.legend([line, cross], ['Thermofield CCSD', 'ED'], loc='upper right')
# # plt.tight_layout(rect=[0,0,1,0.95])
# plt.xlim(0,50)
# fig.savefig(f"one_electron_system/fermi_thermo_U_S_Ni_.svg", bbox_inches='tight')
# plt.show()

# plt.plot(temp,helmholtz_anal,label = 'Analytic hemholtz')
# plt.plot(temp_eu,helmholtz_eu,'--',label = 'TFCC hemholtz')
# plt.legend()
# plt.title('Hemholtz Comparison')
# plt.xlabel('Temp (K)')
# plt.ylabel('Intensity')
# plt.legend()
# plt.xlim(0,100)
# plt.show()
