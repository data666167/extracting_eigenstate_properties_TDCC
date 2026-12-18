from . import thermodynamic_utils as th
import numpy as np
import matplotlib.pyplot as plt 

hamiltonian ={}
hamiltonian[(0,0)] = 0.01
hamiltonian[(1,0)] = np.array([.01,.04,0.02])  
hamiltonian[(1,1)] = np.array([[.3,0.05,0.09],
                                  [0.05,.2,0.04],
                                  [0.09,0.04,.1]],dtype=complex)            
hamiltonian[(2,0)] = np.array([[0.0115+0.j, 0.003 +0.j, 0.002 +0.j],
                        [0.003 +0.j, 0.05  +0.j, 0.025 +0.j],
                        [0.002 +0.j, 0.025 +0.j, 0.02  +0.j]])
hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()


# compare to thermofield theory in the same range
hamiltonian_thermo ={}
hamiltonian_thermo[(0,0)] = 0.01
hamiltonian_thermo[(1,0)] = np.array([.01,.04,0.02])  
hamiltonian_thermo[(1,1)] = np.array([[.3,0.05,0.09],
                                  [0.05,.2,0.04],
                                  [0.09,0.04,.1]],dtype=complex)            
hamiltonian_thermo[(2,0)] = 2*np.array([[0.0115+0.j, 0.003 +0.j, 0.002 +0.j],
                        [0.003 +0.j, 0.05  +0.j, 0.025 +0.j],
                        [0.002 +0.j, 0.025 +0.j, 0.02  +0.j]])
hamiltonian_thermo[(0,1)] = hamiltonian_thermo[(1,0)].conj().copy()  
hamiltonian_thermo[(0,2)] = hamiltonian_thermo[(2,0)].conj().copy()

beta = np.linspace(0.001,2,10000)
Z,U_alt,alpha,dmat,d2mat = th.general_solution(hamiltonian=hamiltonian,beta=beta)

dense_dict = {(0,0):Z[0],(1,0):alpha,(0,1):alpha,(1,1):dmat[0],(2,0):d2mat[0],(0,2):d2mat[0]}
solved_t,th_internal_energy,t_0_t,t_i_t,t_ij_t,coeffs = th.thermal_solver_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dense_dict)
tf_dict = th.density_mat_comp(t_0_t,t_i_t,t_ij_t,coeffs)

solved_t_DHO,internal_energy_DHO,t_0_t_DHO,t_i_t_DHO,t_ij_t_DHO,coeffs_DHO = th.thermal_solver(hamiltonian_thermo,beta,ref_temp=1/10)
DHO_tf_dict = th.density_mat_comp(t_0_t_DHO,t_i_t_DHO,t_ij_t_DHO,coeffs_DHO)

dho_dict = th.DHO_density_matrix(hamiltonian_thermo,beta[0])
tnoe_dho_time,tnoe_dho_U,tnoe_dho_Z,tnoe_dho_diag_d_i_j,tnoe_dho_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dho_dict)
tnoe_time,tnoe_U,tnoe_Z,tnoe_diag_d_i_j,tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dense_dict)
breakpoint()

print('ERROR of BG diagonal hamiltonian thermofield results')
print('di_j error abs',np.abs(tf_dict[(1,1)]-dmat))
print('d_ij error abs',np.abs(tf_dict[(0,2)]-d2mat))
print('Z error abs',np.abs(tf_dict[(0,0)]-Z))
print('internal energy',np.abs(np.array(th_internal_energy)-np.array(U_alt)))

# print('ERROR of BG diagonal hamiltonian thermofield results')
# print('di_j error abs',np.abs(DHO_tf_d1_1-dmat))
# print('d_ij error abs',np.abs(DHO_tf_d2-d2mat))
# print('Z error abs',np.abs(DHO_tf_z-Z))
# print('internal energy',np.abs(np.array(internal_energy_DHO)-np.array(U_alt)))

# plt.plot(beta,tf_z,'.')
# plt.plot(beta,Z,'.')
# plt.plot(beta,DHO_tf_z,'r.')
# plt.xlim(0.5,10)
# plt.ylim(0,2000)
# plt.show()

plt.plot(beta,np.log10(np.abs(tf_dict[(0,0)]-Z)/np.abs(Z)))
plt.plot(beta,np.log10(np.abs(DHO_tf_dict[(0,0)]-Z)/np.abs(Z)),':')
plt.show()

breakpoint()


diagonal_elements_exact = [np.diag(i) for i in dmat] 
off_diagonal_elements_exact = [i[~np.eye(i.shape[0],dtype=bool)] for i in dmat]

diagonal_elements_thermo = [np.diag(i) for i in tf_dict[(1,1)]] 
off_diagonal_elements_thermo = [i[~np.eye(i.shape[0],dtype=bool)] for i in tf_dict[(1,1)]]

DHO_diagonal_elements_thermo = [np.diag(i) for i in DHO_tf_dict[(1,1)]] 
DHO_off_diagonal_elements_thermo = [i[~np.eye(i.shape[0],dtype=bool)] for i in DHO_tf_dict[(1,1)]]

entropy_exact = np.log(Z) + U_alt*(beta)  
entropy_thermo = np.log(tf_dict[(0,0)]) + th_internal_energy*(beta)
DHO_entropy_thermo = np.log(DHO_tf_dict[(0,0)]) + internal_energy_DHO*(beta)

F_exact = -(1/beta)*np.log(Z)
F_thermo =  -(1/beta)*np.log(tf_dict[(0,0)])
DHO_F_thermo=  -(1/beta)*np.log(DHO_tf_dict[(0,0)])
# Plot as usual


fig, axs = plt.subplots(4,figsize=(8,10),sharex=True)
axs[0].plot(beta,np.log10(tf_dict[(0,0)]), label='Thermofield CCSD', )
axs[0].plot(beta,np.log10(DHO_tf_dict[(0,0)]),':' ,linewidth=3,label='Thermofield CCSD DHO initial', )
axs[0].plot(beta,np.log10(Z), 'rx', label='ED',markevery = 500)
axs[0].set_ylabel(r'$\log_{10}(Z)$', )
axs[0].tick_params(axis='both', which='major', labelsize=12)

axs[1].plot(beta,th_internal_energy, label='Thermofield', )
axs[1].plot(beta,internal_energy_DHO, ':',linewidth=3,label='Thermofield', )
axs[1].plot(beta,U_alt, 'rx', label='ED',markevery = 500)
axs[1].set_ylim(0,100)
axs[1].set_ylabel(r'U', )

axs[2].plot(beta, F_thermo, )
axs[2].plot(beta, DHO_F_thermo,':',linewidth=3)
axs[2].plot(beta, F_exact, 'rx',markevery = 500)
axs[2].set_ylim(-200,0)
axs[2].set_ylabel(r'F', )
axs[2].tick_params(axis='both', which='major', labelsize=12)

axs[3].plot(beta, entropy_thermo,label="Thermofield CCSD",)
axs[3].plot(beta, DHO_entropy_thermo,':',linewidth=3,label="Thermofield CCSD",)
axs[3].plot(beta, entropy_exact, 'rx',label="ED",markevery = 500)
axs[3].set_ylabel(r'S/kb', )
axs[3].tick_params(axis='both', which='major', labelsize=12)
axs[3].set_xlabel(r'$\beta$ eV$^{-1}$')
axs[3].tick_params(axis='both', which='major', labelsize=12)
plt.xlim(0, 1)
plt.show()
breakpoint()
            
plt.plot(beta, np.log10(diagonal_elements_thermo),color='C0')
plt.plot(beta, np.log10(DHO_diagonal_elements_thermo),':',linewidth=3,color='C1')
plt.plot(beta, np.log10(diagonal_elements_exact),'rx',markevery=10)
plt.ylabel(r'$\log_{10}(d^i_i)$', )
plt.xlabel(r'$\beta$ eV$^{-1}$')
plt.xlim(0.001, 1)
plt.ylim(2.5,4.25)
plt.show()

# tnoe_time,tnoe_U,tnoe_Z,tnoe_diag_d_i_j,tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dense_dict)
 

plt.plot(beta,np.log10(tf_dict[(0,0)]), label='Thermofield CCSD', )
plt.plot(beta,np.log10(tnoe_Z),':' ,linewidth=3,label='TNOE', )
plt.plot(beta,np.log10(Z), 'rx', label='ED',markevery = 500)
plt.ylabel(r'$\log(Z)$', )
plt.legend()
plt.show()

# determine accuracy of TNOE
if check := True:
    print(np.abs(np.array(Z)-np.array(tnoe_Z)))
    print(np.abs(np.array(U_alt)-np.array(tnoe_U)))
    print(np.abs(np.array(tnoe_diag_d_i_j)-np.array(diagonal_elements_exact)))
 

plt.plot(beta,th_internal_energy, label='Thermofield', )
plt.plot(beta,tnoe_U, ':',linewidth=3,label='TNOE', )
plt.plot(beta,U_alt, 'rx', label='ED',markevery = 500)
plt.ylim(0,100)
plt.ylabel(r'U', )
plt.legend()
plt.show()

plt.plot(beta, np.log10(diagonal_elements_thermo),color='C0')
plt.plot(beta, np.log10(tnoe_diag_d_i_j),':',linewidth=3,color='C1')
plt.plot(beta, np.log10(diagonal_elements_exact),'rx',markevery=10)
plt.ylabel(r'$\log_{10}(d^i_i)$', )
plt.xlabel(r'$\beta$ eV$^{-1}$')
plt.xlim(0.001, 1)
plt.ylim(2.5,4.25)
plt.legend()
plt.show()

breakpoint()