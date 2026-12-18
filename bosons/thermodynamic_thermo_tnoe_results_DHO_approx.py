from . import thermodynamic_utils as th
import numpy as np
import matplotlib.pyplot as plt 

two_boson_contribution = 0
if include_two_boson_contribution := True:
    two_boson_contribution = 1

hamiltonian = {}
hamiltonian[(0,0)] = 1
hamiltonian[(1,0)] = np.array([.8,.2])  
hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
hamiltonian[(2,0)] = two_boson_contribution*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)
hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

hamiltonian_thermo = {}
hamiltonian_thermo[(0,0)] = 1
hamiltonian_thermo[(1,0)] = np.array([.8,.2])  
hamiltonian_thermo[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)                                
hamiltonian_thermo[(2,0)] = two_boson_contribution*2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)
hamiltonian_thermo[(0,1)] = hamiltonian_thermo[(1,0)].conj().copy()  
hamiltonian_thermo[(0,2)] = hamiltonian_thermo[(2,0)].conj().copy()

# Exact solution
beta = np.linspace(0.001,100,10000)
Z,U_alt,alpha,dmat,d2mat = th.general_solution(hamiltonian=hamiltonian,beta=beta)
exact_density_dict = {}
exact_density_dict[(0,0)] = Z
exact_density_dict[(1,0)] = alpha
exact_density_dict[(0,1)] = alpha
exact_density_dict[(1,1)] = dmat
exact_density_dict[(2,0)] = d2mat
exact_density_dict[(0,2)] = d2mat

beta_ref = 1/10 

# Exact initial density matrix 
init_exact_dense_dict = {(0,0):Z[0],(1,0):alpha,(0,1):alpha,(1,1):dmat[0],(2,0):d2mat[0],(0,2):d2mat[0]}

thermo_beta,thermo_U,thermo_t_0_t,thermo_t_i_t,thermo_t_ij_t,thermo_coeffs = th.thermal_solver_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=beta_ref,init_d=init_exact_dense_dict)
thermo_density_dict = th.density_mat_comp(thermo_t_0_t,thermo_t_i_t,thermo_t_ij_t,thermo_coeffs)

tnoe_beta,tnoe_U,tnoe_Z,tnoe_diag_d_i_j,tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=beta_ref,init_d=init_exact_dense_dict)

# DHO approximated initial density matrix 
init_dho_dense_dict = th.DHO_density_matrix(hamiltonian_thermo,beta[0])

dho_thermo_beta, dho_thermo_U, dho_thermo_t_0_t, dho_thermo_t_i_t, dho_thermo_t_ij_t, dho_thermo_coeffs = th.thermal_solver_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=beta_ref,init_d=init_dho_dense_dict)
dho_thermo_density_dict = th.density_mat_comp(dho_thermo_t_0_t,dho_thermo_t_i_t,dho_thermo_t_ij_t,dho_thermo_coeffs)

dho_tnoe_beta,dho_tnoe_U,dho_tnoe_Z,dho_tnoe_diag_d_i_j,dho_tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=beta_ref,init_d=init_dho_dense_dict)

# demonstrate that DHO 
if demonstrate_tnoe_thermo_equiv := False: 
    diff = {}
    diff[(0,0)] = np.abs(thermo_density_dict[(0,0)]-tnoe_density_dict[(0,0)])
    diff[(1,0)] = np.abs(thermo_density_dict[(1,0)]-tnoe_density_dict[(1,0)])
    diff[(0,1)] = np.abs(thermo_density_dict[(0,1)]-tnoe_density_dict[(0,1)])
    diff[(1,1)] = np.abs(thermo_density_dict[(1,1)]-tnoe_density_dict[(1,1)])
    diff[(2,0)] = np.abs(thermo_density_dict[(2,0)]-tnoe_density_dict[(2,0)])
    diff[(0,2)] = np.abs(thermo_density_dict[(0,2)]-tnoe_density_dict[(0,2)])

    dho_diff = {}
    dho_diff[(0,0)] = np.abs(dho_thermo_density_dict[(0,0)]-dho_tnoe_density_dict[(0,0)])
    dho_diff[(1,0)] = np.abs(dho_thermo_density_dict[(1,0)]-dho_tnoe_density_dict[(1,0)])
    dho_diff[(0,1)] = np.abs(dho_thermo_density_dict[(0,1)]-dho_tnoe_density_dict[(0,1)])
    dho_diff[(1,1)] = np.abs(dho_thermo_density_dict[(1,1)]-dho_tnoe_density_dict[(1,1)])
    dho_diff[(2,0)] = np.abs(dho_thermo_density_dict[(2,0)]-dho_tnoe_density_dict[(2,0)])
    dho_diff[(0,2)] = np.abs(dho_thermo_density_dict[(0,2)]-dho_tnoe_density_dict[(0,2)])
    

    plt.plot(beta,np.log10(diff[(1,0)]))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$^i$ elements for exact initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(diff[(0,1)]))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$_i$ elements for exact initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(diff[(1,1)].reshape(len(beta),4)))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$^i_j$ elements for exact initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(diff[(2,0)].reshape(len(beta),4)))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$^{{ij}}$ elements for exact initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(diff[(0,2)].reshape(len(beta),4)))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$_{{ij}}$ elements for exact initial density matrix')
    plt.show()


    plt.plot(beta,np.log10(dho_diff[(1,0)]))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$^i$ elements for DHO initial density matrix')
    plt.show()

    plt.plot(beta,np.log10(dho_diff[(0,1)]))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$_i$ elements for DHO initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(dho_diff[(1,1)].reshape(len(beta),4)))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$^i_j$ elements for DHO initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(dho_diff[(2,0)].reshape(len(beta),4)))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$^{{ij}}$ elements for DHO initial density matrix')
    plt.show()
    
    plt.plot(beta,np.log10(dho_diff[(0,2)].reshape(len(beta),4)))
    plt.xlabel("beta")
    plt.title(f'Log Difference between TNOE and THERMOFIELD d$_{{ij}}$ elements for DHO initial density matrix')
    plt.show()


breakpoint()

# demonstrate and asymmetry symmetry between elements 
if demonstrate_asymmetry := False:
    
    asymmetric_diff = {}
    asymmetric_diff[(1,0)] = np.abs(tnoe_density_dict[(1,0)]-tnoe_density_dict[(0,1)])
    asymmetric_diff[(2,0)] = np.abs(tnoe_density_dict[(2,0)]-tnoe_density_dict[(0,2)])

    dho_asymmetric_diff = {}
    dho_asymmetric_diff[(1,0)] = np.abs(dho_tnoe_density_dict[(1,0)]-dho_tnoe_density_dict[(0,1)])
    dho_asymmetric_diff[(2,0)] = np.abs(dho_tnoe_density_dict[(2,0)]-dho_tnoe_density_dict[(0,2)])
    
    exact_d_i = plt.plot(beta, np.log10(asymmetric_diff[(1,0)]), 'r')
    exact_d_i[0].set_label('Exact initial')
    dho_d_i = plt.plot(beta, np.log10(dho_asymmetric_diff[(1,0)]), 'b:')
    dho_d_i[0].set_label('DHO initial')
    plt.title('Log Difference between d$^i$ and d$_i$ elements from TNOE')
    plt.legend()
    plt.xlabel("beta")
    plt.show()

    exact_d_ij = plt.plot(beta, np.log10(asymmetric_diff[(2,0)].reshape(len(beta),4)), 'r')
    exact_d_ij[0].set_label('Exact initial')
    dho_d_ij = plt.plot(beta, np.log10(dho_asymmetric_diff[(2,0)].reshape(len(beta),4)), 'b:')
    dho_d_ij[0].set_label('DHO initial')
    plt.title('Log Difference between d$^{{ij}}$ and d$_{{ij}}$ elements from TNOE')
    plt.legend()
    plt.xlabel("beta")
    plt.show()
    
breakpoint()

if demonstrate_error := True:
    error_thermo = {}
    error_thermo[(0,0)] = np.abs(thermo_density_dict[(0,0)] - exact_density_dict[(0,0)])  
    error_thermo[(1,0)] = np.abs(thermo_density_dict[(1,0)] - exact_density_dict[(1,0)])
    error_thermo[(0,1)] = np.abs(thermo_density_dict[(0,1)] - exact_density_dict[(0,1)])
    error_thermo[(1,1)] = np.abs(thermo_density_dict[(1,1)] - exact_density_dict[(1,1)])
    error_thermo[(2,0)] = np.abs(thermo_density_dict[(2,0)] - exact_density_dict[(2,0)])
    error_thermo[(0,2)] = np.abs(thermo_density_dict[(0,2)] - exact_density_dict[(0,2)])

    error_tnoe = {}
    error_tnoe[(0,0)] = np.abs(tnoe_density_dict[(0,0)] - exact_density_dict[(0,0)])  
    error_tnoe[(1,0)] = np.abs(tnoe_density_dict[(1,0)] - exact_density_dict[(1,0)])
    error_tnoe[(0,1)] = np.abs(tnoe_density_dict[(0,1)] - exact_density_dict[(0,1)])
    error_tnoe[(1,1)] = np.abs(tnoe_density_dict[(1,1)] - exact_density_dict[(1,1)])
    error_tnoe[(2,0)] = np.abs(tnoe_density_dict[(2,0)] - exact_density_dict[(2,0)])
    error_tnoe[(0,2)] = np.abs(tnoe_density_dict[(0,2)] - exact_density_dict[(0,2)])

    error_dho_thermo = {}
    error_dho_thermo[(0,0)] = np.abs(dho_thermo_density_dict[(0,0)] - exact_density_dict[(0,0)])  
    error_dho_thermo[(1,0)] = np.abs(dho_thermo_density_dict[(1,0)] - exact_density_dict[(1,0)])
    error_dho_thermo[(0,1)] = np.abs(dho_thermo_density_dict[(0,1)] - exact_density_dict[(0,1)])
    error_dho_thermo[(1,1)] = np.abs(dho_thermo_density_dict[(1,1)] - exact_density_dict[(1,1)])
    error_dho_thermo[(2,0)] = np.abs(dho_thermo_density_dict[(2,0)] - exact_density_dict[(2,0)])
    error_dho_thermo[(0,2)] = np.abs(dho_thermo_density_dict[(0,2)] - exact_density_dict[(0,2)])

    error_dho_tnoe = {}
    error_dho_tnoe[(0,0)] = np.abs(dho_tnoe_density_dict[(0,0)] - exact_density_dict[(0,0)])  
    error_dho_tnoe[(1,0)] = np.abs(dho_tnoe_density_dict[(1,0)] - exact_density_dict[(1,0)])
    error_dho_tnoe[(0,1)] = np.abs(dho_tnoe_density_dict[(0,1)] - exact_density_dict[(0,1)])
    error_dho_tnoe[(1,1)] = np.abs(dho_tnoe_density_dict[(1,1)] - exact_density_dict[(1,1)])
    error_dho_tnoe[(2,0)] = np.abs(dho_tnoe_density_dict[(2,0)] - exact_density_dict[(2,0)])
    error_dho_tnoe[(0,2)] = np.abs(dho_tnoe_density_dict[(0,2)] - exact_density_dict[(0,2)])
        
    dho_di = plt.plot(beta, np.log10(error_dho_tnoe[(1,0)]), 'r')
    dho_di[0].set_label('DHO initial')
    exact_di = plt.plot(beta, np.log10(error_tnoe[(1,0)]), 'b:')
    exact_di[0].set_label('Exact initial')
    plt.title('Log Error of TNOE d$^i$')
    plt.legend()
    plt.xlabel("beta")
    plt.show()
    
    dho_d_i = plt.plot(beta, np.log10(error_dho_tnoe[(0,1)]), 'r')
    dho_d_i[0].set_label('DHO initial')
    exact_d_i = plt.plot(beta, np.log10(error_tnoe[(0,1)]), 'b:')
    exact_d_i[0].set_label('Exact initial')
    plt.title('Log Error of TNOE d$_i$')
    plt.legend()
    plt.xlabel("beta")
    plt.show()
    
    dho_d_i_j = plt.plot(beta, np.log10(error_dho_tnoe[(1,1)].reshape(len(beta),4)), 'r')
    dho_d_i_j[0].set_label('DHO initial')
    exact_d_i_j = plt.plot(beta, np.log10(error_tnoe[(1,1)].reshape(len(beta),4)), 'b:')
    exact_d_i_j[0].set_label('Exact initial')
    plt.title('Log Error of TNOE d$^i_j$')
    plt.legend()
    plt.xlabel("beta")
    plt.show()
    
    dho_dij = plt.plot(beta, np.log10(error_dho_tnoe[(2,0)].reshape(len(beta),4)), 'r')
    dho_dij[0].set_label('DHO initial')
    exact_dij = plt.plot(beta, np.log10(error_tnoe[(2,0)].reshape(len(beta),4)), 'b:')
    exact_dij[0].set_label('Exact initial')
    plt.title('Log Error of TNOE d$^{{ij}}$')
    plt.legend()
    plt.xlabel("beta")
    plt.show()
    
    dho_d_ij = plt.plot(beta, np.log10(error_dho_tnoe[(0,2)].reshape(len(beta),4)), 'r')
    dho_d_ij[0].set_label('DHO initial')
    exact_d_ij = plt.plot(beta, np.log10(error_tnoe[(0,2)].reshape(len(beta),4)), 'b:')
    exact_d_ij[0].set_label('Exact initial')
    plt.title('Log Error of TNOE d$_{{ij}}$')
    plt.legend()
    plt.xlabel("beta")
    plt.show()
    
    

# DHO test
# dho_dict = th.DHO_density_matrix(hamiltonian_thermo,beta[0])
# tnoe_dho_time,tnoe_dho_U,tnoe_dho_Z,tnoe_dho_diag_d_i_j,tnoe_dho_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dho_dict)
# tnoe_time,tnoe_U,tnoe_Z,tnoe_diag_d_i_j,tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dense_dict)
# breakpoint()

# print('ERROR of BG diagonal hamiltonian thermofield results')
# print('di_j error abs',np.abs(tf_d1_1-dmat))
# print('d_ij error abs',np.abs(tf_d2-d2mat))
# print('Z error abs',np.abs(tf_z-Z))
# print('internal energy',np.abs(np.array(th_internal_energy)-np.array(U_alt)))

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

# plt.plot(beta,np.log10(np.abs(tf_z-Z)/np.abs(Z)))
# plt.plot(beta,np.log10(np.abs(DHO_tf_z-Z)/np.abs(Z)),':')
# plt.show()

# breakpoint()


# diagonal_elements_exact = [np.diag(i) for i in dmat] 
# off_diagonal_elements_exact = [i[~np.eye(i.shape[0],dtype=bool)] for i in dmat]

# diagonal_elements_thermo = [np.diag(i) for i in tf_d1_1] 
# off_diagonal_elements_thermo = [i[~np.eye(i.shape[0],dtype=bool)] for i in tf_d1_1]

# DHO_diagonal_elements_thermo = [np.diag(i) for i in DHO_tf_d1_1] 
# DHO_off_diagonal_elements_thermo = [i[~np.eye(i.shape[0],dtype=bool)] for i in DHO_tf_d1_1]

# entropy_exact = np.log(Z) + U_alt*(beta)  
# entropy_thermo = np.log(tf_z) + th_internal_energy*(beta)
# DHO_entropy_thermo = np.log(DHO_tf_z) + internal_energy_DHO*(beta)

# F_exact = -(1/beta)*np.log(Z)
# F_thermo =  -(1/beta)*np.log(tf_z)
# DHO_F_thermo=  -(1/beta)*np.log(tf_z)
# # Plot as usual


# fig, axs = plt.subplots(4,figsize=(8,10),sharex=True)
# axs[0].plot(beta,np.log10(tf_z), label='Thermofield CCSD', )
# axs[0].plot(beta,np.log10(DHO_tf_z),':' ,linewidth=3,label='Thermofield CCSD DHO initial', )
# axs[0].plot(beta,np.log10(Z), 'rx', label='ED',markevery = 500)
# axs[0].set_ylabel(r'$\log(Z)$', )
# axs[0].tick_params(axis='both', which='major', labelsize=12)

# axs[1].plot(beta,th_internal_energy, label='Thermofield', )
# axs[1].plot(beta,internal_energy_DHO, ':',linewidth=3,label='Thermofield', )
# axs[1].plot(beta,U_alt, 'rx', label='ED',markevery = 500)
# axs[1].set_ylim(0,100)
# axs[1].set_ylabel(r'U', )

# axs[2].plot(beta, F_thermo, )
# axs[2].plot(beta, DHO_F_thermo,':',linewidth=3)
# axs[2].plot(beta, F_exact, 'rx',markevery = 500)
# axs[2].set_ylim(-200,0)
# axs[2].set_ylabel(r'F', )
# axs[2].tick_params(axis='both', which='major', labelsize=12)

# axs[3].plot(beta, entropy_thermo,label="Thermofield CCSD",)
# axs[3].plot(beta, DHO_entropy_thermo,':',linewidth=3,label="Thermofield CCSD",)
# axs[3].plot(beta, entropy_exact, 'rx',label="ED",markevery = 500)
# axs[3].set_ylabel(r'S/kb', )
# axs[3].tick_params(axis='both', which='major', labelsize=12)
# axs[3].set_xlabel(r'$\beta$ eV$^{-1}$')
# axs[3].tick_params(axis='both', which='major', labelsize=12)
# plt.xlim(0, 1)
# plt.show()
# breakpoint()
            
# plt.plot(beta, np.log10(diagonal_elements_thermo),color='C0')
# plt.plot(beta, np.log10(DHO_diagonal_elements_thermo),':',linewidth=3,color='C1')
# plt.plot(beta, np.log10(diagonal_elements_exact),'rx',markevery=10)
# plt.ylabel(r'$\log_{10}(d^i_i)$', )
# plt.xlabel(r'$\beta$ eV$^{-1}$')
# plt.xlim(0.001, 1)
# plt.ylim(2.5,4.25)
# plt.show()

# tnoe_time,tnoe_U,tnoe_Z,tnoe_diag_d_i_j,tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dense_dict) 

# plt.plot(beta,np.log10(tf_z), label='Thermofield CCSD', )
# plt.plot(beta,np.log10(tnoe_Z),':' ,linewidth=3,label='TNOE', )
# plt.plot(beta,np.log10(Z), 'rx', label='ED',markevery = 500)
# plt.ylabel(r'$\log(Z)$', )
# plt.legend()
# plt.show()

# # determine accuracy of TNOE
# if check := False:
#     print(np.abs(np.array(Z)-np.array(tnoe_Z)))
#     print(np.abs(np.array(U_alt)-np.array(tnoe_U)))
#     print(np.abs(np.array(tnoe_diag_d_i_j)-np.array(diagonal_elements_exact)))
 

# plt.plot(beta,th_internal_energy, label='Thermofield', )
# plt.plot(beta,tnoe_U, ':',linewidth=3,label='TNOE', )
# plt.plot(beta,U_alt, 'rx', label='ED',markevery = 500)
# plt.ylim(0,100)
# plt.ylabel(r'U', )
# plt.legend()
# plt.show()

# plt.plot(beta, np.log10(diagonal_elements_thermo),color='C0')
# plt.plot(beta, np.log10(tnoe_diag_d_i_j),':',linewidth=3,color='C1')
# plt.plot(beta, np.log10(diagonal_elements_exact),'rx',markevery=10)
# plt.ylabel(r'$\log_{10}(d^i_i)$', )
# plt.xlabel(r'$\beta$ eV$^{-1}$')
# plt.xlim(0.001, 1)
# plt.ylim(2.5,4.25)
# plt.legend()
# plt.show()

breakpoint()