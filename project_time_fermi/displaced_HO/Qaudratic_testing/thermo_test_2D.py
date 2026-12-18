import numpy as np
import dense_ops_2D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18 as dof
import matplotlib.pyplot as plt

hamiltonian_ED ={}
hamiltonian_ED[(0,0)] = 0.01
hamiltonian_ED[(1,0)] = np.array([.01,.02])  
hamiltonian_ED[(1,1)] = np.array([[.3,0.05],[0.05,.2]],dtype=complex)
                                
hamiltonian_ED[(2,0)] = np.array([[.01, .008],[.008, .02]],dtype=complex)

hamiltonian_ED[(0,1)] = hamiltonian_ED[(1,0)].conj().copy()  
hamiltonian_ED[(0,2)] = hamiltonian_ED[(2,0)].conj().copy()

basis_size_per_mode = 40
vals, vecs = diag.exact_diagonalization_2_mode(hamiltonian_ED,basis_size_per_mode)

beta = np.linspace(1/0.2,1/0.02,15)
initial_beta = beta[0] 

di =np.zeros(2)
d_i = np.zeros(2)
di_j = np.zeros((2,2)) 
dij = np.zeros((2,2))
d_ij = np.zeros((2,2))
partition_func = 0

for idx,val in enumerate(vals):
    vec = vecs[:,idx]
    thermal_weight = np.exp(-val*initial_beta)
    partition_func += thermal_weight
    di_j += thermal_weight*np.array([[dp.gamma_11(vec,basis_size_per_mode),dp.gamma_12(vec,basis_size_per_mode)],
                    [dp.gamma_12(vec,basis_size_per_mode),dp.gamma_22(vec,basis_size_per_mode)]]).real

    d_i += thermal_weight*np.array([dp.gamma_anhil_1(vec,basis_size_per_mode),dp.gamma_anhil_2(vec,basis_size_per_mode)]).real
    di += thermal_weight*np.array([dp.gamma_creat_1(vec,basis_size_per_mode),dp.gamma_creat_2(vec,basis_size_per_mode)]).real

    dij += thermal_weight*np.array([[dp.gamma_double_creat_1(vec,basis_size_per_mode),dp.gamma_double_creat_12(vec,basis_size_per_mode)],
                    [dp.gamma_double_creat_12(vec,basis_size_per_mode),dp.gamma_double_creat_2(vec,basis_size_per_mode)]]).real

    d_ij += thermal_weight*np.array([[dp.gamma_double_anhil_1(vec,basis_size_per_mode),dp.gamma_double_anhil_12(vec,basis_size_per_mode)],
                    [dp.gamma_double_anhil_12(vec,basis_size_per_mode),dp.gamma_double_anhil_2(vec,basis_size_per_mode)]]).real

di /= partition_func
di_j /= partition_func
d_i /= partition_func
dij /= partition_func
d_ij /= partition_func
d0 = partition_func

dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

partition_t = []
density_mat_t = []
for i in beta:
    partition = np.sum(np.exp(-vals*i))
    di_j_t = np.zeros((2,2))
    for idx,val in enumerate(vals):
        vec = vecs[:,idx]
        thermal_weight = np.exp(-val*i)
        di_j_t += thermal_weight*np.array([[dp.gamma_11(vec,basis_size_per_mode),dp.gamma_12(vec,basis_size_per_mode)],
                        [dp.gamma_12(vec,basis_size_per_mode),dp.gamma_22(vec,basis_size_per_mode)]]).real
        
    di_j_norm = di_j_t/partition
    partition_t.append(partition)
    density_mat_t.append(di_j_norm)


hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 0.01
hamiltonian_TH[(1,0)] = np.array([.01,.02])  
hamiltonian_TH[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)            
hamiltonian_TH[(2,0)] = 2*np.array([[.01, .008],
                                [.008, .02]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()

t,t_0_t,_,_,dtf,params = dof.solver(hamiltonian_TH,1,0.01,True,True,beta,init_density=dense_dict,ref_temp=1/10)

breakpoint()

error_partition = np.abs(np.array(partition_t)-np.exp(t_0_t))

dij_TH = dtf.reshape(len(t), 4).real

dij_ED = np.array(density_mat_t)
dij_ED = dij_ED.reshape(len(t),4)

np.save("th_dij_2D.npy", dtf)      
np.save("th_t_0_t_2D.npy",t_0_t)
np.save("exact_dij_2D.npy", dij_ED)      
np.save("exact_partition_2D.npy", partition_t)

dij_error = np.abs(dij_TH-dij_ED)

plt.plot(beta,np.exp(t_0_t),label='TFCC')
plt.plot(beta,partition_t,':',label='ED')
plt.xlabel('beta')
plt.ylabel('partition function')
plt.legend()
plt.show()

plt.plot(t,dij_TH,'b',label='TFCC')
plt.plot(t,dij_ED,'rx',label='ED')
plt.xlabel('beta')
plt.ylabel(r'$d^i_j$ element')
plt.show()
# plt.legend()

plt.plot(t,np.log10(dij_error))
plt.ylabel(r'log absolute error $d^i_j$ element')
plt.xlabel('beta')
plt.show()

plt.plot(t,np.log10(error_partition))
plt.ylabel(r'log absolute error partition function')
plt.xlabel('beta')
plt.show()
breakpoint()