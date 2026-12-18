import numpy as np
import itertools as it
import dense_ops_1D as dp
import displaced_ho_funcs_f10 as dof
import matplotlib.pyplot as plt

def hamiltonian_1D(h,HO_basis_size):

    H = np.zeros([HO_basis_size, HO_basis_size], dtype=complex)
    for a_1, b_1 in it.product(range(HO_basis_size),range(HO_basis_size)):
        index = (a_1,b_1)

        if np.sum(h[(1,1)]) != 0:
            # hamiltonian terms associated with H(1, 0)
            if a_1 == b_1 + (1):
                H[index] += h[(1, 0)][0]*np.sqrt(b_1 + 1)
            # hamiltonian terms associated with H(0, 1)
            if a_1 == b_1 + (-1):
                H[index] += h[(0, 1)][0]*np.sqrt(b_1 + 0)            
            # hamiltonian terms associated with H(1, 1), H(0, 0) 
            if a_1 == b_1 + (0):

                H[index] += h[(0,0)][0] 
                H[index] += h[(1, 1)][0,0]*np.sqrt(b_1 + 0) * np.sqrt(b_1 + 0)
        # breakpoint()
        if np.sum(h[(2,0)]) != 0:
            
            # hamiltonian terms associated with H(2, 0)
            if a_1 == b_1 + (2):
                H[index] += h[(2, 0)][0,0]*np.sqrt(b_1 + 1) * np.sqrt(b_1 + 2)
            # hamiltonian terms associated with H(0, 2)
            if a_1 == b_1 + (-2):
                H[index] += h[(0, 2)][0,0]*np.sqrt(b_1 + 0) * np.sqrt(b_1 + -1)
                
    H = H.reshape(HO_basis_size ,HO_basis_size)
    vals,vecs = np.linalg.eigh(H)
    
    return(vals,vecs)

h_ED = {}
h_ED[(0,0)] = np.array([1]) 
h_ED[(1,0)] = np.array([0.02])
h_ED[(1,1)] = np.array([[.3]]) 
h_ED[(2,0)] = np.array([[.008]]) 
h_ED[(0,1)] = np.copy(h_ED[(1,0)]) 
h_ED[(0,2)] = np.copy(h_ED[(2,0)])

basis_size_per_mode = 500
vals,vecs  = hamiltonian_1D(h_ED,basis_size_per_mode)

beta = np.linspace(1/5,1/0.1,15) 
initial_beta = beta[0] 

partition_func = np.array([0.0]) 
d_i = np.array([0.0])
di_j = np.array([[0.0]]) 
dij = np.array([[0.0]]) 
di = np.array([0.0]) 
d_ij = np.array([[0.0]])

for idx,val in enumerate(vals):
    vec = vecs[:,idx]
    thermal_weight = np.exp(-val*initial_beta)
    # print(thermal_weight)
    partition_func[0] += thermal_weight
    di_j[0,0] += thermal_weight*dp.gamma_11(vec,basis_size_per_mode).real
    d_i[0] += thermal_weight*dp.gamma_anhil_1(vec,basis_size_per_mode).real
    di[0] += thermal_weight*dp.gamma_creat_1(vec,basis_size_per_mode).real
    dij[0,0] += thermal_weight*dp.gamma_double_creat_1(vec,basis_size_per_mode).real
    d_ij[0,0] += thermal_weight*dp.gamma_double_anhil_1(vec,basis_size_per_mode).real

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
    di_j_t = 0.0
    for idx,val in enumerate(vals):
        vec = vecs[:,idx]
        thermal_weight = np.exp(-val*i)
        di_j_t += thermal_weight*dp.gamma_11(vec,basis_size_per_mode).real
        
    di_j_norm = di_j_t/partition
    partition_t.append(partition)
    density_mat_t.append(di_j_norm)

h_th = {}
h_th[(0,0)] = np.array([1]) 
h_th[(1,0)] = np.array([0.02])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[.008]]) 
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

t,t_0_t,_,_,dtf,params = dof.solver(h_th,1,0.01,True,True,beta,init_density=dense_dict,ref_temp=1/10)
breakpoint()

plt.plot(beta,np.exp(t_0_t))
plt.plot(beta,partition_t,':')
plt.show()
error_density = np.abs(np.array(dtf).flatten() - np.array(density_mat_t))/np.array(density_mat_t)
error_partition = np.abs(np.array(partition_t)-np.exp(t_0_t))/np.abs(np.array(partition_t))
breakpoint()

