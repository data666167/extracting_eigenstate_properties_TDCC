import numpy as np
import itertools as it
import dense_ops as dp
import displaced_ho_funcs_capsule as dof
import matplotlib.pyplot as plt

def exact_diagonalization(h,HO_basis_size):

    H = np.zeros([HO_basis_size, HO_basis_size, HO_basis_size, HO_basis_size], dtype=complex)
    # breakpoint()
    
    for a_1,a_2,b_1,b_2 in it.product(range(HO_basis_size),range(HO_basis_size),range(HO_basis_size),range(HO_basis_size)):
        index = (a_1, a_2, b_1, b_2)
        # print(index)
        if np.sum(h[(1,1)]) != 0:
            if a_1 == b_1 and a_2 == b_2:
                H[index] += h[(0,0)] ##########
            if a_1 == b_1 + (1) and a_2 == b_2 + (0):
                H[index] += h[(1, 0)][0]*np.sqrt(b_1 + 1)
            if a_1 == b_1 + (0) and a_2 == b_2 + (1):
                H[index] += h[(1, 0)][1]*np.sqrt(b_2 + 1)
            # hamiltonian terms associated with H(0, 1)
            if a_1 == b_1 + (-1) and a_2 == b_2 + (0):
                H[index] += h[(0, 1)][0]*np.sqrt(b_1 + 0)
            if a_1 == b_1 + (0) and a_2 == b_2 + (-1):
                H[index] += h[(0, 1)][1]*np.sqrt(b_2 + 0)
            if a_1 == b_1 + (0) and a_2 == b_2 + (0):
                H[index] += 1*h[(1, 1)][0,0]*np.sqrt(b_1 + 0) * np.sqrt(b_1 + 0)
            if a_1 == b_1 + (1) and a_2 == b_2 + (-1):
                H[index] += 1*h[(1, 1)][0,1]*np.sqrt(b_1 + 1) * np.sqrt(b_2 + 0)
            if a_1 == b_1 + (-1) and a_2 == b_2 + (1):
                H[index] += 1*h[(1, 1)][1,0]*np.sqrt(b_1 + 0) * np.sqrt(b_2 + 1)
            if a_1 == b_1 + (0) and a_2 == b_2 + (0):
                H[index] += 1*h[(1, 1)][1,1]*np.sqrt(b_2 + 0) * np.sqrt(b_2 + 0)
        if np.sum(h[(2,0)]) != 0:
            if a_1 == b_1 + (2) and a_2 == b_2 + (0):
                H[index] += h[(2, 0)][0,0]*np.sqrt(b_1 + 1) * np.sqrt(b_1 + 2)
            if a_1 == b_1 + (1) and a_2 == b_2 + (1):
                H[index] += h[(2, 0)][0,1]*np.sqrt(b_1 + 1) * np.sqrt(b_2 + 1)
            if a_1 == b_1 + (1) and a_2 == b_2 + (1):
                H[index] += h[(2, 0)][1,0]*np.sqrt(b_1 + 1) * np.sqrt(b_2 + 1)
            if a_1 == b_1 + (0) and a_2 == b_2 + (2):
                H[index] += h[(2, 0)][1,1]*np.sqrt(b_2 + 1) * np.sqrt(b_2 + 2)
            if a_1 == b_1 + (-2) and a_2 == b_2 + (0):
                H[index] += h[(0, 2)][0,0]*np.sqrt(b_1 + 0) * np.sqrt(b_1 + -1)
            if a_1 == b_1 + (-1) and a_2 == b_2 + (-1):
                H[index] += h[(0, 2)][0,1]*np.sqrt(b_1 + 0) * np.sqrt(b_2 + 0)
            if a_1 == b_1 + (-1) and a_2 == b_2 + (-1):
                H[index] += h[(0, 2)][1,0]*np.sqrt(b_1 + 0) * np.sqrt(b_2 + 0)
            if a_1 == b_1 + (0) and a_2 == b_2 + (-2):
                H[index] += h[(0, 2)][1,1]*np.sqrt(b_2 + 0) * np.sqrt(b_2 + -1)
            
    H = H.reshape(HO_basis_size ** 2,HO_basis_size ** 2)
    vals,vecs = np.linalg.eigh(H)
    
    return(vals,vecs)

hamiltonian ={}
hamiltonian[(0,0)] = 0.01
hamiltonian[(1,0)] = np.array([.01,.02])  
hamiltonian[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[.01, .008],
                                [.008, .02]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

basis_size_per_mode = 40
vals, vecs = exact_diagonalization(hamiltonian,basis_size_per_mode)

if density_mat_chk := False:
    idx = 19
    d = vecs[:,idx]

    di_j_stat = np.array([[dp.gamma_11(d,basis_size_per_mode),dp.gamma_12(d,basis_size_per_mode)],
                    [dp.gamma_12(d,basis_size_per_mode),dp.gamma_22(d,basis_size_per_mode)]])

    d_i_stat = np.array([dp.gamma_anhil_1(d,basis_size_per_mode),dp.gamma_anhil_2(d,basis_size_per_mode)])
    di_stat = np.array([dp.gamma_creat_1(d,basis_size_per_mode),dp.gamma_creat_2(d,basis_size_per_mode)])

    dij_stat = np.array([[dp.gamma_double_creat_1(d,basis_size_per_mode),dp.gamma_double_creat_12(d,basis_size_per_mode)],
                    [dp.gamma_double_creat_12(d,basis_size_per_mode),dp.gamma_double_creat_2(d,basis_size_per_mode)]])

    d_ij_stat = np.array([[dp.gamma_double_anhil_1(d,basis_size_per_mode),dp.gamma_double_anhil_12(d,basis_size_per_mode)],
                    [dp.gamma_double_anhil_12(d,basis_size_per_mode),dp.gamma_double_anhil_2(d,basis_size_per_mode)]])

    E = [hamiltonian[(0,0)] 
        + np.sum(d_ij_stat*hamiltonian[(2,0)])
        + np.sum(dij_stat*hamiltonian[(0,2)])
        + np.sum(di_stat*hamiltonian[(0,1)])
        + np.sum(d_i_stat*hamiltonian[(1,0)]) 
        + np.sum(di_j_stat*hamiltonian[(1,1)])]
    
    E_comp = vals[idx]
    breakpoint()

# Feb/9th/2026 
# I affirm this works and matches theory 

beta = np.linspace(1/0.2,1/0.005,15) 

# beta =  np.linspace(1/0.2,1/0.005,10) 
# d0 np.float64(2.080 168 420 634 527) 20 basis 
# d0 np.float64(2.080 168 821 800 065) 40 basis functions 
# d0 np.float64(2.080 168 821 800 1937) 50 basis functions
# at 20 basis functions incorrect density matrix at 40 basis function correct density matrix 
# finally i flipped the initial off i diangonal t_2 ampltiudes to do this.
# error in parttiion function dropped at 40 basis frunctions from 10^-7 to 10^-11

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

hamiltonian_2 ={}
hamiltonian_2[(0,0)] = 0.01
hamiltonian_2[(1,0)] = np.array([.01,.02])  
hamiltonian_2[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)            
hamiltonian_2[(2,0)] = 2*np.array([[.01, .008],
                                [.008, .02]],
                                dtype=complex)
hamiltonian_2[(0,1)] = hamiltonian_2[(1,0)].conj().copy()  
hamiltonian_2[(0,2)] = hamiltonian_2[(2,0)].conj().copy()

t,t_0_t,_,_,dtf,params = dof.solver(hamiltonian_2,1,0.01,True,True,beta,temp_var=dense_dict)

breakpoint()
plt.plot(beta,np.exp(t_0_t))
plt.plot(beta,partition_t,':')
plt.show()

error_partition = np.abs(np.array(partition_t)-np.exp(t_0_t))
breakpoint()

