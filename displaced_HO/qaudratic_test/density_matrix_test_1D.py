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

vals,vecs  = hamiltonian_1D(h_ED,50)
vals_100,vecs_100  = hamiltonian_1D(h_ED,100)
vals_200,vecs_200  = hamiltonian_1D(h_ED,200)

idx = 19
d = vecs_200[:,idx]

di_j_stat = dp.gamma_11(d,200) 
d_i_stat = dp.gamma_anhil_1(d,200)
di_stat = dp.gamma_creat_1(d,200)
dij_stat = dp.gamma_double_creat_1(d,200)
d_ij_stat = dp.gamma_double_anhil_1(d,200)
                
E = [h_ED[(0,0)] 
    + np.sum(d_ij_stat*h_ED[(2,0)])
    + np.sum(dij_stat*h_ED[(0,2)])
    + np.sum(di_stat*h_ED[(0,1)])
    + np.sum(d_i_stat*h_ED[(1,0)]) 
    + np.sum(di_j_stat*h_ED[(1,1)])]

E_comp = vals[idx]
print(np.abs(E-E_comp))


breakpoint()