import numpy as np
import itertools as it
import dense_ops as dp
import displaced_ho_funcs_f3 as dof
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

if density_mat_chk := True:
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
    print(np.abs(E-E_comp))
    breakpoint()