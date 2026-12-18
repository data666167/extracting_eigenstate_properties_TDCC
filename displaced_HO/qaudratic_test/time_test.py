import numpy as np
import itertools as it
import dense_ops as dp
import displaced_ho_funcs_f9 as dof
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

hamiltonian_ED ={}
hamiltonian_ED[(0,0)] = 1
hamiltonian_ED[(1,0)] = np.array([.8,.2])  
hamiltonian_ED[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian_ED[(2,0)] = np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian_ED[(0,1)] = hamiltonian_ED[(1,0)].conj().copy()  
hamiltonian_ED[(0,2)] = hamiltonian_ED[(2,0)].conj().copy()

vals, vecs = exact_diagonalization(hamiltonian_ED,20)
# you need 50 basis functions to get accurate eigenvector coefficents for creating the exact t-ampltiudes 

d = vecs[:,0]

hamiltonian_tf ={}
hamiltonian_tf[(0,0)] = 1
hamiltonian_tf[(1,0)] = np.array([.8,.2])  
hamiltonian_tf[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian_tf[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian_tf[(0,1)] = hamiltonian_tf[(1,0)].conj().copy()  
hamiltonian_tf[(0,2)] = hamiltonian_tf[(2,0)].conj().copy()


tf = 100


t, t0_t, t_i_t, t_ij_t = dof.solve_tdcc(hamiltonian_tf,tf,0.01,"time_zeroT")

intensites = vecs[0,:]**2
auto_ls = []
for t_t in t:
    auto = np.sum(np.exp(-1j*vals*t_t)*intensites)
    auto_ls.append(auto)

plt.plot(t,auto_ls)
plt.plot(t,np.exp(t0_t),':')
plt.show()
breakpoint()


            
            