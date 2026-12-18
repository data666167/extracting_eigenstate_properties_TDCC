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

def hamiltonian_2D(h,HO_basis_size):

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

h_ED = {}
h_ED[(0,0)] = np.array([0]) 
h_ED[(1,0)] = np.array([0])
h_ED[(1,1)] = np.array([[.3]]) 
h_ED[(2,0)] = np.array([[0]]) 
h_ED[(0,1)] = np.copy(h_ED[(1,0)]) 
h_ED[(0,2)] = np.copy(h_ED[(2,0)])

basis_size_per_mode = 500
vals,vecs  = hamiltonian_1D(h_ED,basis_size_per_mode)

h_th = {}
h_th[(0,0)] = np.array([0]) 
h_th[(1,0)] = np.array([0])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[0]]) 
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

d0 = np.array([1.0]) 
d_i = np.array([0.0])
di_j = np.array([[0.0]]) 
dij = np.array([[0.0]]) 
di = np.array([0.0]) 
d_ij = np.array([[0.0]])
dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

t,t_0_t,_,_,dtf,params = dof.solver(h_th,100,0.01,False,True,time_prop=True,init_density=dense_dict,ref_temp=1/.1)


thermo_ham = params[2]
thermo_ham[(2,0)] *= 0.5
thermo_ham[(0,2)] *= 0.5
basis_size_per_mode = 45
vals2,vecs2  = hamiltonian_2D(thermo_ham,basis_size_per_mode)

intensites = vecs2[0,:]**2
auto_ls = []
for t_t in t:
    auto = np.sum(np.exp(-1j*vals2*t_t)*intensites)
    auto_ls.append(auto)
 
plt.plot(t,np.exp(t_0_t))
plt.plot(t,auto_ls,':')
plt.show()
breakpoint()

