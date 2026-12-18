import numpy as np
import displaced_ho_funcs_f3 as dof
import matplotlib.pyplot as plt
import itertools as it
import dense_ops as dp
import pandas as pd
import textwrap
# import signal_process as sp
import pandas as pd
import time as tm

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

hamiltonian_tf = {}
    
hamiltonian_tf[(0,0)] = 1
hamiltonian_tf[(1,0)] = np.array([.01,.02])  
hamiltonian_tf[(1,1)] = np.array([[.3,.05],
                                [.05,.2]],dtype=complex)
                                
hamiltonian_tf[(2,0)] = 2*np.array([[.01, .008],
                                [.008, .09]],
                                dtype=complex)

hamiltonian_tf[(0,1)] = hamiltonian_tf[(1,0)].conj().copy()  
hamiltonian_tf[(0,2)] = hamiltonian_tf[(2,0)].conj().copy()

tf = 1000
start = tm.time()
t,t_0_t,_,_,dijt,params = dof.solver(hamiltonian_tf,tf,0.01,time_prop= True,thermofield=True)
end = tm.time()
time = end-start
print(time)

hamiltonian = {}
    
hamiltonian[(0,0)] = 1
hamiltonian[(1,0)] = np.array([.01,.02])  
hamiltonian[(1,1)] = np.array([[.3,.05],[.05,.2]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[.01, .008],[.008, .09]],dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

basis_size_per_mode = 20
vals, vecs = exact_diagonalization(hamiltonian,basis_size_per_mode)

d_ = vecs[:,0]
dij_exact =np.array([[dp.gamma_11(d_,basis_size_per_mode),dp.gamma_12(d_,basis_size_per_mode)],[dp.gamma_12(d_,basis_size_per_mode),dp.gamma_22(d_,basis_size_per_mode)]])

# t_1 = params[0]
# t_2 = params[1]

# dij_t = []
# for idx, val in enumerate(t):
#     t_bi_aj_temp = np.outer(t_1[idx][2:],t_1[idx][:2])
#     t_biaj_temp = t_2[idx][2:,:2]
#     dij = sinhcosh*(t_biaj_temp)+sinh2 + sinhcosh*((t_bi_aj_temp))
#     dij_t.append(dij)


# dij_t = np.array(dij_t)

eigenvalue = vals[0]
integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
integrand_dij = (integrand_T_0[:,np.newaxis,np.newaxis]*(dijt))
dij_ft = (1/(t[-1]))*(np.trapezoid(integrand_dij,t,axis=0) + np.trapezoid(np.conj(integrand_dij),t,axis=0)) 

breakpoint()

t_1 = params[0]
t_2 = params[1]

integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
t_1_sq = (t_1[:, :, None] * t_1[:, None, :])

integrand_T_1 = (integrand_T_0[:,np.newaxis]*t_1)
integrand_T_2 = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_2))
integrand_T_2_sq = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_1_sq))

ft_T_0 = (np.trapezoid(integrand_T_0,t) + np.trapezoid(np.conj(integrand_T_0),t))
ft_T_1 = (np.trapezoid(integrand_T_1,t,axis=0) + np.trapezoid(np.conj(integrand_T_1),t,axis=0))
ft_T_2 = (np.trapezoid(integrand_T_2,t,axis=0) + np.trapezoid(np.conj(integrand_T_2),t,axis=0)) 
t_T_2 = (np.trapezoid(integrand_T_2_sq,t,axis=0) + np.trapezoid(np.conj(integrand_T_2_sq),t,axis=0)) 

t_i = ft_T_1/ft_T_0
t_ij = ((ft_T_2+t_T_2)/ft_T_0) - np.outer(t_i,t_i)

coeffs =params[2]
sinh = coeffs[0]
cosh = coeffs[1]

sinh2 = np.diag(np.diag(np.outer(sinh,sinh)))
cosh2 = np.diag(np.diag(np.outer(cosh,cosh))) 
sinhcosh = np.outer(sinh,cosh) 

t_bi_aj =np.outer(t_i[2:],t_i[:2])
t_biaj = t_ij[2:,:2]
dij_extract = sinhcosh*(t_biaj) + sinhcosh*(t_bi_aj) + sinh2
breakpoint()
    


print('PROGRAM COMPLETED') 