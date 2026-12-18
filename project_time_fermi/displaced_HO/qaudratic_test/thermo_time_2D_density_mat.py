import numpy as np
import itertools as it
import dense_ops as dp
import displaced_ho_funcs_f10 as dof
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
hamiltonian_ED[(0,2)] = hamiltonian_ED[(2,0)].conj().copy()
hamiltonian_ED[(0,1)] = hamiltonian_ED[(1,0)].conj().copy()

# basis_size_per_mode = 10
# vals, vecs = exact_diagonalization(hamiltonian_ED,basis_size_per_mode)
# dv =vecs[:,10]

di_j = np.array([[0,0],[0,0]])
dij = np.array([[0,0],[0,0]])
d_ij = np.array([[0,0],[0,0]])
d_i = np.array([0,0])
di = np.array([0,0])
d0 = 1

# di_j = np.array([[0]]) # np.array([[0,0],[0,0]])
# dij =np.array([[0]]) #np.array([[0,0],[0,0]])
# d_ij = np.array([[0]]) #np.array([[0,0],[0,0]])
# d_i = np.array([0]) #np.array([0,0])
# di = np.array([0]) #np.array([0,0])
# d0 = 1
dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

hamiltonian_tf ={}
hamiltonian_tf[(0,0)] = 1
hamiltonian_tf[(1,0)] = np.array([1.8,2.2])  
hamiltonian_tf[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian_tf[(2,0)] = 2*np.array([[.013, .38],
                                [.38, .69]],
                                dtype=complex)
hamiltonian_tf[(0,2)] = hamiltonian_tf[(2,0)].conj().copy()
hamiltonian_tf[(0,1)] = hamiltonian_tf[(1,0)].conj().copy()

h_th = {}
h_th[(0,0)] = np.array([1]) 
h_th[(1,0)] = np.array([0.02])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[.008]]) 
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

t,t_0_t,_,_,dtf,params = dof.solver(hamiltonian_tf,100,0.01,False,True,time_prop=True,init_density=dense_dict,ref_temp=1)
breakpoint()

threshold = 1e-10

# True if at least one entry in the 2x2 block has |value| > threshold
mask = np.any(np.abs(dtf) > threshold, axis=(1, 2))

# Indices of 2x2 matrices you want
idx = np.where(mask)[0]

# The corresponding 2x2 density matrices
dtf_nonzero = dtf[mask]


# # unpack additional thermo issues 
# t_i_t = params[0]
# t_ij_t = params[1]
# thermo_hamiltonian_dict = params[2]
# coeffs = params[3]
# factor = params[4]

# # corrected spectra 
# t_scaled = t/factor 
# freq_scaled = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t_scaled),t_scaled[1]))
# ft_scaled = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))/len(t_scaled)
# exact_eigvals = np.array([0.36083145, 1.35166254, 2.34249362, 2.64758761, 3.33332471,3.6384187 , 4.3241558 , 4.62924979, 4.93434377, 5.31498689])

# plt.xlim(0,4)
# plt.vlines(exact_eigvals,0,np.max(np.abs(ft_scaled)),'r')
# plt.plot(freq_scaled,np.abs(ft_scaled))
# plt.title('corrected scaled spectra')
# plt.show()

# # check scaled spectra with scaled eigenvalues non corrected
# freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
# ft = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))/len(t)
# exact_eigvals_scaled = np.array([0.36083145, 1.35166254, 2.34249362, 2.64758761, 3.33332471,3.6384187 , 4.3241558 , 4.62924979, 4.93434377, 5.31498689])/factor 
# plt.xlim(0,4/factor)
# plt.vlines(exact_eigvals_scaled,0,np.max(np.abs(ft)),'r')
# plt.plot(freq,np.abs(ft))
# plt.show()


# # lets extract density matricies both ways 
# eigenvalue = exact_eigvals_scaled[1]
# integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
# t_1_sq = (t_i_t[:, :, None] * t_i_t[:, None, :])

# integrand_T_1 = (integrand_T_0[:,np.newaxis]*t_i_t)
# integrand_T_2 = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_ij_t))
# integrand_T_2_sq = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_1_sq))

# ft_T_0 = (np.trapezoid(integrand_T_0,t) + np.trapezoid(np.conj(integrand_T_0),t))
# ft_T_1 = (np.trapezoid(integrand_T_1,t,axis=0) + np.trapezoid(np.conj(integrand_T_1),t,axis=0))
# ft_T_2 = (np.trapezoid(integrand_T_2,t,axis=0) + np.trapezoid(np.conj(integrand_T_2),t,axis=0)) 
# t_T_2 = (np.trapezoid(integrand_T_2_sq,t,axis=0) + np.trapezoid(np.conj(integrand_T_2_sq),t,axis=0)) 

# t_i = ft_T_1/ft_T_0
# t_ij = ((ft_T_2+t_T_2)/ft_T_0) - np.outer(t_i,t_i)

# sinh = coeffs[0]
# cosh = coeffs[1]
# sinh2 = np.diag(np.diag(np.outer(sinh,sinh))) 
# sinhcosh = np.outer(sinh,cosh) 
# t_bi_aj_t =np.outer(t_i[:2],t_i[2:])
# t_biaj_t = t_ij[2:,:2]
# d_ij_t = sinhcosh*(t_biaj_t)+sinh2 + sinhcosh*((t_bi_aj_t))
# d_i_th = t_i[:2]*cosh
# di_th = t_i[2:]*sinh

# # dT_dict[0] = 
# integrand_d_ij = (integrand_T_0[:,np.newaxis,np.newaxis]*(dtf))
# d_ij_t_marcel = (1/(2*t[-1]))*(np.trapezoid(integrand_d_ij,t,axis=0) + np.trapezoid(np.conj(integrand_d_ij),t,axis=0))


breakpoint()