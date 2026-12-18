import numpy as np
import dense_ops_2D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18_d_prop_2d as dof
import matplotlib.pyplot as plt
import pandas as pd

# extract eigenstate density matrix stuff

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

basis_size_per_mode = 40
vals, vecs = diag.exact_diagonalization_2_mode(hamiltonian_ED,basis_size_per_mode)

breakpoint()
d0 = 1
d_i = np.array([0.0,0.0])
di_j = np.array([[0.0,0.0],[0.0,0.0]]) 
dij = np.array([[0.0,0.0],[0.0,0.0]]) 
di = np.array([0.0,0.0]) 
d_ij = np.array([[0.0,0.0],[0.0,0.0]])

dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

h_th ={}
h_th[(0,0)] = 1
h_th[(1,0)] = np.array([.8,.2])  
h_th[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
h_th[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

h_th[(0,1)] = h_th[(1,0)].conj().copy()  
h_th[(0,2)] = h_th[(2,0)].conj().copy()

time_tf =  100
t,t_0_t,_,_,dtf,params = dof.solver(h_th,time_tf,0.01,thermofield=True,time_prop=True,init_density=dense_dict,ref_temp=1/10)
# freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
# spectra = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))

# # Check spectra for bugs 
# plt.plot(freq,np.abs(spectra))
# plt.vlines(vals/params[4],0,np.max(np.abs(spectra))*1.1,colors='r',linestyles=':')
# plt.xlabel('Energy (eV)')
# plt.ylabel('$|C(\omega)|^2$ (arb. units)')
# plt.xlim(0,4)
# plt.show()

# Retrieve time dependent density matrices  
t_i_t = params[0]
t_ij_t = params[1]
sinh = params[3][0]
cosh = params[3][1]
coshcosh = np.outer(cosh,cosh)
sinhsinh = np.outer(sinh,sinh)
sinhcosh = np.outer(sinh,cosh)
sinhsinh_dij =  np.diag(np.diag(sinhsinh))

tf_d1 = [] # upper 
tf_d_1 = [] # lower
tf_d2 = [] # upper
tf_d_2 = [] #lower
tf_d1_1 = []
for idx,t_t in enumerate(t):
    t_i_a = t_i_t[idx][:2]
    t_i_b = t_i_t[idx][2:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = t_ij_t[idx][:2,:2]
    t_ij_bb = t_ij_t[idx][2:,2:]
    t_ij_ab = t_ij_t[idx][:2,2:]
    t_ij_ba = t_ij_t[idx][2:,:2]
        
    tf_d1.append(t_i_b*sinh)
    tf_d_1.append(t_i_a*cosh)
    tf_d1_1.append((sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij))
    tf_d2.append(sinhsin*(t_ij_bb+t_i_bb))
    tf_d_2.append((t_ij_aa+t_i_aa))


    tf_d1.append(t_i_b*sinh)
    tf_d_1.append(t_i_a*cosh)
    tf_d1_1.append(sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij)
    tf_d2.append(sinhsinh*(t_ij_bb+t_i_bb))
    tf_d_2.append(coshcosh*(t_ij_aa+t_i_aa))

tf_d1 = np.array(tf_d1)
tf_d_1 = np.array(tf_d_1)
tf_d2 = np.array(tf_d2)
tf_d_2 = np.array(tf_d_2)
tf_d1_1 = np.array(tf_d1_1)
sinhsinh_dij_t = np.array(sinhsinh_dij_t)

exact_acl = []
for t_i in t:
    # initial wavefunction
    c_0 = vecs[0,:] # eigenbasis
    # time propagate state for HO basis 
    phases = np.exp(-1j*t_i*vals)
    exact_acl.append(np.sum((c_0**2)*phases))
    



plt.plot(t,exact_acl,label='exact_acl')
plt.plot(t,np.exp(t_0_t),':',label='thermo')
plt.legend()
plt.xlabel('time')
plt.ylabel('intensity')
plt.show()

exact_acl =np.array(exact_acl)
plt.plot(t,np.log10(np.abs(np.exp(t_0_t)-exact_acl)))
plt.xlabel('time')
plt.ylabel('log 10 error of ACL')
plt.show()

breakpoint()