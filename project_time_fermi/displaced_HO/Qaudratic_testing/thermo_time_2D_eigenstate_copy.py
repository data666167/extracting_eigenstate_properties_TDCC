import numpy as np
import dense_ops_2D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18_eig_2d as dof
import matplotlib.pyplot as plt
import pandas as pd
import time as tm

# extract eigenstate density matrix stuff

start = tm.time()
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
t,t_0_t,_,_,dtf,params = dof.solver(h_th,time_tf,0.01,thermofield=True,time_prop=True,init_density=dense_dict,ref_temp=1/5)
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
spectra = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))

# Check spectra for bugs 
plt.plot(freq,np.abs(spectra))
plt.vlines(vals/params[4],-10000,np.max(np.abs(spectra))*1.1,colors='r',linestyles=':')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.xlim(0,10)
plt.ylim(-5000,200000)
plt.show()

# Retrieve time dependent density matrices  
t_i_t = params[0]
t_ij_t = params[1]
t_1_sq = (t_i_t[:, :, None] * t_i_t[:, None, :])
sinh = params[-2][0]
cosh = params[-2][1]
coshcosh = np.outer(cosh,cosh)
sinhsinh = np.outer(sinh,sinh)
sinhcosh = np.outer(sinh,cosh)
sinhsinh_dij =  np.diag(np.diag(sinhsinh))

for i in range(10):
    # integrate for TD-TF density matrix for eigenstate 
    eigidx =i
    eigenvalue = vals[eigidx]/params[4] 

    integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
    integrand_tf_t1 = integrand_T_0[:,np.newaxis] * t_i_t 
    integrand_tf_t2 = integrand_T_0[:,np.newaxis,np.newaxis] * t_ij_t
    integrand_T_2_sq = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_1_sq))
    
    ft_t_0  = np.trapezoid(integrand_T_0,t)   + np.trapezoid(np.conj(integrand_T_0),t)   
    ft_t1 = (np.trapezoid(integrand_tf_t1,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_t1),t,axis=0))
    ft_t2 = (np.trapezoid(integrand_tf_t2,t,axis=0)  +  np.trapezoid(np.conj(integrand_tf_t2),t,axis=0))
    t_T_2 = (np.trapezoid(integrand_T_2_sq,t,axis=0)  + np.trapezoid(np.conj(integrand_T_2_sq),t,axis=0))
    
    t_1 = ft_t1/ft_t_0
    t_2 = ((ft_t2+t_T_2)/ft_t_0) - np.outer(t_1,t_1)

    energy =  params[2][(0,0)] + np.einsum('i,i->',params[2][(0,1)],t_1)+ 0.5*np.einsum('ij,i,j->',params[2][(0,2)],t_1,t_1)+ 0.5*np.einsum('ij,ij->',params[2][(0,2)],t_2)
    
    t_i_a = t_1[:2]
    t_i_b = t_1[2:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = t_2[:2,:2]
    t_ij_bb = t_2[2:,2:]
    t_ij_ab = t_2[:2,2:]
    t_ij_ba = t_2[2:,:2]
    
    d1 = sinh*t_i_b
    d_1 = cosh*t_i_a
    d1_1 = sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij
    d2 = sinhsinh*(t_ij_bb+t_i_bb)
    d_2 = coshcosh*(t_ij_aa+t_i_aa)
    
    print('-------')
    print(eigenvalue)
    print(d1)
    print(d_1)
    print(d2)
    print(d_2)
    print(d1_1)
    print('-------')    
    # eigenstate = vecs[:,eigidx]
    # exact_d1 = np.array([dp.gamma_creat_1(eigenstate,basis_size_per_mode),dp.gamma_creat_2(eigenstate,basis_size_per_mode)])
    # exact_d_1 = np.array([dp.gamma_anhil_1(eigenstate,basis_size_per_mode),dp.gamma_anhil_2(eigenstate,basis_size_per_mode)])
    # exact_d2 = np.array([[dp.gamma_double_creat_1(eigenstate,basis_size_per_mode),dp.gamma_double_creat_12(eigenstate,basis_size_per_mode)],[dp.gamma_double_creat_12(eigenstate,basis_size_per_mode),dp.gamma_double_creat_2(eigenstate,basis_size_per_mode)]])
    # exact_d_2 = np.array([[dp.gamma_double_anhil_1(eigenstate,basis_size_per_mode),dp.gamma_double_anhil_12(eigenstate,basis_size_per_mode)],[dp.gamma_double_anhil_12(eigenstate,basis_size_per_mode),dp.gamma_double_anhil_2(eigenstate,basis_size_per_mode)]])
    # exact_d1_1 = np.array([[dp.gamma_11(eigenstate,basis_size_per_mode),dp.gamma_12(eigenstate,basis_size_per_mode)],[dp.gamma_12(eigenstate,basis_size_per_mode),dp.gamma_22(eigenstate,basis_size_per_mode)]])

    # print('--------')
    # print(eigenvalue)
    # print('d1:',np.abs(d1-exact_d1))
    # print('d_1:',np.abs(d_1-exact_d_1))
    # print('d_2:',np.abs(d_2-exact_d_2))
    # print('d2:',np.abs(d2-exact_d2))
    # print('d1_1:',np.abs(d1_1-exact_d1_1))
    # print(np.abs(energy-eigenvalue))
    # print('_____')

end = tm.time()
print(end-start)
breakpoint()