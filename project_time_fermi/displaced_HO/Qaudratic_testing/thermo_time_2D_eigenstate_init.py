import numpy as np
import dense_ops_2D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18_eig_2d_init as dof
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

time_tf =  1000
t,t_0_t,_,_,dtf,params = dof.solver(h_th,time_tf,0.01,thermofield=True,time_prop=True,init_density=dense_dict,ref_temp=1/0.1)
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
spectra = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))

# Check spectra for bugs 
plt.plot(freq,np.abs(spectra))
plt.vlines(vals/params[4],0,np.max(np.abs(spectra))*1.1,colors='r',linestyles=':')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.xlim(0,4)
plt.show()

plt.plot(t,np.exp(t_0_t))
plt.show()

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
sinhsinh_dij_t = []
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
    
    # tf_d1.append(t_i_b*sinh)
    # tf_d_1.append(t_i_a*cosh)
    # tf_d1_1.append(sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij)
    # tf_d2.append(sinhsinh*(t_ij_bb+t_i_bb))
    # tf_d_2.append(coshcosh*(t_ij_aa+t_i_aa))
    
    tf_d1.append(t_i_b)
    tf_d_1.append(t_i_a)
    tf_d1_1.append((t_ij_ba+t_i_ba))
    tf_d2.append((t_ij_bb+t_i_bb))
    tf_d_2.append((t_ij_aa+t_i_aa))
    sinhsinh_dij_t.append(sinhsinh_dij)

tf_d1 = np.array(tf_d1)
tf_d_1 = np.array(tf_d_1)
tf_d2 = np.array(tf_d2)
tf_d_2 = np.array(tf_d_2)
tf_d1_1 = np.array(tf_d1_1)
sinhsinh_dij_t = np.array(sinhsinh_dij_t)

# integrate for TD-TF density matrix for eigenstate 
ls_d1_err = []
ls_d_1_err = []
ls_d2_err = []
ls_d_2_err = []
ls_d1_1_err = []
eigvals = []
for i in range(10):
    eigidx =i
    eigenvalue = vals[eigidx]/params[4] 

    integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
    integrand_tf_d1 = integrand_T_0[:,np.newaxis] * tf_d1 
    integrand_tf_d_1 = integrand_T_0[:,np.newaxis] * tf_d_1
    integrand_tf_d2 = integrand_T_0[:,np.newaxis,np.newaxis] * tf_d2
    integrand_tf_d_2 = integrand_T_0[:,np.newaxis,np.newaxis] * tf_d_2  
    integrand_tf_d1_1 = integrand_T_0[:,np.newaxis,np.newaxis] * tf_d1_1
    integrand_tf_sinhsinh = integrand_T_0[:,np.newaxis,np.newaxis] * sinhsinh_dij_t

    ft_t_0  = np.trapezoid(integrand_T_0,t)   + np.trapezoid(np.conj(integrand_T_0),t)
    ft_d1   =  sinh*(np.trapezoid(integrand_tf_d1,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_d1),t,axis=0))
    ft_d_1  =  cosh*(np.trapezoid(integrand_tf_d_1,t,axis=0)  + np.trapezoid(np.conj(integrand_tf_d_1),t,axis=0))
    ft_d2   =  sinhsinh*(np.trapezoid(integrand_tf_d2,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_d2),t,axis=0))
    ft_d_2  =  coshcosh*(np.trapezoid(integrand_tf_d_2,t,axis=0)  + np.trapezoid(np.conj(integrand_tf_d_2),t,axis=0))
    ft_d1_1 =  np.trapezoid(integrand_tf_d1_1,t,axis=0) + np.trapezoid(np.conj(integrand_tf_d1_1),t,axis=0)
    ft_sinhsinh =  np.trapezoid(integrand_tf_sinhsinh,t,axis=0) + np.trapezoid(np.conj(integrand_tf_sinhsinh),t,axis=0)

    d1 = ft_d1/ft_t_0 
    d_1 = ft_d_1/ft_t_0 
    d2 = ft_d2/ft_t_0 
    d_2 = ft_d_2/ft_t_0 
    d1_1 = (sinhcosh*ft_d1_1+ft_sinhsinh)/ft_t_0 

    # calculate exact spectra 
    eigenstate = vecs[:,eigidx]
    exact_d1 = np.array([dp.gamma_creat_1(eigenstate,basis_size_per_mode),dp.gamma_creat_2(eigenstate,basis_size_per_mode)])
    exact_d_1 = np.array([dp.gamma_anhil_1(eigenstate,basis_size_per_mode),dp.gamma_anhil_2(eigenstate,basis_size_per_mode)])
    exact_d2 = np.array([[dp.gamma_double_creat_1(eigenstate,basis_size_per_mode),dp.gamma_double_creat_12(eigenstate,basis_size_per_mode)],[dp.gamma_double_creat_12(eigenstate,basis_size_per_mode),dp.gamma_double_creat_2(eigenstate,basis_size_per_mode)]])
    exact_d_2 = np.array([[dp.gamma_double_anhil_1(eigenstate,basis_size_per_mode),dp.gamma_double_anhil_12(eigenstate,basis_size_per_mode)],[dp.gamma_double_anhil_12(eigenstate,basis_size_per_mode),dp.gamma_double_anhil_2(eigenstate,basis_size_per_mode)]])
    exact_d1_1 = np.array([[dp.gamma_11(eigenstate,basis_size_per_mode),dp.gamma_12(eigenstate,basis_size_per_mode)],[dp.gamma_12(eigenstate,basis_size_per_mode),dp.gamma_22(eigenstate,basis_size_per_mode)]])

    # compare 

    d1_err = np.abs(d1-exact_d1)/np.abs(exact_d1)
    d_1_err = np.abs(d_1-exact_d_1)/np.abs(exact_d_1)
    d2_err = np.abs(d2-exact_d2)/np.abs(exact_d2)
    d_2_err = np.abs(d_2-exact_d_2)/np.abs(exact_d_2)
    d1_1_err = np.abs(d1_1-exact_d1_1)/np.abs(exact_d1_1)

    print('time',t[-1],"d1_err", d1_err,"d_1_err", d_1_err,"d2_err", d2_err,"d_2_err", d_2_err,"d1_1_err", d1_1_err,)
    
#     ls_d1_err.append(np.max(d1_err))
#     ls_d_1_err.append(np.max(d_1_err))
#     ls_d2_err.append(np.max(d2_err))
#     ls_d_2_err.append(np.max(d_2_err))
#     ls_d1_1_err.append(np.max(d1_1_err))
#     eigvals.append(vals[i])

for i in range(10):
    eigidx = i
    eigenvalue = vals[eigidx]/params[4] 

    integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
    integrand_tf_t1 = integrand_T_0[:,np.newaxis] * t_i_t 
    integrand_tf_t2 = integrand_T_0[:,np.newaxis,np.newaxis] * t_ij_t
    
    ft_t_0  = np.trapezoid(integrand_T_0,t)   + np.trapezoid(np.conj(integrand_T_0),t)
    ft_t1   = (np.trapezoid(integrand_tf_t1,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_t1),t,axis=0))
    ft_t2  =  (np.trapezoid(integrand_tf_t2,t,axis=0)  + np.trapezoid(np.conj(integrand_tf_t2),t,axis=0))
    
    t_1 = ft_t1/ft_t_0
    t_2 = ft_t2/ft_t_0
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
    d_2 = sinhsinh*(t_ij_aa + t_i_aa)
    d2 = coshcosh*(t_i_bb+t_ij_bb)
    d1_1 = sinhcosh*(t_i_ba+t_ij_ba)+sinhsinh_dij
    
    # calculate exact spectra 
    eigenstate = vecs[:,eigidx]
    exact_d1 = np.array([dp.gamma_creat_1(eigenstate,basis_size_per_mode),dp.gamma_creat_2(eigenstate,basis_size_per_mode)])
    exact_d_1 = np.array([dp.gamma_anhil_1(eigenstate,basis_size_per_mode),dp.gamma_anhil_2(eigenstate,basis_size_per_mode)])
    exact_d2 = np.array([[dp.gamma_double_creat_1(eigenstate,basis_size_per_mode),dp.gamma_double_creat_12(eigenstate,basis_size_per_mode)],[dp.gamma_double_creat_12(eigenstate,basis_size_per_mode),dp.gamma_double_creat_2(eigenstate,basis_size_per_mode)]])
    exact_d_2 = np.array([[dp.gamma_double_anhil_1(eigenstate,basis_size_per_mode),dp.gamma_double_anhil_12(eigenstate,basis_size_per_mode)],[dp.gamma_double_anhil_12(eigenstate,basis_size_per_mode),dp.gamma_double_anhil_2(eigenstate,basis_size_per_mode)]])
    exact_d1_1 = np.array([[dp.gamma_11(eigenstate,basis_size_per_mode),dp.gamma_12(eigenstate,basis_size_per_mode)],[dp.gamma_12(eigenstate,basis_size_per_mode),dp.gamma_22(eigenstate,basis_size_per_mode)]])
    
    d1_err = np.abs(d1-exact_d1)/np.abs(exact_d1)
    d_1_err = np.abs(d_1-exact_d_1)/np.abs(exact_d_1)
    d2_err = np.abs(d2-exact_d2)/np.abs(exact_d2)
    d_2_err = np.abs(d_2-exact_d_2)/np.abs(exact_d_2)
    d1_1_err = np.abs(d1_1-exact_d1_1)/np.abs(exact_d1_1)

    energy = (params[2][(0,0)]+ np.einsum('i,i->',params[2][(0,1)],t_1)+ 0.5*np.einsum('ij,i,j->',params[2][(0,2)],t_1,t_1)+ 0.5*np.einsum('ij,ij->',params[2][(0,2)],t_2))
    print('energy_dif:',np.abs(eigenvalue-energy))
    print('time',t[-1],"d1_err", d1_err,"d_1_err", d_1_err,"d2_err", d2_err,"d_2_err", d_2_err,"d1_1_err", d1_1_err,)

breakpoint() 
    
    


data ={'ls_d1_err':ls_d1_err,
'ls_d_1_err':ls_d_1_err,
'ls_d2_err':ls_d2_err,
'ls_d_2_err':ls_d_2_err,
'ls_d1_1_err':ls_d1_1_err,
'eigvals':eigvals}
df = pd.DataFrame(data)
df.to_csv(f"ppr_thermo_boson_{time_tf}.csv", index=False)

breakpoint()