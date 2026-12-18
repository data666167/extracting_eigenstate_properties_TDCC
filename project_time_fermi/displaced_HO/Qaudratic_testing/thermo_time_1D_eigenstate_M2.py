import numpy as np
import dense_ops_1D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18_eig as dof
import matplotlib.pyplot as plt

# extract eigenstate density matrix stuff

h_ED = {}
h_ED[(0,0)] = np.array([1]) 
h_ED[(1,0)] = np.array([0.02])
h_ED[(1,1)] = np.array([[.3]]) 
h_ED[(2,0)] = np.array([[.008]]) 
h_ED[(0,1)] = np.copy(h_ED[(1,0)]) 
h_ED[(0,2)] = np.copy(h_ED[(2,0)])

basis_size_per_mode = 500
vals,vecs  = diag.exact_diagonalization_1_mode(h_ED,basis_size_per_mode)
breakpoint()
d0 = 1
d_i = np.array([0.0])
di_j = np.array([[0.0]]) 
dij = np.array([[0.0]]) 
di = np.array([0.0]) 
d_ij = np.array([[0.0]])

dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

h_th = {}
h_th[(0,0)] = np.array([1]) 
h_th[(1,0)] = np.array([0.02])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[.008]])
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

t,t_0_t,_,_,dtf,params = dof.solver(h_th,10000,0.01,thermofield=True,time_prop=True,init_density=dense_dict,ref_temp=1/10)
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
spectra = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))

# Check spectra for bugs 
plt.plot(freq,np.abs(spectra))
plt.vlines(vals/params[4],0,np.max(np.abs(spectra))*1.1,colors='r',linestyles=':')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
# plt.xlim(0,4)
plt.show()

# Retrieve time dependent density matrices  
t_i_t = params[0]
t_ij_t = params[1]
t_1_sq = (t_i_t[:, :, None] * t_i_t[:, None, :])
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
    t_i_a = t_i_t[idx][:1]
    t_i_b = t_i_t[idx][1:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = t_ij_t[idx][:1,:1]
    t_ij_bb = t_ij_t[idx][1:,1:]
    t_ij_ab = t_ij_t[idx][:1,1:]
    t_ij_ba = t_ij_t[idx][1:,:1]
    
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

for i in range(10):
    # integrate for TD-TF density matrix for eigenstate 
    eigidx =i
    eigenvalue = vals[eigidx]/params[4] 

    integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
    # integrand_tf_d1 = integrand_T_0[:,np.newaxis] * tf_d1 
    # integrand_tf_d_1 = integrand_T_0[:,np.newaxis] * tf_d_1
    # integrand_tf_d2 = integrand_T_0[:,np.newaxis,np.newaxis] * tf_d2
    # integrand_tf_d_2 = integrand_T_0[:,np.newaxis,np.newaxis] * tf_d_2  
    # integrand_tf_d1_1 = integrand_T_0[:,np.newaxis,np.newaxis] * tf_d1_1

    integrand_tf_t1 = integrand_T_0[:,np.newaxis] * t_i_t 
    integrand_tf_t2 = integrand_T_0[:,np.newaxis,np.newaxis] * t_ij_t
    integrand_T_2_sq = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_1_sq))

    ft_t_0  = np.trapezoid(integrand_T_0,t)   + np.trapezoid(np.conj(integrand_T_0),t)
    ft_t1   = (np.trapezoid(integrand_tf_t1,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_t1),t,axis=0))
    ft_t2  =  (np.trapezoid(integrand_tf_t2,t,axis=0)  + np.trapezoid(np.conj(integrand_tf_t2),t,axis=0))
    t_T_2 = (np.trapezoid(integrand_T_2_sq,t,axis=0) + np.trapezoid(np.conj(integrand_T_2_sq),t,axis=0)) 
    
    t_1 = ft_t1/ft_t_0
    t_2 = ((ft_t2+t_T_2)/ft_t_0) - np.outer(t_1,t_1)
    

    energy =  params[2][(0,0)] + np.einsum('i,i->',params[2][(0,1)],t_1)+ 0.5*np.einsum('ij,i,j->',params[2][(0,2)],t_1,t_1)+ 0.5*np.einsum('ij,ij->',params[2][(0,2)],t_2)
    print(np.abs(energy-eigenvalue))
breakpoint()

ft_t_0  = np.trapezoid(integrand_T_0,t)   + np.trapezoid(np.conj(integrand_T_0),t)
ft_d1   =  np.trapezoid(integrand_tf_d1,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_d1),t,axis=0)
ft_d_1  =  np.trapezoid(integrand_tf_d_1,t,axis=0)  + np.trapezoid(np.conj(integrand_tf_d_1),t,axis=0)
ft_d2   =  np.trapezoid(integrand_tf_d2,t,axis=0)   + np.trapezoid(np.conj(integrand_tf_d2),t,axis=0)
ft_d_2  =  np.trapezoid(integrand_tf_d_2,t,axis=0)  + np.trapezoid(np.conj(integrand_tf_d_2),t,axis=0)
ft_d1_1 =  np.trapezoid(integrand_tf_d1_1,t,axis=0) + np.trapezoid(np.conj(integrand_tf_d1_1),t,axis=0)

d1 = ft_d1/ft_t_0 
d_1 = ft_d_1/ft_t_0 
d2 = ft_d2/ft_t_0 
d_2 = ft_d_2/ft_t_0 
d1_1 = ft_d1_1/ft_t_0 

# calculate exact spectra 
eigenstate = vecs[:,eigidx]
exact_d1 = dp.gamma_creat_1(eigenstate,basis_size_per_mode)
exact_d_1 = dp.gamma_anhil_1(eigenstate,basis_size_per_mode)
exact_d2 = dp.gamma_double_creat_1(eigenstate,basis_size_per_mode)
exact_d_2 = dp.gamma_double_anhil_1(eigenstate,basis_size_per_mode)
exact_d1_1 = dp.gamma_11(eigenstate,basis_size_per_mode)

# compare 
d1_err = np.abs(d1-exact_d1)/np.abs(exact_d1)
d_1_err = np.abs(d_1-exact_d_1)/np.abs(exact_d_1)
d2_err = np.abs(d2-exact_d2)/np.abs(exact_d2)
d_2_err = np.abs(d_2-exact_d_2)/np.abs(exact_d_2)
d1_1_err = np.abs(d1_1-exact_d1_1)/np.abs(exact_d1_1)

print('time',t[-1],"d1_err", d1_err,"d_1_err", d_1_err,"d2_err", d2_err,"d_2_err", d_2_err,"d1_1_err", d1_1_err,)

breakpoint()