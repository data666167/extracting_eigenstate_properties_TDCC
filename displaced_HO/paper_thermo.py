import numpy as np
import displaced_ho_funcs as dof
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd
import time as tm

hamiltonian = {}

    
hamiltonian[(0,0)] = 1
hamiltonian[(1,0)] = np.array([.8,.2])  
hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

# Matrix multiplication check 
# Checking that so hiratas equations are the same as mine
# t_ij = np.array([[5+1j, 20+20j],
#                                 [20+20j, 3-4j]],
#                                 dtype=complex)
# t_i = np.array([1+1.1j,2-10j],dtype=complex)


# mine_0 = (hamiltonian[(0,0)]
#                         + np.einsum('i,i->',hamiltonian[(0,1)],t_i)
#                         + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)
#                         + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
# mine_1 = (hamiltonian[(1,0)]+ 
#                         + np.einsum('ij,j->i',hamiltonian[(1,1)],t_i)
#                         + np.einsum('j,ij->i',hamiltonian[(0,1)],t_ij) 
#                         + np.einsum('jk,j,ik->i',hamiltonian[(0,2)],t_i,t_ij))
# mine_2 = (hamiltonian[(2,0)]
#                         + np.einsum('ik,jk->ij',hamiltonian[(1,1)],t_ij) 
#                         + np.einsum('jk,ik->ij',hamiltonian[(1,1)],t_ij) 
#                         + 0.5*np.einsum('kl,kj,il->ij',hamiltonian[(0,2)],t_ij,t_ij)
#                         + 0.5*np.einsum('kl,ki,jl->ij',hamiltonian[(0,2)],t_ij,t_ij))


# hirata_0 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) 
#             + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)
#             + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
# hirata_1 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_i) 
#        + np.einsum('i,iu->u',hamiltonian[(0,1)],t_ij) 
#        + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_i,t_ij))
# hirata_2 = (hamiltonian[(2,0)]+ 
#        + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_ij) 
#        + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_ij) 
#        + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_ij,t_ij) 
#        + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_ij,t_ij))


# breakpoint()

    
data = np.loadtxt("thesis_test_ch_1_h2_HO50_T10.0_j27",skiprows=1).T
tf = 100
start = tm.time()
t,t_0_t,_,_,_,params = dof.solver(hamiltonian,tf,0.01,time_prop= True,thermofield=True)
end = tm.time()
print('TIME:',end-start)
if imaginary_time_prop := False:
    H_thermo =params[2]
    coeffs = params[3]
    t_i = params[0][-1]
    t_ij = params[1][-1]
    energy_check = (H_thermo[(0,0)] + np.einsum('i,i->',H_thermo[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',H_thermo[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',H_thermo[(0,2)],t_ij))
    residual_check_1 = (H_thermo[(1,0)] + np.einsum('ui,i->u',H_thermo[(1,1)],t_i) + np.einsum('i,iu->u',H_thermo[(0,1)],t_ij) + np.einsum('ij,i,ju->u',H_thermo[(0,2)],t_i,t_ij))
    residual_check_2 = (H_thermo[(2,0)] + np.einsum('vi,iu->uv',H_thermo[(1,1)],t_ij) + np.einsum('ui,iv->uv',H_thermo[(1,1)],t_ij) + 0.5*np.einsum('ij,iu,jv->uv',H_thermo[(0,2)],t_ij,t_ij) + 0.5*np.einsum('ij,iv,ju->uv',H_thermo[(0,2)],t_ij,t_ij))
    # energy_check = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
    # residual_check_1 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_i) + np.einsum('i,iu->u',hamiltonian[(0,1)],t_ij) + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_i,t_ij))
    # residual_check_2 = (hamiltonian[(2,0)] + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_ij) + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_ij) + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_ij,t_ij) + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_ij,t_ij))
    print('energy_check:',energy_check,'\n',
          'residual_check_1:',residual_check_1,'\n',
          'residual_check_2', residual_check_2 )
    
    sinh = coeffs[0]
    cosh = coeffs[1]
    sinh2 = np.diag(np.diag(np.outer(sinh,sinh))) 
    sinhcosh = np.outer(sinh,cosh) 
    
    t_bi_aj =np.outer(t_i[2:],t_i[:2])
    t_biaj = t_ij[2:,:2]
    d_ij = sinhcosh*(t_biaj)+sinh2 + sinhcosh*((t_bi_aj))
    print(d_ij)
    
    # sinh = coeffs[0]
    # cosh = coeffs[1]
    
    # sinh2 = np.diag(np.diag(np.outer(sinh,sinh)))
    # cosh2 = np.diag(np.diag(np.outer(cosh,cosh))) 
    # sinhcosh = np.outer(sinh,cosh) 
    
    # t_bi_aj =np.outer(t_i[2:],t_i[:2])
    # t_biaj = t_ij[2:,:2]
    # d_ij = sinhcosh*(t_biaj) + sinhcosh*(t_bi_aj) + sinh2
    
    breakpoint()

acl = np.exp(t_0_t)


eigvals = data[0,:]
# intesities = data[1,:]

# phases = np.outer(eigvals, t)
# signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
# signal = signal_components.sum(axis=0)

# # check acls match  
# plt.plot(t,signal,)
# plt.plot(t,acl,':')
# plt.show()

# # Check ACL error
# plt.plot(t,np.abs(signal-acl)) 
# plt.plot(t,np.abs(signal.real-acl.real))
# plt.plot(t,np.abs(signal.imag-acl.imag))
# plt.show()

# breakpoint()
# check extracted values 
# opt_peaks, guess_peaks = sp.peak_detector(t,acl,peak_height_minimum=.0025,energy_threshold_ratio=0.001)
t_1 = params[0]
t_2 = params[1]
H_thermo =params[2]
coeffs = params[3]

eigidx = [0,1,2,4]
eigvals = data[0,:]
retrieved_energy = []
retrieved_density_mats = []
exact_eigvals = []
for idx in eigidx:
    eigenvalue = eigvals[idx]
    exact_eigvals.append(eigenvalue)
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
    
    energy_check_ft = (H_thermo[(0,0)] + np.einsum('i,i->',H_thermo[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',H_thermo[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',H_thermo[(0,2)],t_ij))
    retrieved_energy.append(energy_check_ft)

    sinh = coeffs[0]
    cosh = coeffs[1]
    
    sinh2 = np.diag(np.diag(np.outer(sinh,sinh)))
    cosh2 = np.diag(np.diag(np.outer(cosh,cosh))) 
    sinhcosh = np.outer(sinh,cosh) 
    
    t_bi_aj =np.outer(t_i[2:],t_i[:2])
    t_biaj = t_ij[2:,:2]
    d_ij = sinhcosh*(t_biaj) + sinhcosh*(t_bi_aj) + sinh2
    print(d_ij)
    
    # t_bi_aj_t =np.outer(t_i[2:],t_i[:2])
    # t_biaj_t = t_ij[2:,:2]
    # d_ij = sinhcosh*(t_biaj_t)+sinh2 + sinhcosh*((t_bi_aj_t))
     
    retrieved_density_mats.append(d_ij)
    breakpoint()

d_0 = np.array([[0.612857131 +0.j, 0.0135463472+0.j],
                [0.0135463472+0.j, 0.0039999171+0.j]])
d_1 = np.array([[ 1.6141737953+0.j, -0.0171677774+0.j],
                [-0.0171677774+0.j,  0.0071562514+0.j]])
d_2 = np.array([[ 2.6154904597+0.j, -0.0478819019+0.j],
                [-0.0478819019+0.j,  0.0103125856+0.j]])
d_4 = np.array([[ 3.6168071241+0.j, -0.0785960264+0.j],
                [-0.0785960264+0.j,  0.0134689199+0.j]])
exact_ds = [d_0,d_1,d_2,d_4]
# check exact density_matrix elements values 
error_d = []
error_energy = []
for idx,val in enumerate(exact_eigvals):
    # breakpoint()
    error_energy.append(np.max(np.abs(exact_eigvals[idx]-retrieved_energy[idx])))
    error_d.append(exact_ds[idx])
    
data = {
    'exact_energies':exact_eigvals,
    'error_energy':error_energy
}

df = pd.DataFrame(data)

df.to_csv(f"ppr_F4_boson_thermo_{tf}.csv", index=False)


breakpoint()

print('PROGRAM COMPLETED') 