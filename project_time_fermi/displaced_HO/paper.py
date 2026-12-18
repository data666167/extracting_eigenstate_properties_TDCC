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
tf = 10000
start = tm.time()
t,t_0_t,_,_,_,params = dof.solver(hamiltonian,tf,0.01)
end = tm.time()
print('TIME:',end-start)
if imaginary_time_prop := False:
    t_i = params[0][-1]
    t_ij = params[1][-1]
    energy_check = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
    residual_check_1 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_i) + np.einsum('i,iu->u',hamiltonian[(0,1)],t_ij) + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_i,t_ij))
    residual_check_2 = (hamiltonian[(2,0)] + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_ij) + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_ij) + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_ij,t_ij) + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_ij,t_ij))
    print('energy_check:',energy_check,'\n',
          'residual_check_1:',residual_check_1,'\n',
          'residual_check_2', residual_check_2 )
    breakpoint()
acl = np.exp(t_0_t)
eigvals = data[0,:]

breakpoint()
shit = [eigvals[0],eigvals[1],eigvals[2],eigvals[4],eigvals[5]]
freqs = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
spectra = np.abs(np.fft.fftshift(np.fft.fft(acl)))
plt.plot(freqs,spectra)
plt.vlines(eigvals,ymin=-50000,ymax=1.1*np.max(spectra),colors='r',linestyles=':')
plt.xlim(0,3.5)
plt.ylabel(r'$|C(\omega)|^2$ (arb. units)')
plt.xlabel('Energy (eV)')
plt.show()
breakpoint()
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
opt_peaks, guess_peaks = sp.peak_detector(t,acl,peak_height_minimum=.0025,energy_threshold_ratio=0.001)
breakpoint()
t_1 = params[0]
t_2 = params[1]

eigidx = [0,1,2,4]
eigvals = data[0,:]
retrieved_energy = []
retrieved_t_1 = []
retrieved_t_2 = []
exact_eigvals = []
for index,idx in enumerate(eigidx):
    eigenvalue = opt_peaks[index]
    exact_eigvals.append(eigvals[idx])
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
    energy_check_ft = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
    retrieved_energy.append(energy_check_ft)
    retrieved_t_1.append(t_i)
    retrieved_t_2.append(t_ij)
# breakpoint()

# check exact extracted values 
C_dict_0 = {}
# evalgs = 0.36083223631807404 # idx 0 
C_dict_0[(0, 0)] = 0.7335703687708123 
C_dict_0[(1, 0)] = -0.5781814916100689/C_dict_0[(0, 0)] 
C_dict_0[(0, 1)] = -0.03855188493427708/C_dict_0[(0, 0)] 
C_dict_0[(1, 1)] = -0.004836429155275198/C_dict_0[(0,0)] 
C_dict_0[(0, 2)] = -0.018424659663826677/C_dict_0[(0,0)] 
C_dict_0[(2, 0)] = 0.31815303274256157/C_dict_0[(0,0)]
t_1_exact_0 =np.array([C_dict_0[(1,0)],C_dict_0[(0,1)]])
t_2_exact_0 = np.array([[np.sqrt(2)*(C_dict_0[(2,0)]),C_dict_0[(1,1)]],[C_dict_0[(1,1)],np.sqrt(2)*(C_dict_0[(0,2)])]]) - np.outer(t_1_exact_0,t_1_exact_0)
energy_check_0 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_0) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_0,t_1_exact_0)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_0))
residual_check_1_0 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_1_exact_0) + np.einsum('i,iu->u',hamiltonian[(0,1)],t_2_exact_0) + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_1_exact_0,t_2_exact_0))
residual_check_2_0= (hamiltonian[(2,0)] + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_2_exact_0) + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_2_exact_0) + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_2_exact_0,t_2_exact_0) + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_2_exact_0,t_2_exact_0))

C_dict_1 = {}
# 1.3516629050135012 # idx 1 
C_dict_1[(0, 0)] = -0.5718573613019313
C_dict_1[(1, 0)] = -0.28162747723299836/C_dict_1[(0, 0)] 
C_dict_1[(0, 1)] = 0.05432998624166496/C_dict_1[(0, 0)]
C_dict_1[(1, 1)] = 0.023123752614380155/C_dict_1[(0, 0)] 
C_dict_1[(0, 2)] = 0.012558707207194764/C_dict_1[(0, 0)] 
C_dict_1[(2, 0)] = 0.5682955057426333/C_dict_1[(0, 0)]
t_1_exact_1 =np.array([C_dict_1[(1,0)],C_dict_1[(0,1)]])
t_2_exact_1 = np.array([[((2/np.sqrt(2))*C_dict_1[(2,0)]),C_dict_1[(1,1)]],[C_dict_1[(1,1)],((2/np.sqrt(2))*C_dict_1[(0,2)])]]) - np.outer(t_1_exact_1,t_1_exact_1)
energy_check_1 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_1) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_1,t_1_exact_1)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_1))
residual_check_1_1 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_1_exact_1) + np.einsum('i,iu->u',hamiltonian[(0,1)],t_2_exact_1) + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_1_exact_1,t_2_exact_1))
residual_check_2_1 = (hamiltonian[(2,0)] + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_2_exact_1) + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_2_exact_1) + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_2_exact_1,t_2_exact_1) + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_2_exact_1,t_2_exact_1))

C_dict_2 ={}
# 2.342493915514934  # idx 2
C_dict_2[(0, 0)]= 0.3177254791009629
C_dict_2[(1, 0)]= 0.5569608835689838 /C_dict_2[(0, 0)]
C_dict_2[(0, 1)]= -0.04346167502378134/C_dict_2[(0, 0)]
C_dict_2[(1, 1)]= -0.05770653206112978 /C_dict_2[(0, 0)]
C_dict_2[(0, 2)]= -0.005187552364013682 /C_dict_2[(0, 0)]
C_dict_2[(2, 0)]= -0.031015751984568178/C_dict_2[(0, 0)]
t_1_exact_2 =np.array([C_dict_2[(1,0)],C_dict_2[(0,1)]])
t_2_exact_2 = np.array([[((2/np.sqrt(2))*C_dict_2[(2,0)]),C_dict_2[(1,1)]],[C_dict_2[(1,1)],((2/np.sqrt(2))*C_dict_2[(0,2)])]]) - np.outer(t_1_exact_2,t_1_exact_2)
energy_check_2 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_2) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_2,t_1_exact_2)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_2))
residual_check_1_2 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_1_exact_2) + np.einsum('i,iu->u',hamiltonian[(0,1)],t_2_exact_2) + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_1_exact_2,t_2_exact_2))
residual_check_2_2 = (hamiltonian[(2,0)] + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_2_exact_2) + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_2_exact_2) + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_2_exact_2,t_2_exact_2) + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_ij,t_ij))

C_dict_4 = {}
# 3.333326330864198 # idx 4
C_dict_4[(0, 0)] = 0.14525254760982326
C_dict_4[(1, 0)] = 0.4349174741410483 /C_dict_4[(0, 0)]
C_dict_4[(0, 1)] = -0.025845711454162257 /C_dict_4[(0, 0)]
C_dict_4[(1, 1)] = -0.061755990961566955 /C_dict_4[(0, 0)]
C_dict_4[(0, 2)] = -0.001209867616689047 /C_dict_4[(0, 0)]
C_dict_4[(2, 0)] = 0.4378031612095525/C_dict_4[(0, 0)]
t_1_exact_4 =np.array([C_dict_4[(1,0)],C_dict_4[(0,1)]])
t_2_exact_4 = np.array([[((2/np.sqrt(2))*C_dict_4[(2,0)]),C_dict_4[(1,1)]],[C_dict_4[(1,1)],((2/np.sqrt(2))*C_dict_4[(0,2)])]]) - np.outer(t_1_exact_4,t_1_exact_4)
energy_check_4 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_4) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_4,t_1_exact_4)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_4))
residual_check_1_4 = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_1_exact_4) + np.einsum('i,iu->u',hamiltonian[(0,1)],t_2_exact_4) + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_1_exact_4,t_2_exact_4))
residual_check_2_4 = (hamiltonian[(2,0)] + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_2_exact_4) + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_2_exact_4) + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_2_exact_4,t_2_exact_4) + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_ij,t_ij))

exact_t_1s = [t_1_exact_0,t_1_exact_1,t_1_exact_2,t_1_exact_4]
exact_t_2s = [t_2_exact_0,t_2_exact_1,t_2_exact_2,t_2_exact_4]

error_t_1  = []
error_t_2 = []
error_energy = []
for idx,val in enumerate(exact_t_1s):
    # breakpoint()
    error_t_1.append(np.max(np.abs(exact_t_1s[idx]-retrieved_t_1[idx])))
    error_t_2.append(np.max(np.abs(exact_t_2s[idx]-retrieved_t_2[idx])))
    error_energy.append(np.max(np.abs(exact_eigvals[idx]-retrieved_energy[idx])))
    
data = {
    'exact_energies':exact_eigvals,
    'opt_energy':opt_peaks,
    't_1_error':error_t_1,
    't_2_d_error':error_t_2,
    'error_energy':error_energy
}

df = pd.DataFrame(data)

df.to_csv(f"ppr_M23_boson_{tf}.csv", index=False)


breakpoint()


# exact_energy_check_1 = (hamiltonian[(0,0)] 
#                         + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_1) 
#                         + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_1,t_1_exact_1)
#                         + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_1))

# exact_energy_check_2 = (hamiltonian[(0,0)] 
#                         + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_2) 
#                         + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_2,t_1_exact_2)
#                         + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_2))

# exact_energy_check_4 = (hamiltonian[(0,0)] 
#                         + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_4) 
#                         + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_4,t_1_exact_4)
#                         + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_4))
# breakpoint()

# data = {'opt_eigenvalues': opt_peaks,'guess_peaks':guess_peaks}
# df = pd.DataFrame(data)
# df.to_csv(f"ppr_boson_{tf}.csv", index=False)
print('PROGRAM COMPLETED') 