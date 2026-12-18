import numpy as np
import displaced_ho_funcs as dof
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd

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


breakpoint()

    
data = np.loadtxt("thesis_test_ch_1_h2_HO50_T10.0_j27",skiprows=1).T
tf = 100
t,t_0_t,_,_,_,params = dof.solver(hamiltonian,tf,0.01)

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
intesities = data[1,:]

phases = np.outer(eigvals, t)
signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
signal = signal_components.sum(axis=0)


# plt.plot(t,acl)
# check acls match  
plt.plot(t,signal,)
plt.plot(t,acl,':')
plt.show()
breakpoint()
# Check ACL error
plt.plot(t,np.abs(signal-acl)) 
plt.plot(t,np.abs(signal.real-acl.real))
plt.plot(t,np.abs(signal.imag-acl.imag))
plt.show()

breakpoint()
opt_peaks, guess_peaks = sp.peak_detector(t,acl,peak_height_minimum=.0025,energy_threshold_ratio=0.001)

eigvals = data[0,:]
eigenvalue = eigvals[1]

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
t_ij = ((ft_T_2+t_T_2)/ft_T_0) #- 0.5*np.outer(t_i,t_i)
energy_check_ft = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))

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
breakpoint()


exact_energy_check_1 = (hamiltonian[(0,0)] 
                        + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_1) 
                        + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_1,t_1_exact_1)
                        + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_1))

exact_energy_check_2 = (hamiltonian[(0,0)] 
                        + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_2) 
                        + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_2,t_1_exact_2)
                        + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_2))

exact_energy_check_4 = (hamiltonian[(0,0)] 
                        + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_4) 
                        + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_4,t_1_exact_4)
                        + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_4))
breakpoint()


# t_ij += 0.5*np.outer(t_i,t_i)
# {0: np.complex128(0.9303655367788457
#  1: np.complex128(-0.025843487132745757+0j), 
#  2: np.complex128(-0.32842627599148455+0j)}

# np.complex128(0.0007852378368745557+0j), 1: np.complex128(0.04708809561791085+0j), 2: np.complex128(0.9972242276807753+0
h_0 = hamiltonian[(0,0)]
h_0_i = hamiltonian[(0,1)]
h_i_0 = hamiltonian[(1,0)]
h_i_j = hamiltonian[(1,1)]
h_ij_0 = hamiltonian[(2,0)]
h_0_ij = hamiltonian[(0,2)]

C_dict = {}
# C_dict[(0, 0)]=  -0.02691387659153846 
# C_dict[(1, 0)]=  -0.3994799260374482/C_dict[(0,0)] 
# C_dict[(0, 1)]=  -0.08082483121684743/C_dict[(0,0)] 
# C_dict[(1, 1)]=  0.4497162800210603/C_dict[(0,0)]
# C_dict[(0, 2)]=  0.15556349029480485/C_dict[(0,0)] 
# C_dict[(2, 0)]=  -0.0030557376591811734/C_dict[(0,0)]

# We can retrieve exact eigenvalues from the eigenvalue expression 
# ground state eigenvector components work correct eigenvalue j22 file
# ground state 
# C_dict[(0, 0)]= (0.5224444822272182) 
# C_dict[(1, 0)]= (0.01054213261519423)/C_dict[(0,0)] 
# C_dict[(0, 1)]= (-0.5814416733165165)/C_dict[(0,0)] 
# C_dict[(1, 1)]= (-0.15460865714818275)/C_dict[(0,0)] 
# C_dict[(0, 2)]= (0.36477528441267965) /C_dict[(0,0)]
# C_dict[(2, 0)]= (-0.16167225414442593)/C_dict[(0,0)]

# state j22 energy 4.42087899 
C_dict[(0, 0)] = 0.21923910495571394 
C_dict[(1, 0)] = 0.03348790209841594/C_dict[(0, 0)] 
C_dict[(0, 1)] = -0.23592616772339614/C_dict[(0, 0)] 
C_dict[(1, 1)] = 0.022564548905349036/C_dict[(0, 0)] 
C_dict[(0, 2)] = 0.16386137264501913/C_dict[(0, 0)] 
C_dict[(2, 0)] = 0.23761191929358333/C_dict[(0, 0)]

# state j25 energy 
# C_dict[(0, 0)] = -0.12395835739550269 
# C_dict[(1, 0)] = 0.004131945246516611/C_dict[(0, 0)] 
# C_dict[(0, 1)] = -0.9761720644895842/C_dict[(0, 0)] 
# C_dict[(1, 1)] = 0.03253906881631958/C_dict[(0, 0)]
# C_dict[(0, 2)] = 0.17393403089978787/C_dict[(0, 0)] 
# C_dict[(2, 0)] = -9.739088344340625e-05/C_dict[(0, 0)]

## 1-D measurements 
# T_1 only displaced oscillator 


# hamiltonian[(1,0)] = np.array([.1]) hamiltonian[(1,1)] = np.array([[3]]) hamiltonian[(2,0)] = 2*np.array([[0]])
t_1_exact = np.array([0.04708809561791085/0.0007852378368745557]) # 2 excited state
t_1_exact = np.array([0.9983341047382618/0.03331481995789527]) # 1st excited state
t_1_exact = np.array([-0.03331481995789528/0.9994445987368582]) # ground state
t_2_exact = np.array([[0]])

# T_1 and T_2 qaudratic oscilator
# hamiltonian[(1,0)] = np.array([.1]) hamiltonian[(1,1)] = np.array([[3]]) hamiltonian[(2,0)] = 2*np.array([[1.2]])
t_1_exact = np.array([0.009132352370648467/0.32910309469522775]) # 2 excited state
t_2_exact = (2/np.sqrt(2))*np.array([[0.5808803239372354/0.32910309469522775]])-t_1_exact**2
t_1_exact_gs = np.array([-0.025843487132745757/0.9303655367788457])
t_2_exact_gs = (2/np.sqrt(2))*np.array([-0.32842627599148455/0.9303655367788457]) - t_1_exact_gs**2

# t_1_exact =np.array([C_dict[(1,0)],C_dict[(0,1)]])
# t_2_exact = np.array([[((2/np.sqrt(2))*C_dict[(2,0)]),C_dict[(1,1)]],[C_dict[(1,1)],((2/np.sqrt(2))*C_dict[(0,2)])]]) - np.outer(t_1_exact,t_1_exact)
t_i = np.array([ 0.02017847+0.j, -1.11292528+0.j])
t_ij = np.array([[-0.43804045+0.j, -0.27347605+0.j],[-0.27347605+0.j, -0.25118647+0.j]])

# {0: np.complex128(0.9303655367788457+0j), 1: np.complex128(-0.025843487132745757+0j), 2: np.complex128(-0.32842627599148455+0j)}
# i think the eqautions of motion are incorrect?
energy =(h_0+ np.einsum('i,i->',h_0_i,t_i)+ 0.5*np.einsum('ij,i,j->',h_0_ij,t_i,t_i)+ 0.5*np.einsum('ij,ij->',h_0_ij,t_ij))
t_1_r = (h_i_0 + np.einsum('ji,j->i',h_i_j,t_i) + np.einsum('j,ij->i',h_0_i,t_ij) + np.einsum('jk,j,ik->i',h_0_ij,t_i,t_ij))
t_2_r = (h_ij_0+ np.einsum('ik,jk->ij',h_i_j,t_ij) + np.einsum('jk,ik->ij',h_i_j,t_ij) + 0.5*np.einsum('kl,kj,il->ij',h_0_ij,t_ij,t_ij)+ 0.5*np.einsum('kl,ki,jl->ij',h_0_ij,t_ij,t_ij))
breakpoint()

 
# dicts = {}
# dicts[(0,0)] = vec[:,0][0]
# dicts[(1,0)] = vec[:,0][50]
# dicts[(0,1)] = vec[:,0][1]
# dicts[(1,1)] = vec[:,0][51]
# dicts[(0,2)] = vec[:,0][2]
# dicts[(2,0)] = vec[:,0][50*2]


C_dict = {}
C_dict[(0, 0)]= (0.5224444822272182) 
C_dict[(1, 0)]= (0.01054213261519423) 
C_dict[(0, 1)]= (-0.5814416733165165) 
C_dict[(1, 1)]= (-0.15460865714818275) 
C_dict[(0, 2)]= (0.36477528441267965) 
C_dict[(2, 0)]= (-0.16167225414442593)

# for key, value in C_dict.items():
#     if key == [(0,0)]:
#         print('poo')
#     else:
#         C_dict[key] = value/C_dict[(0,0)]
    
C_i_exact= np.zeros(2)
C_i_exact[0] = C_dict[(1,0)]/C_dict[(0,0)]
C_i_exact[1] = C_dict[(0,1)]/C_dict[(0,0)]

t_1_exact = C_i_exact.copy() 

C_ij_exact = np.zeros((2,2))
C_ij_exact[1,1] = C_dict[(1, 1)]/C_dict[(0,0)]
C_ij_exact[1,0] = 0.5*C_dict[(2, 0)]/C_dict[(0,0)]
C_ij_exact[0,1] = 0.5*C_dict[(0, 2)]/C_dict[(0,0)]

t_2_exact = np.zeros((2,2)) 
t_2_exact[0,0] = (C_ij_exact[1,0]-0.5*t_1_exact[0]**2)
t_2_exact[0,1] = (C_ij_exact[0,1]-0.5*t_1_exact[1]**2)
t_2_exact[1,1] = C_ij_exact[1,1] - 0.5*t_1_exact[0]*t_1_exact[1]
t_2_exact = 0.5*(t_2_exact + t_2_exact.T)
t_ij = t_2_exact.copy()
t_2_r = (h_ij_0         
         + np.einsum('ik,jk->ij',h_i_j,t_ij)          
         + np.einsum('jk,ik->ij',h_i_j,t_ij)          
         + np.einsum('kl,kj,il->ij',h_0_ij,t_ij,t_ij)+ np.einsum('kl,ki,jl->ij',h_0_ij,t_ij,t_ij))
breakpoint()


eigvals = data[0,:]
intesities = data[1,:]



# phases = np.outer(eigvals, t)
# signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
# signal = signal_components.sum(axis=0)

# freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
# ft = np.fft.fftshift(np.fft.fft(acl))/len(t)
# ftexact = np.fft.fftshift(np.fft.fft(signal))/len(t)

# plt.plot(freq,np.abs(ft),label='CCSD')
# plt.plot(freq,np.abs(ftexact),':',label='Exact')
# plt.xlabel('Energy (eV)')
# plt.ylabel('$|C(\omega)|^2$ (arb. units)')
# plt.legend()
# plt.xlim(0, 20)
# plt.show()


data = {'opt_eigenvalues': opt_peaks,'guess_peaks':guess_peaks}
df = pd.DataFrame(data)
df.to_csv(f"ppr_boson_{tf}.csv", index=False)
print('PROGRAM COMPLETED') 