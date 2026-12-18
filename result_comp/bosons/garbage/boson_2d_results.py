import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd
import time as tm
import revised_funcs as rfd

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

data = np.loadtxt("thesis_test_ch_1_h2_HO50_T10.0_j27",skiprows=1).T
t = np.arange(0,100000,0.01)
t,t_0_t,t_i_t,t_ij_t,hamiltonian_used,coeffs = rfd.time_solver(hamiltonian,t)

eigvals = data[0,:]
intesities = data[1,:]

# EXACT acl 
# phases = np.outer(eigvals, t)
# signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
# signal = signal_components.sum(axis=0)

acl = np.exp(t_0_t)
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
ft = np.fft.fftshift(np.fft.fft(acl))

plt.plot(freq,np.abs(ft))
plt.vlines(eigvals,np.min(np.abs(ft)),np.max(np.abs(ft))*1.1,'r',':')
plt.xlim(0,3.5)
plt.show()

opt,guess = sp.peak_detector(t,acl,peak_height_minimum=.00005,energy_threshold_ratio=0.001)
breakpoint()

eigidx = [0,1,2,4]
exact_eigvals = [eigvals[0],eigvals[1],eigvals[2],eigvals[4]]
retrieved_t_1 = []
retrieved_t_2 = []
retrieved_energy =[]

for i in opt:
    eigs = i
    t_1_eig,t_2_eig,energy_check_ft = rfd.eigenstate_t_amp_extractor(eigs,hamiltonian_used,t,t_0_t,t_i_t,t_ij_t)
    retrieved_t_1.append(t_1_eig)
    retrieved_t_2.append(t_2_eig)
    # exact_eigvals.append(eigs)
    retrieved_energy.append(energy_check_ft)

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

exact_t_1s = [t_1_exact_0,t_1_exact_1,t_1_exact_2,t_1_exact_4]
exact_t_2s = [t_2_exact_0,t_2_exact_1,t_2_exact_2,t_2_exact_4]

error_t_1  = []
error_t_2 = []
error_energy = []
for idx,val in enumerate(exact_t_1s):
    error_t_1.append(np.max(np.abs(exact_t_1s[idx]-retrieved_t_1[idx])))
    error_t_2.append(np.max(np.abs(exact_t_2s[idx]-retrieved_t_2[idx])))
    error_energy.append(np.max(np.abs(exact_eigvals[idx]-retrieved_energy[idx])))

breakpoint()
data = {
    'exact_energies':exact_eigvals,
    'opt_energies': opt,
    't_1_error':error_t_1,
    't_2_d_error':error_t_2,
    'error_energy':error_energy
}

df = pd.DataFrame(data)

df.to_csv(f"M9_boson_{t[-1]}.csv", index=False)

breakpoint()