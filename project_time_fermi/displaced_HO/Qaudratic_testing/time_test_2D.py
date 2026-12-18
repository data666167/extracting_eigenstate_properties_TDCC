import numpy as np
import dense_ops_2D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18 as dof
import matplotlib.pyplot as plt
import signal_process as spu 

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

vals, vecs = diag.exact_diagonalization_2_mode(hamiltonian_ED,50)
# you need 50 basis functions to get accurate eigenvector coefficents for creating the exact t-ampltiudes 


hamiltonian_tf ={}
hamiltonian_tf[(0,0)] = 1
hamiltonian_tf[(1,0)] = np.array([.8,.2])  
hamiltonian_tf[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian_tf[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian_tf[(0,1)] = hamiltonian_tf[(1,0)].conj().copy()  
hamiltonian_tf[(0,2)] = hamiltonian_tf[(2,0)].conj().copy()

t,t_0_t,_,_,_, params = dof.solver(hamiltonian_tf,final_time=100,step_size=0.1)

opt_peaks, guess_peaks = spu.peak_detector(t,np.exp(t_0_t),peak_height_minimum=.0025,energy_threshold_ratio=0.001)

t_1 = params[0]
t_2 = params[1]

intensites = vecs[0,:]**2
auto_ls = []
for t_t in t:
    auto = np.sum(np.exp(-1j*vals*t_t)*intensites)
    auto_ls.append(auto)

auto_ls = np.array(auto_ls)

error_acl = np.abs(np.exp(t_0_t)-auto_ls) 
plt.plot(t,np.log10(error_acl))
plt.ylabel('ACL Error')
plt.xlabel('time (fs)')
plt.show()

# plt.plot(t,auto_ls,label='ED')
# plt.plot(t,np.exp(t_0_t),':',label='TDCC')
# plt.ylabel('Amplitude')
# plt.xlabel('time (fs)')
# plt.show()

freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
spectra = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))

plt.plot(freq,np.abs(spectra))
plt.vlines(vals,0,np.max(np.abs(spectra))*1.1,colors='r',linestyles=':')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.xlim(0,4)
plt.show()
breakpoint()

