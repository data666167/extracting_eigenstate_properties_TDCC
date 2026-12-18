import numpy as np
import matplotlib.pyplot as plt
from . import boltz_utils as bz
import signal_processing.signal_process as sp
import pandas as pd

hamiltonian = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])
hamiltonian = (hamiltonian+hamiltonian.T)/2
physical_hilbert_space_dim = hamiltonian.shape[0]
exact_energies = np.linalg.eigvalsh(hamiltonian) 

time = 10000
stepsize = 0.1

# thermofield
H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde_mat = H_tilde.copy()

H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)

thermo_prop_time, thermo_t_0_t,thermo_t_ai_t =bz.de_time_solver(T_init,time,stepsize,H_tilde)
thermo_prop_acf = np.exp(np.array(thermo_t_0_t)).flatten()

hbar = .6582119569
thermo_time_fs = thermo_prop_time*hbar
thermo_freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(thermo_prop_time),thermo_time_fs[1]))
thermo_spectra_tdcc = np.abs(np.fft.fftshift(np.fft.fft(thermo_prop_acf)))

# plt.plot(thermo_freq_range,thermo_spectra_tdcc)
# plt.vlines(exact_energies,0,np.max(thermo_spectra_tdcc)*1.1,colors='r',linestyles='dotted')
# plt.xlabel('Energy (eV)')
# plt.ylabel('$|C(\omega)|$ (arb. units)')
# # plt.legend()
# plt.xlim(-7, 7)
# plt.show()

# Tnoe
tnoe_dict = bz.tnoe_quantities(hamiltonian)  
tnoe_prop_time, tnoe_t_0_t, tnoe_t_ai_t =bz.tnoe_time_solver(None,time,stepsize,tnoe_dict)
tnoe_prop_acf = np.exp(np.array(tnoe_t_0_t)).flatten()    

hbar = .6582119569
tnoe_time_fs = tnoe_prop_time*hbar
tnoe_freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(tnoe_prop_time),tnoe_time_fs[1]))
tnoe_spectra_tdcc = np.abs(np.fft.fftshift(np.fft.fft(tnoe_prop_acf)))


plt.plot(tnoe_freq_range,tnoe_spectra_tdcc)
plt.plot(thermo_freq_range,thermo_spectra_tdcc,':')
plt.vlines(exact_energies,0,np.max(tnoe_spectra_tdcc)*1.1,colors='r',linestyles='dotted')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|$ (arb. units)')
# plt.legend()
plt.xlim(-7, 7)
plt.show()

breakpoint()