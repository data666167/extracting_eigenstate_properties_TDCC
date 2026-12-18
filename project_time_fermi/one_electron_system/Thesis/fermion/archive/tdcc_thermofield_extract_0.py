import numpy as np
import tdcc_utils_thesis as tdcc
import signal_process as sp
import matplotlib.pyplot as plt
import pandas as pd

# This file exists to extract the density matrix corresponding to the peak at the 0th frequency 

# non themro field dependent 
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

n_el = 3
hamiltonian_mat = hamiltonian_thermo.copy()

# breakpoint()
damping = 1
time = 100
stepsize = 0.1

# thermofield 
high_temp = 100
import time as tim
start = tim.time()
h_dict_hi,n_p_hi,h_tilde_mat_hi = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,high_temp,n_el,high_temp_limit=True)
time_hi, t_0_hi, t_ai_t_hi = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,h_dict_hi,time,stepsize,'DOP853')
end = tim.time()
breakpoint()
print('timing',end-start)

auto_tdcc = np.exp(np.array(t_0_hi))
opt_peaks, guess_peaks = sp.peak_detector(time_hi,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)

hbar = .6582119569
time_fs = time_hi*hbar

freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(t_0_hi)))))

plt.plot(freq_range,spectra_hi)
plt.ylabel((r'$|C(\omega)|^2$ (arb. units)'))
plt.xlim(-6, 8)
plt.xlabel("Energy (eV)")
plt.show()


T_ai_hi, _ = tdcc.ft_t_ai_amplitude_calculator(0,time_hi,t_0_hi,t_ai_t_hi)
L_ia_hi = tdcc.l_amp_linear_soln(h_dict_hi,T_ai_hi)
E_hi = tdcc.energy_eqaution(T_ai_hi,h_dict_hi)

density_bg_hi = tdcc.t_density_matrix(T_ai_hi) 
density_thouless_hi = tdcc.get_physical_density_matrix(density_bg_hi,n_p_hi) 
density_thermo_hi = tdcc.thermofield_density_matrix(T_ai_hi,n_p_hi)
density_L_ia_bg_hi = tdcc.response_density_matrix(T_ai_hi,L_ia_hi) 
density_L_ia_hi = tdcc.get_physical_density_matrix(density_L_ia_bg_hi,n_p_hi)
    
    
breakpoint()