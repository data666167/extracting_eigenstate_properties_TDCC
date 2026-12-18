import numpy as np
import tdcc_utils_thesis as tdcc
import signal_process as sp
import matplotlib.pyplot as plt
import scipy as scp
from scipy.sparse.linalg import LinearOperator, gmres
import time as tm
import itertools as itool 
from collections import defaultdict
import pandas as pd

# hamiltonian corresponds to thermofield electronic calculations   
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

n_el = 3 
time = 1000
stepsize = 0.1
hamiltonian_mat = hamiltonian_thermo.copy() #  this is mod from normal thermo

hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)

r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')
auto_tdcc = np.exp(np.array(r_t_0_t))

# Exact ACL for reference state
x, y = np.linalg.eigh(hamiltonian_mat)

ref_configs = [y[i,:] for i in range(n_el)]

psi_0_og_basis = []
for i in ref_configs:
    psi_0_og_basis.append(y@i.flatten())
psi_0_og_basis = np.array(psi_0_og_basis).T 

auto_exact = []
for idx,val in enumerate(r_time):
    psi_t = []
    for config in ref_configs:
        psi_t_h_basis = config*np.exp(-1j*x*val)
        psi_t_og_basis = y@psi_t_h_basis.flatten()
        psi_t.append(psi_t_og_basis)

    psi_t= np.array(psi_t)
    overlap_mat = psi_0_og_basis.T@psi_t.T
    auto_exact.append(np.linalg.det(overlap_mat))

hbar = .6582119569
r_time_fs = r_time*hbar

# eV spectra    
freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(r_time_fs),r_time_fs[1]))
spectra_ex_abs = np.abs(np.fft.fftshift(np.fft.fft(auto_exact)))
spectra_ex_re = (np.fft.fftshift(np.fft.fft(auto_exact))).real
spectra_reg_abs = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
spectra_reg_re = (np.fft.fftshift(np.fft.fft(auto_tdcc))).real
# plt.plot(freq_range,spectra_reg_abs,label='CCS abs')
# plt.plot(freq_range,spectra_reg_re,label='CCS re')
plt.plot(freq_range,spectra_ex_abs,label='Exact abs')
plt.plot(freq_range,spectra_ex_re,':',label='Exact re')
plt.plot(freq_range,(np.fft.fftshift(np.fft.fft(auto_exact))).imag,':',label='Exact im')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.legend()
plt.xlim(-7, 7)
plt.show()
breakpoint()
peak_idx_ex_abs,_ = scp.signal.find_peaks(spectra_ex_abs,50)
peak_idx_ex_re,_ = scp.signal.find_peaks(spectra_ex_re,50)
peak_idx_reg_abs,_ = scp.signal.find_peaks(spectra_reg_abs,50)
peak_idx_reg_re,_ = scp.signal.find_peaks(spectra_reg_re,50)

freq_idx_ex_abs = freq_range[peak_idx_ex_abs]
freq_idx_ex_re = freq_range[peak_idx_ex_re]
freq_idx_reg_abs = freq_range[peak_idx_reg_abs]
freq_idx_reg_re = freq_range[peak_idx_reg_re]
print('freq_idx_ex_abs:',freq_idx_ex_abs)
print('freq_idx_ex_re:',freq_idx_ex_re)
print('freq_idx_reg_abs:',freq_idx_reg_abs)
print('freq_idx_reg_re:',freq_idx_reg_re)
# peaks are all the same
# with windowing 
breakpoint()
freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(r_time_fs),r_time_fs[1]))
win_spectra_ex_abs = np.abs(np.fft.fftshift(np.fft.fft(auto_exact*scp.signal.windows.hann(len(r_time_fs)))))
win_spectra_ex_re = (np.fft.fftshift(np.fft.fft(auto_exact*scp.signal.windows.hann(len(r_time_fs))))).real
win_spectra_reg_abs = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc*scp.signal.windows.hann(len(r_time_fs)))))
win_spectra_reg_re = (np.fft.fftshift(np.fft.fft(auto_tdcc*scp.signal.windows.hann(len(r_time_fs))))).real
plt.plot(freq_range,win_spectra_reg_abs,label='CCS abs')
plt.plot(freq_range,win_spectra_ex_abs,':',label='Exact abs')
plt.plot(freq_range,win_spectra_reg_re,label='CCS re')
plt.plot(freq_range,win_spectra_ex_re,':',label='Exact re')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.legend()
plt.xlim(-7, 7)
plt.show()

win_peak_idx_ex_abs,_ = scp.signal.find_peaks(win_spectra_ex_abs,50)
win_peak_idx_ex_re,_ = scp.signal.find_peaks(win_spectra_ex_re,50)
win_peak_idx_reg_abs,_ = scp.signal.find_peaks(win_spectra_reg_abs,50)
win_peak_idx_reg_re,_ = scp.signal.find_peaks(win_spectra_reg_re,50)

win_freq_idx_ex_abs = freq_range[win_peak_idx_ex_abs]
win_freq_idx_ex_re = freq_range[win_peak_idx_ex_re]
win_freq_idx_reg_abs = freq_range[win_peak_idx_reg_abs]
win_freq_idx_reg_re = freq_range[win_peak_idx_reg_re]

print(win_freq_idx_ex_abs)
print(win_freq_idx_ex_re)
print(win_freq_idx_reg_abs)
print(win_freq_idx_reg_re)

breakpoint()


# signal process
opt_peaks, guess_peaks = sp.peak_detector(r_time,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.001)
breakpoint()
# Exact Results 
exact_orbs = []
exact_energies = []
exact_density = []
exact_t_amps = []


for i in opt_peaks:
    exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,i)
    exact_t_amp = tdcc.exact_t_amplitudes(canonical_orbits,n_el)


    exact_energies.append(exact_energy)
    exact_orbs.append(canonical_orbits)
    exact_density.append(exact_density_mat)
    exact_t_amps.append(exact_t_amp)


#2.99 and 5.02
# there are 2 additional peaks which we do not get information for 
# however they need to be highlighted for the paper
if paper_figure := False:
    exact_energies.append(3.0182047856550396)
    exact_energies.append(5.429159677502292)

# plot FFT for paper 
fig, ax = plt.subplots()
ax.plot(freq_range, spectra_reg_abs, label='CCS')

ymin, ymax = ax.get_ylim()
ax.set_ylim(ymin, 1.1*ymax)

for i, E in enumerate(exact_energies):
    if i == 0:
        lab = 'Exact'
    else:
        lab = '_nolegend_'  # excluded from legend
    ax.axvline(E, color='r', linestyle=':', zorder=3, label=lab)

ax.set_xlabel('Energy (eV)')
ax.set_ylabel(r'$|C(\omega)|^2$ (arb. units)')
ax.set_xlim(-7, 7)
# ax.legend()
plt.show()



# Retrieve density matrix 
exact_t_ai_densities = []
exact_t_ai_error = []
exact_l_ia_lin_densities = []
# new
exact_t_ai_retrieved_E = []
exact_response_residual_max = []

for idx ,val in enumerate(exact_energies):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    exact_t_ai_error.append(np.max(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
    
    E = tdcc.energy_eqaution(T_ai_r,hamiltonian_dict)
    l_residual = np.max(tdcc.l_residual(hamiltonian_dict,T_ai_r,L_ia_lin_soln))
    
    exact_t_ai_densities.append(t_ai_density)
    exact_l_ia_lin_densities.append(l_ia_lin_density)
    exact_t_ai_retrieved_E.append(E)
    exact_response_residual_max.append(l_residual)
    
    
    
    


guess_l_ia_lin_densities = []
guess_t_ai_error = []
guess_t_ai_densities = []
# new
guess_t_ai_retrieved_E = []
guess_response_residual_max = []
for idx ,val in enumerate(guess_peaks):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    guess_t_ai_error.append(np.max(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
    
    E = tdcc.energy_eqaution(T_ai_r,hamiltonian_dict)
    l_residual = np.max(tdcc.l_residual(hamiltonian_dict,T_ai_r,L_ia_lin_soln))
 
    guess_t_ai_densities.append(t_ai_density)
    guess_l_ia_lin_densities.append(l_ia_lin_density)
    guess_t_ai_retrieved_E.append(E)
    guess_response_residual_max.append(l_residual)
    



opt_l_ia_lin_densities = []
opt_t_ai_error = []
opt_t_ai_densities = []
opt_t_ai_retrieved_E = []
opt_response_residual_max = []
for idx ,val in enumerate(opt_peaks):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    opt_t_ai_error.append(np.max(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
    
    E = tdcc.energy_eqaution(T_ai_r,hamiltonian_dict)
    l_residual = np.max(tdcc.l_residual(hamiltonian_dict,T_ai_r,L_ia_lin_soln))
 
    opt_t_ai_densities.append(t_ai_density)
    opt_l_ia_lin_densities.append(l_ia_lin_density)
    opt_t_ai_retrieved_E.append(E)
    opt_response_residual_max.append(l_residual)


# Retrieve error 
exact_t_ai_d_error = []
exact_l_ia_lin_d_error = []
opt_t_ai_d_error = []
opt_l_ia_lin_d_error = []
guess_t_ai_d_error = []
guess_l_ia_lin_d_error = []

for idx ,val in enumerate(exact_energies):
    exact_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-exact_t_ai_densities[idx])))
    exact_l_ia_lin_d_error.append(np.max(np.abs(exact_density[idx]-exact_l_ia_lin_densities[idx])))
    
    guess_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-guess_t_ai_densities[idx])))
    guess_l_ia_lin_d_error.append(np.max(np.abs(exact_density[idx]-guess_l_ia_lin_densities[idx])))
    
    opt_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-opt_t_ai_densities[idx])))
    opt_l_ia_lin_d_error.append(np.max(np.abs(exact_density[idx]-opt_l_ia_lin_densities[idx])))


data = {
    'exact_energies':exact_energies,
    'exact_t_ai_error':exact_t_ai_error,
    'exact_t_ai_d_error':exact_t_ai_d_error,
    'exact_l_ia_lin_d_error':exact_l_ia_lin_d_error,
    'exact_t_ai_retrieved_E':exact_t_ai_retrieved_E,
    'exact_response_residual_max':exact_response_residual_max,
    'opt_peaks':opt_peaks,
    'opt_t_ai_error':opt_t_ai_error,
    'opt_t_ai_d_error':opt_t_ai_d_error,
    'opt_l_ia_lin_d_error':opt_l_ia_lin_d_error,
    'opt_t_ai_retrieved_E':opt_t_ai_retrieved_E,
    'opt_response_residual_max':opt_response_residual_max,
    'guess_peaks':guess_peaks,
    'guess_t_ai_error':guess_t_ai_error,
    'guess_t_ai_d_error':guess_t_ai_d_error,
    'guess_l_ia_lin_d_error':guess_l_ia_lin_d_error,
    'guess_t_ai_retrieved_E':guess_t_ai_retrieved_E,
    'guess_response_residual_max':guess_response_residual_max,
}

df = pd.DataFrame(data)

df.to_csv(f"aug26_tamps_ppr_J31_{n_el}_{time}.csv", index=False)