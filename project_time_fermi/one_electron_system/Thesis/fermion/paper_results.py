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
time = 10000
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
spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(auto_exact)))
plt.plot(freq_range,spectra_reg,label='CCS')
plt.plot(freq_range,spectra_ex,':',label='Exact')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.legend()
plt.xlim(-7, 7)
plt.show()

# signal process
opt_peaks, guess_peaks = sp.peak_detector(r_time,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.001)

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


# Retrieve density matrix 
exact_t_ai_densities = []
exact_t_ai_error = []
exact_l_ia_lin_densities = []

for idx ,val in enumerate(exact_energies):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    exact_t_ai_error.append(np.max(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
 
    exact_t_ai_densities.append(t_ai_density)
    exact_l_ia_lin_densities.append(l_ia_lin_density)


guess_l_ia_lin_densities = []
guess_t_ai_error = []
guess_t_ai_densities = []
for idx ,val in enumerate(guess_peaks):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    guess_t_ai_error.append(np.max(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
 
    guess_t_ai_densities.append(t_ai_density)
    guess_l_ia_lin_densities.append(l_ia_lin_density)



opt_l_ia_lin_densities = []
opt_t_ai_error = []
opt_t_ai_densities = []
for idx ,val in enumerate(opt_peaks):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    opt_t_ai_error.append(np.max(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
 
    opt_t_ai_densities.append(t_ai_density)
    opt_l_ia_lin_densities.append(l_ia_lin_density)


# Retrieve error 
exact_t_ai_d_error = []
exact_l_ia_lin_d_error = []
opt_t_ai_d_error = []
opt_l_ia_lin_d_error = []
guess_t_ai_d_error = []
guess_l_ia_lin_d_error = []

for idx ,val in enumerate(exact_energies):
    exact_t_ai_d_error.append(np.average(np.abs(exact_density[idx]-exact_t_ai_densities[idx])))
    exact_l_ia_lin_d_error.append(np.average(np.abs(exact_density[idx]-exact_l_ia_lin_densities[idx])))
    
    guess_t_ai_d_error.append(np.average(np.abs(exact_density[idx]-guess_t_ai_densities[idx])))
    guess_l_ia_lin_d_error.append(np.average(np.abs(exact_density[idx]-guess_l_ia_lin_densities[idx])))
    
    opt_t_ai_d_error.append(np.average(np.abs(exact_density[idx]-opt_t_ai_densities[idx])))
    opt_l_ia_lin_d_error.append(np.average(np.abs(exact_density[idx]-opt_l_ia_lin_densities[idx])))


data = {
    'exact_energies':exact_energies,
    'exact_t_ai_error':exact_t_ai_error,
    'exact_t_ai_d_error':exact_t_ai_d_error,
    'exact_l_ia_lin_d_error':exact_l_ia_lin_d_error,
    'opt_peaks':opt_peaks,
    'opt_t_ai_error':opt_t_ai_error,
    'opt_t_ai_d_error':opt_t_ai_d_error,
    'opt_l_ia_lin_d_error':opt_l_ia_lin_d_error,
    'guess_peaks':guess_peaks,
    'guess_t_ai_error':guess_t_ai_error,
    'guess_t_ai_d_error':guess_t_ai_d_error,
    'guess_l_ia_lin_d_error':guess_l_ia_lin_d_error,
}

df = pd.DataFrame(data)

df.to_csv(f"Apr16_ppr_{n_el}_{time}.csv", index=False)