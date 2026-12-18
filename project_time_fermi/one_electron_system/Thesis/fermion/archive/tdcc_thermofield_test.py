import numpy as np
import tdcc_utils_thesis as tdcc
import signal_processing_utils_thesis as spu
import matplotlib.pyplot as plt
# this is archived as previous way to retrieve results 

# non themro field dependent 
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])


  

n_el = 3
hamiltonian_mat = hamiltonian_thermo.copy()

breakpoint()
# h_dict_low,n_p_low,h_tilde_mat_low = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,.56,n_el)
damping = 1
time = 1000
stepsize = 0.1

# thermofield 
high_temp = 100
import time as tim
start = tim.time()
h_dict_hi,n_p_hi,h_tilde_mat_hi = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,high_temp,n_el,high_temp_limit=True)
time_hi, t_0_hi, t_ai_t_hi = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,h_dict_hi,time,stepsize,'DOP853')

low_temp = .54
h_dict_low,n_p_low,h_tilde_mat_low = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,low_temp,n_el)
# breakpoint()
time_low, t_0_low, t_ai_t_low = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,h_dict_low,time,stepsize,'DOP853')
end = tim.time()
print('len',end-start)
hbar = .6582119569
time_fs = time_hi*hbar

freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(t_0_hi)))))
spectra_low = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(t_0_low)))))

fig, axes = plt.subplots(2, sharex=True,)
# import matplotlib.ticker as ticker
axes[0].plot(freq_range, spectra_hi/len(spectra_hi))
axes[0].set_ylabel(r"$S(E)$")
axes[1].plot(freq_range, spectra_low/len(spectra_low))
axes[1].set_ylabel(r"$S(E)$")
axes[1].set_xlim(-6, 8)
axes[1].set_xlabel("Energy (eV)")
from matplotlib.ticker import FormatStrFormatter
axes[1].xaxis.set_major_formatter(FormatStrFormatter('%d'))
plt.show()
breakpoint()    


# Exact Results 
approx_energies = [-2.06,-3.22,0.32,4.9]
exact_orbs = []
exact_energies = []
exact_density = []
exact_t_amps = []

for i in approx_energies:
    exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,i)
    exact_t_amp = tdcc.exact_t_amplitudes(canonical_orbits,n_el)

    exact_energies.append(exact_energy)
    exact_orbs.append(canonical_orbits)
    exact_density.append(exact_density_mat)
    exact_t_amps.append(exact_t_amp)

# Retrieve density matrix 
t_ai_low_densities = []
t_ai_thou_low_densities = []
t_ai_hi_densities = []
t_ai_thou_hi_densities = []
l_ia_low_densities = []
l_ia_hi_densities = []
E_lows = []
E_his = []

for idx ,val in enumerate(exact_energies):
    T_ai_low, _ = tdcc.ft_t_ai_amplitude_calculator(val,time_low,t_0_low,t_ai_t_low)
    T_ai_hi, _ = tdcc.ft_t_ai_amplitude_calculator(val,time_hi,t_0_hi,t_ai_t_hi)
    L_ia_low = tdcc.l_amp_linear_soln(h_dict_low,T_ai_low)
    L_ia_hi = tdcc.l_amp_linear_soln(h_dict_hi,T_ai_hi)
   
    E_low = tdcc.energy_eqaution(T_ai_hi,h_dict_low)
    E_hi = tdcc.energy_eqaution(T_ai_hi,h_dict_hi)
    
    density_bg_low = tdcc.t_density_matrix(T_ai_low) 
    density_thouless_low = tdcc.get_physical_density_matrix(density_bg_low,n_p_low) 
    density_thermo_low = tdcc.thermofield_density_matrix(T_ai_low,n_p_low)
    density_L_ia_bg_low = tdcc.response_density_matrix(T_ai_low,L_ia_low) 
    density_L_ia_low = tdcc.get_physical_density_matrix(density_L_ia_bg_low,n_p_low)
    
    density_bg_hi = tdcc.t_density_matrix(T_ai_hi) 
    density_thouless_hi = tdcc.get_physical_density_matrix(density_bg_hi,n_p_hi) 
    density_thermo_hi = tdcc.thermofield_density_matrix(T_ai_hi,n_p_hi)
    density_L_ia_bg_hi = tdcc.response_density_matrix(T_ai_hi,L_ia_hi) 
    density_L_ia_hi = tdcc.get_physical_density_matrix(density_L_ia_bg_hi,n_p_hi)
    
    t_ai_low_densities.append(density_thermo_low)
    t_ai_thou_low_densities.append(density_thouless_low)
    t_ai_hi_densities.append(density_thermo_hi)
    t_ai_thou_hi_densities.append(density_thouless_hi)
    l_ia_low_densities.append(density_L_ia_low)
    l_ia_hi_densities.append(density_L_ia_hi)
    
    E_lows.append(E_low)
    E_his.append(E_hi)
breakpoint() 
# Retrieve density matrix error 
low_error = []
hi_error = []
low_error_thou = []
hi_error_thou = []
low_E_error = []
hi_E_error = []
low_resp_error = []
hi_resp_error = []

for idx, val in enumerate(exact_energies):
    low_error.append(np.average(np.abs(exact_density[idx]-t_ai_low_densities[idx])))
    low_error_thou.append(np.average(np.abs(exact_density[idx]-t_ai_thou_low_densities[idx])))
    low_resp_error.append(np.average(np.abs(exact_density[idx]-l_ia_low_densities[idx])))
    
    hi_error.append(np.average(np.abs(exact_density[idx]-t_ai_hi_densities[idx])))
    hi_error_thou.append(np.average(np.abs(exact_density[idx]-t_ai_thou_hi_densities[idx])))
    hi_resp_error.append(np.average(np.abs(exact_density[idx]-l_ia_hi_densities[idx])))
    
    low_E_error.append(np.abs(E_lows[idx]-val))
    hi_E_error.append(np.abs(E_his[idx]-val))
    
    

print(time,'low_error',np.array(low_error))
print(time,'hi_error',np.array(hi_error))
print(time,'low_error_thou',np.array(low_error_thou))
print(time,'hi_error_thou',np.array(hi_error_thou))
print(time,'low resp error', np.array(low_resp_error))
print(time,'hi resp error', np.array(hi_resp_error))
print(time,'low E error', np.array(low_E_error))
print(time,'hi E error', np.array(hi_E_error))    
breakpoint()