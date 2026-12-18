import numpy as np
from . import tdcc_utils as tdcc
from . import thermodynamic_utils as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap
import pandas as pd
import time as tm
import signal_processing.signal_process as sp

hamiltonian_mat = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

time = 1000
n_el = 3 
stepsize = 0.1

# TDCC regulat time propagation 
## get hamiltonian dictionary 
tdcc_hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)
## propagate
r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,tdcc_hamiltonian_dict,time,stepsize,'DOP853')
tdcc_auto = np.exp(np.array(r_t_0_t))

## retrieve exact energies
opt_peaks, guess_peaks = sp.peak_detector(r_time,tdcc_auto,peak_height_minimum=.0025,energy_threshold_ratio=0.001)
exact_energies = []
for i in opt_peaks:
    exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,i)
    exact_energies.append(exact_energy)

## spectra
hbar = .6582119569
tdcc_time_fs = r_time*hbar
freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(tdcc_time_fs),tdcc_time_fs[1]))
spectra = np.abs(np.fft.fftshift(np.fft.fft(tdcc_auto)))

## plot FFT for paper 
if paper_figure := True:
        exact_energies.append(3.0182047856550396)
        exact_energies.append(5.429159677502292)

fig, ax = plt.subplots()
ax.plot(freq_range, spectra, label='CCS')

ymin, ymax = ax.get_ylim()
ax.set_ylim(ymin, 1.1*ymax)

for i, E in enumerate(exact_energies):
    if i == 0:
        lab = 'Exact'
    else:
        lab = '_nolegend_'  # excluded from legend
    ax.axvline(E, color='r', linestyle=':', zorder=3, label=lab)

ax.set_xlabel('Energy (eV)')
ax.set_ylabel(r'$|C(\omega)|$ (arb. units)')
ax.set_xlim(-7, 7)
plt.show()


######################################################
# thermofield and tnoe propagations 
## reference temperature 
beta = 0.1

# thermofield 
## get dictionary
thermo_hamiltonian_dict,partial_occ,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian=hamiltonian_mat,
                                                                   reference_temp = beta,
                                                                   number_electrons = n_el,high_temp_limit=True
                                                                   )
# propagate
thermo_prop_time, thermo_t_0_t, thermo_t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,thermo_hamiltonian_dict,time,stepsize,'DOP853')    
thermo_auto = np.exp(np.array(thermo_t_0_t))
## spectra
hbar = .6582119569
thermo_time_fs = thermo_prop_time*hbar
thermo_freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(thermo_time_fs),thermo_time_fs[1]))
thermo_spectra = np.abs(np.fft.fftshift(np.fft.fft(thermo_auto)))
## Plot FFT
# plt.plot(freq_range,spectra)
# plt.ylabel((r'$|C(\omega)|$ (arb. units)'))
# plt.xlim(-6, 8)
# plt.xlabel("Energy (eV)")
# plt.show()

# ####################################
# tnoe 
tnoe_dict = tdcc.tnoe_reference_qauntities(hamiltonian_mat,n_el,beta)  
tnoe_prop_time, tnoe_t_0_t, tnoe_t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_reference_prop,tnoe_dict,time,stepsize,'DOP853')
tnoe_auto = np.exp(np.array(tnoe_t_0_t))

hbar = .6582119569
tnoe_time_fs = tnoe_prop_time*hbar
tnoe_freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(tnoe_time_fs),tnoe_time_fs[1]))
tnoe_spectra = np.abs(np.fft.fftshift(np.fft.fft(tnoe_auto)))
plt.plot(thermo_freq_range,thermo_spectra)
plt.plot(tnoe_freq_range,tnoe_spectra,':')
plt.ylabel((r'$|C(\omega)|$ (arb. units)'))
plt.xlim(-6, 8)
plt.xlabel("Energy (eV)")
plt.show()


# initial thermal propagation
## thermal propagation 
imag_time = np.linspace(0,10,1000)
tnoe_init_T, tnoe_static = th.tnoe_qauntities(hamiltonian_mat,n_el)
tnoe_t0, tnoe_t1 = tnoe_init_T
tnoe_y_init = np.concatenate((np.array([tnoe_t0]),tnoe_t1.flatten()))
tnoe_y_sol = scp.integrate.solve_ivp(th.tnoe_prop,(0,imag_time[-1]),tnoe_y_init,
                                t_eval=(imag_time),args=(tnoe_static,),
                                method='DOP853',rtol=1e-12,atol=1e-13)
tnoe_t_0_values = (np.exp(np.array([tnoe_y_sol.y.T[i][:1] for i in range(len(tnoe_y_sol.t))])))
tnoe_t_ai_values = np.array([tnoe_y_sol.y.T[i][1:].reshape((hamiltonian_mat.shape)) for i in range(len(tnoe_y_sol.t))])
H,D,f,fbar = tnoe_static
thermal_RDM = []
for t_mat in tnoe_t_ai_values:
    thermal_RDM.append(f*D['d1']+t_mat)

# initial_density_matrices with good temperatures
# check at index 0 it returns back the normal high tempreture results 
# 0.5 at index 50 and .1 at index 100
beta_indices = [50,100]
for beta_index  in beta_indices:
    # beta_index =  50
    initial_density_matrix = thermal_RDM[beta_index]
    tnoe_thermal_tnoe_dict = tdcc.tnoe_reference_qauntities(hamiltonian_mat,n_el,beta,initial_density_matrix)
    tnoe_thermal_prop_time, tnoe_thermal_t_0_t, tnoe_thermal_t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_reference_prop,tnoe_thermal_tnoe_dict,time,stepsize,'DOP853')
    tnoe_thermal_auto = np.exp(np.array(tnoe_thermal_t_0_t))
    
    hbar = .6582119569
    tnoe_thermal_time_fs = tnoe_thermal_prop_time*hbar

    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(tnoe_thermal_time_fs),tnoe_thermal_time_fs[1]))
    spectra = np.abs(np.fft.fftshift(np.fft.fft(tnoe_thermal_auto)))

    plt.plot(freq_range,spectra)
    plt.ylabel((r'$|C(\omega)|$ (arb. units)'))
    plt.xlim(-6, 8)
    plt.xlabel("Energy (eV)")
    plt.show()

