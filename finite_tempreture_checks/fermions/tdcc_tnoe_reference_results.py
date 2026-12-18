import numpy as np
from . import tdcc_utils as tdcc
import signal_processing.signal_process as sp
import matplotlib.pyplot as plt
import pandas as pd
import time as tm

 
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

times = [100,1000]
n_el = 3 
stepsize = 0.1
hamiltonian_mat = hamiltonian_thermo.copy()
# tnoe_dict = tdcc.tnoe_qauntities(hamiltonian_mat,n_el)

# retrieve orbital f dependent 
# chem_pot,partial_occupation = tdcc.fermi_dirac_stats(hamiltonian_mat)
# create new dict
beta = 0.2
tnoe_dict = tdcc.tnoe_reference_qauntities(hamiltonian_mat,n_el,beta) 
# create new propagation equations 
# determine finite tempreture density matrix

for time in times:
    # The T_ai equations are not affected by including the residual equations, 
    # Results demonstrates the fact that we cannot extract time propagated L-amplitudes from via our fourier procedure 
    # Rather linear extraction matters more  
    start = tm.time()
    prop_time, t_0_t, t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_reference_prop,tnoe_dict,time,stepsize,'DOP853')
    auto_tdcc = np.exp(np.array(t_0_t))
    end = tm.time()
    print('time for propagation:',end-start,' seconds')
    
    hbar = .6582119569
    time_fs = prop_time*hbar

    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
    spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))

    plt.plot(freq_range,spectra_hi)
    plt.ylabel((r'$|C(\omega)|^2$ (arb. units)'))
    plt.xlim(-6, 8)
    plt.xlabel("Energy (eV)")
    plt.show()
    
    # signal process
    opt_peaks, guess_peaks = sp.peak_detector(prop_time,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)

    # Exact Results 
    exact_orbs = []
    exact_energies = []
    exact_density = []
    n_els =[]

    for i in opt_peaks:
        exact_energy, exact_density_mat, canonical_orbits, num_el = tdcc.exact_solution(hamiltonian_mat,n_el,i,thermofield=True)        
        n_els.append(num_el)
        exact_energies.append(exact_energy)
        exact_orbs.append(canonical_orbits)
        exact_density.append(exact_density_mat)

    data = {'exact energy': exact_energies,
            'number of electrons':n_els}
    result_methods = ['EX','FFT','OPT']
    energies = [exact_energies,guess_peaks,opt_peaks] 
    
    for i,result_method in enumerate(result_methods):
        
        # Errors to be collected 
        Tnoe_T_ai_density_errors = []
        Retrieved_energy_errors = []
        
        for idx, val in enumerate(energies[i]):
            # Extract eigenstate density matrix 
            Tnoe_T_ai_density_matrix = tdcc.tnoe_reference_density_matrix(val,prop_time,t_0_t,t_ai_t,tnoe_dict)
            
            # Measures of error 
            Tnoe_T_ai_density_error = np.max(np.abs(Tnoe_T_ai_density_matrix-exact_density[idx]))
            Retrieved_energy_error = np.abs(val-exact_energies[idx])
            
            # Add errors to files
            Tnoe_T_ai_density_errors.append(Tnoe_T_ai_density_error)
            Retrieved_energy_errors.append(Retrieved_energy_error)
        
        data[f'{result_method} Max Tnoe T_ai density error'] = Tnoe_T_ai_density_errors
        data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
        
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./finite_tempreture_checks/fermions/results/eigenbasis_Tnoe_time_prop_{n_el}_{time}_beta_{beta}.csv", index=False)

if plotting := False:    
    hbar = .6582119569
    time_fs = prop_time*hbar

    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
    spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))

    plt.plot(freq_range,spectra_hi)
    plt.ylabel((r'$|C(\omega)|^2$ (arb. units)'))
    plt.xlim(-6, 8)
    plt.xlabel("Energy (eV)")
    plt.show()