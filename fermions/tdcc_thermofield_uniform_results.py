import numpy as np
from . import tdcc_utils as tdcc
import signal_processing.signal_process as sp
import matplotlib.pyplot as plt
import pandas as pd
import time as tm

# non themro field dependent 
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])


times = [100,1000,10000]
n_el = 3 
stepsize = 0.1
hamiltonian_mat = hamiltonian_thermo.copy()
h_dict,partial_occ,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian=hamiltonian_mat,
                                                                   reference_temp = 0.1,
                                                                   number_electrons = n_el,
                                                                   high_temp_limit=True
                                                                   )
print('eigenvalues bogoliubov:',np.linalg.eigvalsh(h_tilde_mat))

for time in times:
    # The T_ai equations are not affected by including the residual equations, 
    # Results demonstrates the fact that we cannot extract time propagated L-amplitudes from via our fourier procedure 
    # Rather linear extraction matters more  
    start = tm.time()
    prop_time, t_0_t, t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,h_dict,time,stepsize,'DOP853')    
    auto_tdcc = np.exp(np.array(t_0_t))
    end = tm.time()
    print('time for propagation:',end-start,' seconds')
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
        Thouless_T_ai_density_errors = []
        Linear_solved_L_ia_density_errors = []
        Thermofield_T_ai_density_errors = []
        CC_energy_errors = []
        Retrieved_energy_errors = []
        
        for idx, val in enumerate(energies[i]):
            # Extract values 
            Extracted_T_ai, _ = tdcc.ft_t_ai_amplitude_calculator(val,prop_time,t_0_t, t_ai_t)
            Linear_solved_L_ia = tdcc.l_amp_linear_soln(h_dict,Extracted_T_ai)
            
            # Construct density matrices
            bg_Thouless_T_ai_density_matrix = tdcc.t_density_matrix(Extracted_T_ai)
            Thouless_T_ai_density_matrix = tdcc.get_physical_density_matrix(bg_Thouless_T_ai_density_matrix,partial_occ)
            
            bg_Linear_solved_L_ia_density_matrix = tdcc.response_density_matrix(Extracted_T_ai,Linear_solved_L_ia)
            Linear_solved_L_ia_density_matrix = tdcc.get_physical_density_matrix(bg_Linear_solved_L_ia_density_matrix,partial_occ)
            
            Thermofield_T_ai_density_matrix = tdcc.thermofield_density_matrix(Extracted_T_ai,partial_occ)
            
            # Additional comparison calculation
            Coupled_cluster_energy = tdcc.energy_eqaution(Extracted_T_ai,h_dict)
            
            # Measures of error 
            Thouless_T_ai_density_error = np.max(np.abs(Thouless_T_ai_density_matrix-exact_density[idx]))
            Thermofield_T_ai_density_error = np.max(np.abs(Thermofield_T_ai_density_matrix-exact_density[idx]))
            Linear_solved_L_ia_density_error = np.max(np.abs(Linear_solved_L_ia_density_matrix-exact_density[idx]))
            CC_energy_error = np.abs(Coupled_cluster_energy-exact_energies[idx])
            Retrieved_energy_error = np.abs(val-exact_energies[idx])
            
            # Add errors to files
            Thouless_T_ai_density_errors.append(Thouless_T_ai_density_error)
            Linear_solved_L_ia_density_errors.append(Linear_solved_L_ia_density_error)
            Thermofield_T_ai_density_errors.append(Thermofield_T_ai_density_error)
            CC_energy_errors.append(CC_energy_error)
            Retrieved_energy_errors.append(Retrieved_energy_error)
        
        data[f'{result_method} Max Thouless T_ai density error'] = Thouless_T_ai_density_errors
        data[f'{result_method} Max Linear solved L_ia density error'] = Linear_solved_L_ia_density_errors
        data[f'{result_method} Max Thermofield T_ai density errors'] = Thermofield_T_ai_density_errors
        data[f'{result_method} CC_energy error'] = CC_energy_errors
        data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
        
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./fermions/results/Thermofield_time_prop_{n_el}_{time}.csv", index=False)

if plotting := False:
    hbar = .6582119569
    time_fs = prop_time*hbar

    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
    spectra = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))

    plt.plot(freq_range,spectra)
    plt.ylabel((r'$|C(\omega)|$ (arb. units)'))
    plt.xlim(-6, 8)
    plt.xlabel("Energy (eV)")
    plt.show()