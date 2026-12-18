import numpy as np
import matplotlib.pyplot as plt
from . import boltz_utils as bz
import signal_processing.signal_process as sp
import pandas as pd
# Usage example:
# hamiltonian = np.array([[1,0.2,0.1],
#                         [0,  2,  0],
#                         [0.1,0.3,3]])

hamiltonian = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])
hamiltonian = (hamiltonian+hamiltonian.T)/2
physical_hilbert_space_dim = hamiltonian.shape[0]

# exact quantities
exact_energies, orbital_coeffs = np.linalg.eigh(hamiltonian)
exact_density_mats  = []
for i in range(len(exact_energies)):
    orbital_choice = i
    orbital = orbital_coeffs[:,orbital_choice]
    D_exact = np.outer(orbital,orbital)
    exact_density_mats.append(D_exact)


H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde_mat = H_tilde.copy()

H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)

times = [100,1000,10000]
stepsize = 0.1

for time in times:
    # Use IVP solve  
    prop_time, t_0_t,t_ai_t =bz.de_time_solver(T_init,time,stepsize,H_tilde)
    prop_acf = np.exp(np.array(t_0_t)).flatten()
    
    opt_freq,guess_freq = sp.peak_detector(prop_time,prop_acf,peak_height_minimum=.0075,energy_threshold_ratio=0.001)
    paired_idx, leftover_opt_idx,leftover_exact_idx = bz.greedy_pair(opt_freq,exact_energies)
    
    fft_ordered_energies = [guess_freq[pair_idx[0]] for pair_idx in paired_idx]
    opt_ordered_energies = [opt_freq[pair_idx[0]] for pair_idx in paired_idx]
    
    exact_ordered_energies = [exact_energies[pair_idx[1]] for pair_idx in paired_idx]
    exact_ordered_density_mats = [exact_density_mats[pair_idx[1]] for pair_idx in paired_idx]

    data = {'exact energy': exact_ordered_energies,}
    result_methods = ['EX','FFT','OPT']
    energies = [exact_ordered_energies,fft_ordered_energies,opt_ordered_energies] 

    for i,result_method in enumerate(result_methods):    
        # Errors to be collected 
        extracted_density_errors = []
        CC_energy_errors = []
        Retrieved_energy_errors = []
        
        for idx, val in enumerate(energies[i]):
            Extracted_T_ai, _  = bz.ft_t_ai_amplitude_calculator(val,prop_time,t_0_t.flatten(),t_ai_t)
            Coupled_cluster_energy = bz.energy_eqaution(Extracted_T_ai,H_tilde)
            extracted_density_mat = bz.retrieve_physical_density_matrix(hamiltonian,Extracted_T_ai)
            
            density_error = np.max(np.abs(extracted_density_mat-exact_ordered_density_mats[idx]))
            CC_energy_error = np.abs(Coupled_cluster_energy-exact_ordered_energies[idx])
            Retrieved_energy_error = np.abs(val-exact_ordered_energies[idx])
            
            extracted_density_errors.append(density_error)
            CC_energy_errors.append(CC_energy_error)
            Retrieved_energy_errors.append(Retrieved_energy_error)
            
        data[f'{result_method} Max density errors'] = extracted_density_errors
        data[f'{result_method} CC_energy error'] = CC_energy_errors
        data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
        
        
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./boltzman/results/Thermofield_time_prop_{time}.csv", index=False)
        

if plot_spectra := False:
    evals,evecs =  np.linalg.eigh(H_tilde_mat)

    intensities = (evecs[0,:])**2 
    ed_signals = []
    ed_signal = np.zeros(len(prop_time),dtype=complex)

    for idx, val in enumerate(evals):
        ed_signal += intensities[idx]*np.exp(-1j*val*prop_time)
        ed_signals.append(intensities[idx]*np.exp(-1j*val*prop_time))

    hbar = .6582119569
    time_fs = prop_time*hbar
    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(prop_time),time_fs[1]))
    spectra_tf_tdcc = np.abs(np.fft.fftshift(np.fft.fft(prop_acf)))
    spectra_ed_tdcc = np.abs(np.fft.fftshift(np.fft.fft(ed_signal)))


    # plot FFT for paper 
    fig, ax = plt.subplots()
    ax.plot(freq_range, spectra_tf_tdcc, label='CCS')

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, 1.1*ymax)

    for i, E in enumerate(energies):
        if i == 0:
            lab = 'Exact'
        else:
            lab = '_nolegend_'  # excluded from legend
        ax.axvline(E, color='r', linestyle=':', zorder=3, label=lab)

    ax.set_xlabel('Energy (eV)')
    ax.set_ylabel(r'$|C(\omega)|^2$ (arb. units)')
    ax.set_xlim(-5, 5)
    # ax.legend()
    plt.show()
