import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import signal_processing.signal_process as sp
from . import tdcc_utils as tdcc
from . import diagonalization as diag
import pandas as pd
import time as tm


ref_hamiltonian = {}
ref_hamiltonian[(0,0)] = 1
ref_hamiltonian[(1,0)] = np.array([.8,.2])  
ref_hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
ref_hamiltonian[(2,0)] = np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

ref_hamiltonian[(0,1)] = ref_hamiltonian[(1,0)].conj().copy()  
ref_hamiltonian[(0,2)] = ref_hamiltonian[(2,0)].conj().copy()

single_mode_basis_size = 50
if initial_calculation := False: 
    eigvals,vecs = diag.exact_diagonalization_2_mode(ref_hamiltonian,single_mode_basis_size)
    # for storage
    table_of_eigvecs = np.vstack([eigvals,vecs])
    np.savez(f'./bosons/results/stored_eig_info_single_basis_{single_mode_basis_size}',table_of_eigvecs)
else:
    table_of_eigvecs = np.load(f'./bosons/results/stored_eig_info_single_basis_{single_mode_basis_size}.npz')['arr_0']
    
exact_eigenvalues,exact_t1_amplitudes,exact_t2_amplitudes = tdcc.construct_2d_T_amps_config(table_of_eigvecs,
                                                                                  single_mode_basis_size)

# CC hamiltonian and hamiltonian equations are normal ordered 
# the doubles components need to be multiplied by 2 since the reference hamiltonian 
# nor eqautions used for referenced values are not normal ordered 
cc_hamiltonian = {}
cc_hamiltonian[(0,0)] = 1
cc_hamiltonian[(1,0)] = np.array([.8,.2])  
cc_hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
cc_hamiltonian[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

cc_hamiltonian[(0,1)] = cc_hamiltonian[(1,0)].conj().copy()  
cc_hamiltonian[(0,2)] = cc_hamiltonian[(2,0)].conj().copy()

times = [100,1000,10000]
for time in times:
    t = np.arange(0,time,0.01)
    prop_time,t_0_t,t_i_t,t_ij_t,hamiltonian_used,coeffs = tdcc.time_solver(cc_hamiltonian,t)
    prop_acf = np.exp(t_0_t)

    # demonstrating we get the correct autocorrelation function
    if demonstration := False:
        intensities = np.abs(table_of_eigvecs[1,:]**2)

        phases = np.outer(exact_energies, t)
        signal_components = ((intensities[:,None])) * np.exp(-1j * phases)
        signal = signal_components.sum(axis=0)

        plt.plot(prop_time,prop_acf.real)
        plt.plot(prop_time,prop_acf.imag)
        plt.plot(t,signal.real,'--')
        plt.plot(t,signal.imag,'--')
        plt.show()

        plt.plot(np.abs(prop_acf.real-signal.real))
        plt.plot(np.abs(prop_acf.imag-signal.imag))
        plt.show()

    opt_freq,guess_freq = sp.peak_detector(prop_time,prop_acf,peak_height_minimum=.00005,energy_threshold_ratio=0.001)
    paired_idx, leftover_opt_idx,leftover_exact_idx = tdcc.greedy_pair(opt_freq,exact_eigenvalues)

    # ordered paired energy 
    fft_ordered_energies = [guess_freq[pair_idx[0]] for pair_idx in paired_idx]
    opt_ordered_energies = [opt_freq[pair_idx[0]] for pair_idx in paired_idx]
    exact_ordered_energies = [exact_eigenvalues[pair_idx[1]] for pair_idx in paired_idx]
    exact_ordered_t1_amps = [exact_t1_amplitudes[pair_idx[1]] for pair_idx in paired_idx]
    exact_ordered_t2_amps = [exact_t2_amplitudes[pair_idx[1]] for pair_idx in paired_idx]
    

    data = {'exact energy': exact_ordered_energies,}
    result_methods = ['EX','FFT','OPT']
    energies = [exact_ordered_energies,fft_ordered_energies,opt_ordered_energies] 

    for i,result_method in enumerate(result_methods):    
        # Errors to be collected 
        extracted_t1_errors = []
        extracted_t2_errors = []
        CC_energy_errors = []
        Retrieved_energy_errors = []
        
        for idx, val in enumerate(energies[i]):
            # Extract values 
            extracted_t1, extracted_t2, Coupled_cluster_energy = tdcc.eigenstate_t_amp_extractor(val,cc_hamiltonian,prop_time,t_0_t,t_i_t,t_ij_t)
            
            # Error
            CC_energy_error = np.abs(Coupled_cluster_energy-exact_ordered_energies[idx])
            Retrieved_energy_error = np.abs(val-exact_ordered_energies[idx])
            extracted_t1_error = np.max(np.abs(extracted_t1-exact_ordered_t1_amps[idx]))
            extracted_t2_error = np.max(np.abs(extracted_t2-exact_ordered_t2_amps[idx]))
            
            extracted_t1_errors.append(extracted_t1_error) 
            extracted_t2_errors.append(extracted_t2_error) 
            CC_energy_errors.append(CC_energy_error)
            Retrieved_energy_errors.append(Retrieved_energy_error)
            
                        
        data[f'{result_method} Max t1 error'] = extracted_t1_errors
        data[f'{result_method} Max t2 error'] = extracted_t2_errors
        data[f'{result_method} CC_energy error'] = CC_energy_errors
        data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
            
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./bosons/results/Regular_2d_time_prop_{time}.csv", index=False)

if plot_spectra := False:

    exact_energies = table_of_eigvecs[0,:]
    freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(prop_time),prop_time[1]))
    spectra = np.abs(np.fft.fftshift(np.fft.fft(prop_acf)))
    # plt.plot(freq_range,spectra,label='Exact')
    # plt.vlines(bg_eigenstate_energies,0,np.max(spectra)*1.1,colors='r')
    # plt.xlabel('Energy (eV)')
    # plt.ylabel('$|C(\omega)|^2$ (arb. units)')
    # plt.legend()
    # plt.xlim(-7, 7)
    # plt.show()

    plt.plot(freq_range,spectra,label='Exact')
    plt.vlines(exact_energies,0,np.max(spectra)*1.1,colors='r')
    plt.xlabel('Energy (eV)')
    plt.ylabel('$|C(\omega)|^2$ (arb. units)')
    plt.legend()
    plt.xlim(-7, 7)
    plt.show()
    breakpoint()
