import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import signal_processing.signal_process as sp
from . import tdcc_utils as tdcc
from . import diagonalization as diag
import pandas as pd
import time as tm
import itertools as it

# modify function for tnoe propagation for function f 
# use signal processing grab eigenvalues to compare against bogoliubov method 
# to construct exact eigenvalues and eigenstate density matrices 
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

# exact results 
# retrieve saved results 
single_mode_basis_size = 50
if initial_calculation := False: 
    eigvals,vecs = diag.exact_diagonalization_2_mode(ref_hamiltonian,single_mode_basis_size)
    # for storage
    table_of_eigvecs = np.vstack([eigvals,vecs])
    np.savez(f'./bosons/results/stored_eig_info_single_basis_{single_mode_basis_size}',table_of_eigvecs)
else:
    table_of_eigvecs = np.load(f'./bosons/results/stored_eig_info_single_basis_{single_mode_basis_size}.npz')['arr_0']

# retrieve bogoliubov constructed exact results   
bg_vacuum,bg_freqs,linear_term,U,V = tdcc.exact_hamiltonian_components(ref_hamiltonian)
N = np.eye(2,2)
bg_basis_size = 10 

bg_density_dicts  = []
bg_eigenstate_energies = []
bg_density_mat_retrieved_energies = [] 
for omega_1, omega_2 in it.product(range(bg_basis_size),range(bg_basis_size)):
    bg_eigenstate_energy = bg_vacuum + bg_freqs[0]*omega_1 +  bg_freqs[1]*omega_2
    # bg mode occupation 
    N[0,0] = omega_1
    N[1,1] = omega_2
    bg_density_dict = {}

    bg_density_dict[(1,0)], bg_density_dict[(1,1)], bg_density_dict[(2,0)] = tdcc.exact_density_matrix(N,linear_term,U,V)

    bg_density_mat_retrieved_energy = (ref_hamiltonian[0,0] + np.sum(ref_hamiltonian[(1,0)]*bg_density_dict[(1,0)]
        +ref_hamiltonian[(0,1)]*bg_density_dict[(1,0)]) + np.sum(bg_density_dict[(2,0)]*ref_hamiltonian[(2,0)]
        +bg_density_dict[(2,0)]*ref_hamiltonian[(0,2)] + bg_density_dict[(1,1)]*ref_hamiltonian[(1,1)]))
    
    bg_density_dicts.append(bg_density_dict)
    bg_eigenstate_energies.append(bg_eigenstate_energy)
    bg_density_mat_retrieved_energies.append(bg_density_mat_retrieved_energy)
    
if check_bg_density_mats := False:
    exact_energies = table_of_eigvecs[0,:]
    paired_idx, leftover_opt_idx,leftover_exact_idx = tdcc.greedy_pair(bg_eigenstate_energies,exact_energies)
    for pair_idx in paired_idx:
        bg_eigenstate_energy = bg_eigenstate_energies[pair_idx[0]]
        bg_density_mat_retrieved_energy = bg_density_mat_retrieved_energies[pair_idx[0]]
        exact_energy = exact_energies[pair_idx[1]]
        print('check bogoliubov energy error: ',np.abs(bg_eigenstate_energy-exact_energy))
        print('check bogoliubov density matrix energy error: ',np.abs(bg_density_mat_retrieved_energy-exact_energy))

    print('*********************')

Z,U_alt,alpha,dmat,d2mat = tdcc.general_solution(hamiltonian=ref_hamiltonian,beta=[0.1,1])
init_density_dict = {(0,0):Z[0],
              (1,0):alpha,
              (0,1):alpha,
              (1,1):dmat[0],
              (2,0):d2mat[0],
              (0,2):d2mat[0]}

times = [100]
for time in times:
    t = np.arange(0,time,0.01)
    
    prop_time,t_0_t,t_i_t,t_ij_t,thermofield_hamiltonian,bg_coeffs = tdcc.time_solver(cc_hamiltonian,
                                                                        t,
                                                                        ref_temp=10,
                                                                        thermofield=True,
                                                                        init_d=init_density_dict)
    prop_acf = np.exp(t_0_t)
    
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
    
    opt_freq,guess_freq = sp.peak_detector(prop_time,prop_acf,peak_height_minimum=.0075,energy_threshold_ratio=0.001)
    paired_idx, leftover_opt_idx,leftover_exact_idx = tdcc.greedy_pair(opt_freq,bg_eigenstate_energies)
    
    # ordered quantities energy 
    fft_ordered_energies = [guess_freq[pair_idx[0]] for pair_idx in paired_idx]
    opt_ordered_energies = [opt_freq[pair_idx[0]] for pair_idx in paired_idx]
    exact_ordered_energies = [bg_eigenstate_energies[pair_idx[1]] for pair_idx in paired_idx]
    exact_ordered_density_dicts = [bg_density_dicts[pair_idx[1]] for pair_idx in paired_idx]
    
    
    data = {'exact energy': exact_ordered_energies,}
    result_methods = ['EX','FFT','OPT']
    energies = [exact_ordered_energies,fft_ordered_energies,opt_ordered_energies] 

    for i,result_method in enumerate(result_methods):    
        # Errors to be collected 
        extracted_di_errors = []
        extracted_dij_errors = []
        extracted_d_i_errors = []
        extracted_d_ij_errors = []
        extracted_di_j_errors = []
        CC_energy_errors = []
        Retrieved_energy_errors = []
        
        for idx, val in enumerate(energies[i]):
            extracted_t1, extracted_t2, Coupled_cluster_energy = tdcc.eigenstate_t_amp_extractor(val,thermofield_hamiltonian,prop_time,t_0_t,t_i_t,t_ij_t)
            extracted_density_dict = tdcc.thermofield_eigenstate_density_mat(0,extracted_t1,extracted_t2,bg_coeffs)                
                            
            extracted_di_error = np.max(np.abs(extracted_density_dict[(1,0)] - exact_ordered_density_dicts[idx][(1,0)]))  
            extracted_dij_error = np.max(np.abs(extracted_density_dict[(2,0)] - exact_ordered_density_dicts[idx][(2,0)])) 
            extracted_d_i_error = np.max(np.abs(extracted_density_dict[(0,1)] - exact_ordered_density_dicts[idx][(1,0)])) 
            extracted_d_ij_error = np.max(np.abs(extracted_density_dict[(0,2)] - exact_ordered_density_dicts[idx][(2,0)])) 
            extracted_di_j_error = np.max(np.abs(extracted_density_dict[(1,1)] - exact_ordered_density_dicts[idx][(1,1)])) 
            Retrieved_energy_error = (np.abs(val-exact_ordered_energies[idx])) 
            CC_energy_error = np.abs(Coupled_cluster_energy-exact_ordered_energies[idx])
                   
            extracted_di_errors.append(extracted_di_error)
            extracted_dij_errors.append(extracted_dij_error)
            extracted_d_i_errors.append(extracted_d_i_error)
            extracted_d_ij_errors.append(extracted_d_ij_error)
            extracted_di_j_errors.append(extracted_di_j_error)
            CC_energy_errors.append(CC_energy_error)
            Retrieved_energy_errors.append(Retrieved_energy_error)
        
        
        data[f'{result_method} Max d^i error'] = extracted_di_errors
        data[f'{result_method} Max d^ij error'] = extracted_dij_errors
        data[f'{result_method} Max d_i error'] = extracted_d_i_errors
        data[f'{result_method} Max d_ij error'] = extracted_d_ij_errors
        data[f'{result_method} Max d^i_j error'] = extracted_di_j_errors
        data[f'{result_method} CC_energy error'] = CC_energy_errors
        data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
            
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./finite_tempreture_checks/bosons/results/Thermofield_2d_time_prop_{time}.csv", index=False)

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