import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import signal_processing.signal_process as sp
from . import tdcc_utils as tdcc
from . import thermodynamic_utils as th
from . import diagonalization as diag
import pandas as pd
import time as tm
import itertools as it

ref_hamiltonian = {}
ref_hamiltonian[(0,0)] = 1
ref_hamiltonian[(1,0)] = np.array([.8,.2])  
ref_hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
ref_hamiltonian[(2,0)] = 0*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)
ref_hamiltonian[(0,1)] = ref_hamiltonian[(1,0)].conj().copy()  
ref_hamiltonian[(0,2)] = ref_hamiltonian[(2,0)].conj().copy()

cc_hamiltonian = {}
cc_hamiltonian[(0,0)] = 1
cc_hamiltonian[(1,0)] = np.array([.8,.2])  
cc_hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)                                
cc_hamiltonian[(2,0)] = 0*2*np.array([[.01, .08],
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
    np.savez(f'./bosons/results/harmonic_stored_eig_info_single_basis_{single_mode_basis_size}',table_of_eigvecs)
else:
    table_of_eigvecs = np.load(f'./bosons/results/harmonic_stored_eig_info_single_basis_{single_mode_basis_size}.npz')['arr_0']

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

betas= [1,2,5,100]

for beta in betas:
    # initial high temperature density matrix
    beta_range = np.linspace(0.1,beta,100)
    Z,U_alt,alpha,dmat,d2mat = tdcc.general_solution(hamiltonian=ref_hamiltonian,beta=beta_range)
    exact_init_density_dict = {(0,0):Z[0],
                (1,0):alpha,
                (0,1):alpha,
                (1,1):dmat[0],
                (2,0):d2mat[0],
                (0,2):d2mat[0]}

    dho_init_dense_dict = th.DHO_density_matrix(cc_hamiltonian,beta_range[0])
    beta_ref = 1/10 
    dho_tnoe_beta,dho_tnoe_U,dho_tnoe_Z,dho_tnoe_diag_d_i_j,dho_tnoe_density_dict = th.thermal_solver_TNOE_non_DHO(cc_hamiltonian,time_range=beta_range,ref_temp=beta_ref,init_d=dho_init_dense_dict)

    init_density_dict = {(0,0): dho_tnoe_density_dict[(0,0)][-1], 
                        (1,0): dho_tnoe_density_dict[(1,0)][-1],
                        (0,1): dho_tnoe_density_dict[(0,1)][-1],
                        (1,1): dho_tnoe_density_dict[(1,1)][-1],
                        (2,0): dho_tnoe_density_dict[(2,0)][-1],
                        (0,2): dho_tnoe_density_dict[(0,2)][-1],
    }

    #  This uses the better density matrices
    init_density_dict[(1,1)] -= np.outer(init_density_dict[(0,1)],init_density_dict[(1,0)]).T
    init_density_dict[(1,1)] += np.outer(init_density_dict[(0,1)],init_density_dict[(0,1)])
    print('beta:',beta_range[-1],'init_alpha',np.abs(init_density_dict[(0,1)]-alpha))
    print('beta:',beta_range[-1],'init_alpha',np.abs(init_density_dict[(1,1)]-dmat[-1]))

    init_density_dict[(1,0)] = init_density_dict[(0,1)].copy()

    times = [100,1000,10000]
    temp = 0.5
    for time in times:
        t = np.arange(0,time,0.01)
        
        prop_time,tnoe_density_mats = tdcc.time_solver_TNOE_reference_non_DHO(cc_hamiltonian,
                                                                    t,
                                                                    init_d=init_density_dict,
                                                                    ref_temp=temp)
        
        exact_energies = table_of_eigvecs[0,:]
        freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(prop_time),prop_time[1]))
        spectra = np.abs(np.fft.fftshift(np.fft.fft(tnoe_density_mats['acf'])))
        # plt.plot(freq_range,spectra,label='Exact')
        # plt.vlines(bg_eigenstate_energies,0,np.max(spectra)*1.1,colors='r')
        # plt.xlabel('Energy (eV)')
        # plt.ylabel('$|C(\omega)|^2$ (arb. units)')
        # plt.legend()
        # plt.xlim(-7, 7)
        # plt.show()

        # plt.plot(freq_range,spectra,label='Exact')
        # plt.vlines(exact_energies,0,np.max(spectra)*1.1,colors='r')
        # plt.xlabel('Energy (eV)')
        # plt.ylabel('$|C(\omega)|^2$ (arb. units)')
        # plt.legend()
        # plt.xlim(-7, 7)
        # plt.show()
        # breakpoint()
        opt_freq,guess_freq = sp.peak_detector(prop_time,tnoe_density_mats['acf'],peak_height_minimum=.0075,energy_threshold_ratio=0.001)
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
            Retrieved_energy_errors = []
            
            for idx, val in enumerate(energies[i]):
                    
                extracted_density_dict = tdcc.tnoe_eigenstate_density_mat(prop_time,tnoe_density_mats,val)
                
                extracted_di_error = np.max(np.abs(extracted_density_dict[(1,0)] - exact_ordered_density_dicts[idx][(1,0)]))  
                extracted_dij_error = np.max(np.abs(extracted_density_dict[(2,0)] - exact_ordered_density_dicts[idx][(2,0)])) 
                extracted_d_i_error = np.max(np.abs(extracted_density_dict[(0,1)] - exact_ordered_density_dicts[idx][(1,0)])) 
                extracted_d_ij_error = np.max(np.abs(extracted_density_dict[(0,2)] - exact_ordered_density_dicts[idx][(2,0)])) 
                extracted_di_j_error = np.max(np.abs(extracted_density_dict[(1,1)] - exact_ordered_density_dicts[idx][(1,1)])) 
                Retrieved_energy_error = (np.abs(val-exact_ordered_energies[idx])) 
                    
                extracted_di_errors.append(extracted_di_error)
                extracted_dij_errors.append(extracted_dij_error)
                extracted_d_i_errors.append(extracted_d_i_error)
                extracted_d_ij_errors.append(extracted_d_ij_error)
                extracted_di_j_errors.append(extracted_di_j_error)
                Retrieved_energy_errors.append(Retrieved_energy_error)
            
            
            data[f'{result_method} Max d^i error'] = extracted_di_errors
            data[f'{result_method} Max d^ij error'] = extracted_dij_errors
            data[f'{result_method} Max d_i error'] = extracted_d_i_errors
            data[f'{result_method} Max d_ij error'] = extracted_d_ij_errors
            data[f'{result_method} Max d^i_j error'] = extracted_di_j_errors
            data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
                
        csv_df = pd.DataFrame(data)
        csv_df.to_csv(f"./bosons/results/Tnoe_2d_time_prop_harmonic_hamiltonian_{time}_beta_{temp}_init_DHO_{int(beta_range[-1])}_approx.csv", index=False)

if plot_spectra := False:

    exact_energies = table_of_eigvecs[0,:]
    freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(prop_time),prop_time[1]))
    spectra = np.abs(np.fft.fftshift(np.fft.fft(tnoe_density_mats['acf'])))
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
