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

t = np.arange(0,1000,0.01)
prop_time,t_0_t,t_i_t,t_ij_t,hamiltonian_used,coeffs = tdcc.time_solver(cc_hamiltonian,
                                                                        t,
                                                                        ref_temp=10,
                                                                        thermofield=True,
                                                                        init_d=init_density_dict)
acf = np.exp(t_0_t)
# opt_freq,guess_freq = sp.peak_detector(prop_time,acf,peak_height_minimum=.0075,energy_threshold_ratio=0.001)

# extract energy eigenstates 
# err_d1 = []
# err_d_1 = []
# err_d1_1 = []
# err_d2 = []
# err_d_2 = []
for idx, i in enumerate(bg_eigenstate_energies[:10]):
    extracted_t1, extracted_t2, Coupled_cluster_energy = tdcc.eigenstate_t_amp_extractor(i,hamiltonian_used,prop_time,t_0_t,t_i_t,t_ij_t)
    tf_z,tf_d1,tf_d_1,tf_d1_1,tf_d2,tf_d_2 = tdcc.eigenstate_density_mat_comp(0,extracted_t1,extracted_t2,coeffs)
    
    print(f'exact energy: {i}')
    print(f'diff for d^i eigvalue {i}:',np.max(np.abs(tf_d1-bg_density_dicts[idx][(1,0)])))
    print(f'diff for d_i eigvalue {i}:',np.max(np.abs(tf_d_1-bg_density_dicts[idx][(1,0)])))
    print(f'diff for d^i_j eigvalue {i}:',np.max(np.abs(tf_d1_1-bg_density_dicts[idx][(1,1)])))
    print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d2-bg_density_dicts[idx][(2,0)])))
    print(f'diff for d_ij eigvalue {i}:',np.max(np.abs(tf_d_2-bg_density_dicts[idx][(2,0)])))
    print(f'coupled cluster energy error eigvalue {i}:',np.abs(Coupled_cluster_energy-i))
    print('************************************')


breakpoint()
# plotting for figures 
hbar = 1
exact_energies = table_of_eigvecs[0,:]
freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(prop_time),prop_time[1]))
spectra = np.abs(np.fft.fftshift(np.fft.fft(acf)))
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