import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import signal_processing.signal_process as sp
from . import tdcc_utils as tdcc
from . import diagonalization as diag
import pandas as pd
import time as tm

# TDCC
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

time = 10000
t = np.arange(0,time,0.01)

# prop_time,t_0_t,t_i_t,t_ij_t,hamiltonian_used,coeffs = tdcc.time_solver(cc_hamiltonian,t)
# prop_acf = np.exp(t_0_t)

# exact_energies = table_of_eigvecs[0,:]
# freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(prop_time),prop_time[1]))
# spectra = np.abs(np.fft.fftshift(np.fft.fft(prop_acf)))

# plt.plot(freq_range,spectra,label='Exact')
# plt.vlines(exact_energies,0,np.max(spectra)*1.1,colors='r',linestyles='dotted')
# plt.xlabel('Energy (eV)')
# plt.ylabel('$|C(\omega)|$ (arb. units)')
# # plt.legend()
# plt.xlim(-7, 7)
# plt.show()

# thermal     
Z,U_alt,alpha,dmat,d2mat = tdcc.general_solution(hamiltonian=ref_hamiltonian,beta=[0.1,1])
init_density_dict = {(0,0):Z[0],
              (1,0):alpha,
              (0,1):alpha,
              (1,1):dmat[0],
              (2,0):d2mat[0],
              (0,2):d2mat[0]}

# thermofield
beta = 10
thermo_prop_time,thermo_t_0_t,thermo_t_i_t,thermo_t_ij_t,thermofield_hamiltonian,bg_coeffs = tdcc.time_solver(cc_hamiltonian,
                                                                    t,
                                                                    ref_temp=beta,
                                                                    thermofield=True,
                                                                    init_d=init_density_dict)
thermo_prop_acf = np.exp(thermo_t_0_t)

thermo_freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(thermo_prop_time),thermo_prop_time[1]))
thermo_spectra = np.abs(np.fft.fftshift(np.fft.fft(thermo_prop_acf)))

# plt.plot(freq_range,spectra,label='Exact')
# # plt.vlines(exact_energies,0,np.max(spectra)*1.1,colors='r')
# plt.xlabel('Energy (eV)')
# plt.ylabel('$|C(\omega)|$ (arb. units)')
# # plt.legend()
# plt.xlim(-7, 7)
# plt.show()

# tnoe
temp = 0.5
tnoe_prop_time,tnoe_density_mats = tdcc.time_solver_TNOE_reference_non_DHO(cc_hamiltonian,
                                                            t,
                                                            init_d=init_density_dict,
                                                            ref_temp=temp)


tnoe_freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(tnoe_prop_time),tnoe_prop_time[1]))
tnoe_spectra = np.abs(np.fft.fftshift(np.fft.fft(tnoe_density_mats['acf'])))

plt.plot(thermo_freq_range,thermo_spectra,label='Exact')
plt.plot(tnoe_freq_range,tnoe_spectra,':',label='Exact')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|$ (arb. units)')
plt.xlim(-7, 7)
plt.show()

