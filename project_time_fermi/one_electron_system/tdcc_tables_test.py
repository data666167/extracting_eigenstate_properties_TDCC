import numpy as np
import tdcc_utils as tdcc
import signal_processing_utils as spu
import pandas as pd

# Define hamiltonians

# hamiltonian_0  = np.array([[-20, 0.02],
#                         [ 0.02,10,]])

hamiltonian_0  = np.array([[-1, 2.1,0.52],
                        [ 2.1,2,0.02],
                        [ 0.52,0.02,3]])


# non themro field dependent 
n_el =2
hamiltonian_mat = hamiltonian_0.copy()
# damping = 1
timex = 200000
stepsize = 0.1


# propagate all signals 
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)
time, T_0, T_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,hamiltonian_dict,timex,stepsize,'DOP853')

# Eigenstate selection
# requires some manual work 
exact_eigenvalues = []
exact_density_matrices = []
exact_t_amps = []
### eigenstate selection
max_peak_energy,energies,freqs = tdcc.energy_finder(T_0,time)

opt_eigenvalues, guess_eigenvalues = spu.peak_detector(time,np.exp(T_0),peak_height_minimum=.0005,energy_threshold_ratio=0.026)
breakpoint()
for val in opt_eigenvalues:
    exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,val,thermofield=False)       
    exact_t_amps.append(tdcc.exact_t_amplitudes(canonical_orbits,n_el))
    exact_eigenvalues.append(exact_energy)
    exact_density_matrices.append(exact_density_mat)

t_amplitudes = 0
T_ai_err = []
for idx,vals in enumerate(exact_eigenvalues):
    T_ai, _ = tdcc.ft_t_ai_amplitude_calculator(val,time,T_0,T_ai_t)
    err = np.abs(T_ai-exact_t_amps[idx])
    T_ai_err.append(err)
breakpoint()
