import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import signal_processing.signal_process as sp
from . import tdcc_utils as tdcc
from . import diagonalization as diag
import pandas as pd
import time as tm
from math import factorial

hamiltonian = {}
hamiltonian[(0,0)] = 0
hamiltonian[(1,0)] = np.array([2])  
hamiltonian[(1,1)] = np.array([[2]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[0]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

single_mode_basis_size = 200
eigvals,vecs = diag.exact_diagonalization_1_mode(hamiltonian,single_mode_basis_size)
table_of_eigvecs = np.vstack([eigvals,vecs])
num_c_amps = 5
num_eigvals = 5
_,exact_ci_amps = tdcc.construct_1d_config(table_of_eigvecs,number_config_amps=num_c_amps,eigenvalue_range=num_eigvals)
exact_ci_eigvals = eigvals[:num_eigvals]

 
times = [100,1000,10000]
# this test uses the exact eigenvalues 
for time in times:
    t = np.arange(0,time,0.01)
    prop_time,t_0_t,t_i_t,t_ij_t,hamiltonian_used,coeffs = tdcc.time_solver(hamiltonian,t)
    prop_acf = np.exp(t_0_t)
    data = {}
    
    for idx, val in enumerate(exact_ci_eigvals):
        extracted_c_amp = tdcc.extract_1d_ci_amps_t_amps(val,num_c_amps,t,t_0_t,t_i_t)
        reference_c_amp = exact_ci_amps[idx]
        ci_amp_error = np.abs(extracted_c_amp-reference_c_amp)
        data[f'eigenvalue: {val}'] = ci_amp_error
        # breakpoint()
    
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./bosons/results/Regular_1d_time_prop_{time}.csv", index=False)
    
    

# breakpoint()