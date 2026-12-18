import numpy as np
import tdcc_utils_thesis as tdcc
import signal_process as sp
import matplotlib.pyplot as plt
import scipy as scp
from scipy.sparse.linalg import LinearOperator, gmres
import time as tm
import itertools as itool 
from collections import defaultdict

# hamiltonian corresponds to thermofield electronic calculations   
def random_symmetric_non_degenerate_int(n, int_min=-10, int_max=10, seed=None):
    '''
    Generate a random symmetric integer matrix of size n x n with non-degenerate eigenvalues.
    Entries are sampled uniformly from [int_min, int_max].
    '''
    import numpy as np
    rng = np.random.default_rng(seed)
    while True:
        # Sample random integers for upper triangle including diagonal
        A = rng.integers(int_min, int_max + 1, size=(n, n))
        # Force symmetry
        S = np.triu(A)
        S = S + S.T - np.diag(np.diag(S))
        eigs = np.linalg.eigvalsh(S)
        # Check for non-degeneracy (all eigenvalues are distinct)
        if np.all(np.abs(np.diff(np.sort(eigs))) > 1e-10):
            return S
    

hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

n_el = 1
hamiltonian_big = random_symmetric_non_degenerate_int(10,seed=1)
eig_vals,eig_vecs = np.linalg.eigh(hamiltonian_big)
energy_combos = itool.combinations(eig_vals,n_el)
indices_list = list(itool.combinations(range(len(eig_vals)), n_el))
energy_vals = [sum(item) for item in energy_combos]
len(energy_vals)
time = 10
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_big,n_el)
stepsize = 0.01

start = tm.time()
r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')
auto_tdcc = np.exp(np.array(r_t_0_t))
end = tm.time()
print(end-start)

breakpoint()
opt_peaks, guess_peaks = sp.peak_detector(r_time,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)




def pair_closest(A_list, B_list):
    A = np.array(A_list)
    B = np.array(B_list)
    distances = np.abs(A[:, None] - B[None,:])
    closest_idx = np.argmin(distances,axis=1)


    groups = defaultdict(list)
    for i, b_idx in enumerate(closest_idx):
        a_val = A[i]
        b_val = B[b_idx]
        diff = np.abs(a_val-b_val)
        groups[b_idx].append([a_val,b_val,diff])  # Or append i for indices
    
    return groups 

vf = pair_closest(guess_peaks,energy_vals)
vg = pair_closest(opt_peaks,energy_vals)


breakpoint()





print(time,'opt_freqs:',opt_peaks,'\n', 
      time,'guess_freqs:',guess_peaks)

