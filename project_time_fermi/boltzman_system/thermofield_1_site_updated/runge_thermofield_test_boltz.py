import numpy as np
import matplotlib.pyplot as plt
import _thermofield_boltz_funcs as bz
# import scienceplots
# plt.style.use('science')


# hamiltonian = np.array([[7,9,2,5],[0,2,3,5],[0,0,3,2],[0,0,2,2]]) # good 
# hamiltonian = np.array([[7,9,7],[1,0,2],[8,2,3]]) # good
# hamiltonian = np.array([[7,9,1,9],[0,2,1,6],[9,0,9,2],[1,3,6,2]]) # bad
# hamiltonian = np.array([[7,9,1,9,0],[0,2,1,6,8],[9,0,9,2,1],[1,3,6,2,7],[12, 2, 4,1,15]]) # bad

# hamiltonian = (hamiltonian+hamiltonian.T)/2
# vals, vecs = np.linalg.eigh(hamiltonian)

# # this to ensure all plots look good 
# diag_new = np.diag(vals - np.min(vals))
# hamiltonian = vecs@diag_new@vecs.T

def random_symmetric_non_degenerate(n, seed=None):
    '''Generate a random real symmetric matrix of size n x n with non-degenerate eigenvalues.'''
    import numpy as np
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(size=(n, n))
        S = (A + A.T) / 2
        eigs = np.linalg.eigvalsh(S)
        # Check for non-degeneracy (all eigenvalues are distinct)
        if np.all(np.abs(np.diff(np.sort(eigs))) > 1e-10):
            return S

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

# Usage example:
hamiltonian = random_symmetric_non_degenerate_int(10,seed=3)
breakpoint()
physical_hilbert_space_dim = hamiltonian.shape[0]

beta_ex, int_eng_anal, occ_anal, Z_anal = bz.analytic_results_boltzmann(0.1,200,hamiltonian)

# Use IVP solve  
H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)
beta_tf, partition_results,t_ai_t =bz.de_solver(T_init,0.1,200,.01,H_tilde)

# Calculate thermofield internal energy 
U_t =[]
breakpoint()
for i in range(len(beta_tf)):
    U = (np.trace(H_tilde['h_ij']) +  (np.einsum('ia,ai->',H_tilde['h_ia'],t_ai_t[i])))
    U_t.append(U)

# beta_tf = 1/beta_tf
beta_ex = beta_ex
breakpoint()
entropy_thermo = np.log(partition_results.flatten()*physical_hilbert_space_dim) + np.array(U_t)*beta_tf
entropy_anal = np.log(Z_anal) + int_eng_anal*beta_ex

Helmholtz_energy_anal =  -(1/beta_ex)*np.log(Z_anal)
Helmholtz_energy_thermo = -(1/beta_tf)*np.log(partition_results.flatten()*physical_hilbert_space_dim)
# alt_helm = int_eng_anal - beta_ex*entropy_anal
# breakpoint()    

# Create a figure with 2 subplots (1 row, 2 columns)
fig, axs = plt.subplots(4, 1,sharex=True,figsize=(8,10))

# --- First subplot: Internal Energy ---
axs[0].plot(beta_tf, np.log(partition_results.flatten()*physical_hilbert_space_dim),label='Thermofield CCS')
axs[0].plot(beta_ex, np.log(Z_anal),'rx',label='ED',markevery=5)
axs[0].set_ylabel(r'$\log(Z)$')
axs[0].set_ylim(0, 15)
# axs[0].set_ylim(0, (partition_results.flatten()*physical_hilbert_space_dim)[100])
axs[0].tick_params(axis='both', which='major', labelsize=12)

#
axs[1].plot(beta_tf, U_t,label='Thermofield CCS')
axs[1].plot(beta_ex, int_eng_anal,'rx',label='ED',markevery=5)
axs[1].set_ylabel(r'U',)
axs[1].tick_params(axis='both', which='major', labelsize=12)

# --- Third subplot: helmholtz ---
axs[2].plot(beta_tf, Helmholtz_energy_thermo)
axs[2].plot(beta_ex,Helmholtz_energy_anal,'rx',markevery=5)
axs[2].set_ylabel(r'F',)
axs[2].tick_params(axis='both', which='major', labelsize=12)

# --- Second subplot: entropy ---
axs[3].plot(beta_tf, entropy_thermo,label="Thermofield CCS")
axs[3].plot(beta_ex, entropy_anal,'rx',label="ED",markevery=5)
axs[3].set_ylabel(r'S/kb',)
axs[3].tick_params(axis='both', which='major', labelsize=12)
axs[3].set_xlabel(r'$\beta$ eV$^{-1}$')
axs[3].set_xlim(0, .5)


plt.show()
# plt.savefig(f"boltzman_system/thermofield_1_site_updated/TH_boltz_thermo_all.png",dpi=600)
breakpoint()


