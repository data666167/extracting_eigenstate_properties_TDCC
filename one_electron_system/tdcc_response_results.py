import numpy as np
import tdcc_utils as tdcc
import scipy as scp 
import matplotlib.pyplot as plt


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


def steep_decay_mask(n, decay_strength=3.0):
    '''
    Create an n x n mask with strong diagonal, and off-diagonals decaying steeply.
    The decay_strength parameter controls how rapidly off-diagonal values weaken.
    '''
    # (i, j) indices meshgrid
    idx = np.arange(n)
    mask = np.exp(-decay_strength * np.abs(idx[:, None] - idx[None, :]))
    return mask

n_orb = 10
n_el =5
damping = 0.5
time = 10000
stepsize = 0.1

hamiltonian = steep_decay_mask(n_orb,decay_strength=0.9)*random_symmetric_non_degenerate_int(n_orb,seed=2)
hamiltonian_mat = hamiltonian.copy()
breakpoint()
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)
r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')

auto_tdcc = np.exp(np.array(r_t_0_t))
D = []
for idx, val in enumerate(r_time): 
    D.append(tdcc.response_density_matrix(r_t_ai_t[idx],r_l_ia_t[idx]))
D = np.array(D)

# exact for reference state
x, y = np.linalg.eigh(hamiltonian_mat)

ref_configs = [y[i,:] for i in range(n_el)]

psi_0_og_basis = []
for i in ref_configs:
    psi_0_og_basis.append(y@i.flatten())
psi_0_og_basis = np.array(psi_0_og_basis).T 

auto = []
for idx,val in enumerate(r_time):
    psi_t = []
    for config in ref_configs:
        psi_t_h_basis = config*np.exp(-1j*x*val)
        psi_t_og_basis = y@psi_t_h_basis.flatten()
        psi_t.append(psi_t_og_basis)

    psi_t= np.array(psi_t)
    overlap_mat = psi_0_og_basis.T@psi_t.T
    auto.append(np.linalg.det(overlap_mat))
    
D_ex =[]
for idx,val in enumerate(r_time):
    D_n = 0
    for config in ref_configs:
        psi_t_h_basis = config*np.exp(-1j*x*val)
        psi_t_og_basis = y@psi_t_h_basis.flatten()
        D_n += np.outer(psi_t_og_basis,(psi_t_og_basis).conj())
    D_ex.append(D_n)


D_ref = np.zeros(hamiltonian_mat.shape)
for i in range(n_el):
    D_ref[i,i] += 1

# # marcels way
# np.ones(n_el) 
# D_0 = np.array([[1,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]])
# D_1 = np.array([[0,0,0,0,0],[0,1,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]])
# D_2 = np.array([[0,0,0,0,0],[0,0,0,0,0],[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0]])
U  = scp.linalg.expm(-1j*hamiltonian_mat*r_time[100])
U_dagger = U.conj().T
# works = U@D_ref@U_dagger+U@D_1@U_dagger+U@D_2@U_dagger
# correct_density_expr = np.einsum('pr,rs,sq->pq',U,(D_0+D_1+D_2),U_dagger)
# correct_density_expr = U@(D_0+D_1+D_2)@U_dagger.T
doesnt_work = U@D_ref@U_dagger
marcel_result= U@D_ref@U_dagger
error_100 = np.average(np.abs(D[100]-doesnt_work))
# D_ = D_0+D_1+D_2


# freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(r_time),r_time[1]))
# spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
# spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(auto)))
# plt.title(r'autocorrelation of response state survival amplitude')
# plt.plot(r_time,np.exp(r_t_0_t),label='tdcc')
# # plt.plot(freq_range,spectra_ex,'r--',label='exact')
# # plt.xlim(-10, 10)
# plt.show()

freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(r_time),r_time[1]))
spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(auto)))
plt.title(r'Spectra of response state survival amplitude')
plt.plot(freq_range,spectra_reg,label='tdcc')
plt.plot(freq_range,spectra_ex,'r--',label='exact')
plt.xlim(-10, 10)
plt.show()

exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,-4,thermofield=False)

breakpoint()

exact_t_amp = tdcc.exact_t_amplitudes(canonical_orbits,n_el)
if n_el == 1:
    exact_l_amp = tdcc.build_Hbar(hamiltonian_dict,exact_t_amp,n_el,exact_energy)[1]

r_t_ai, r_l_ia = tdcc.ft_t_ai_amplitude_calculator(exact_energy,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)

l_opt = tdcc.l_amp_optimization(hamiltonian_dict,exact_t_amp,r_l_ia,1)

tdcc.L_stationary_cond(hamiltonian_dict,exact_t_amp,exact_l_amp)

# density_T_amp = tdcc.thermofield_density_matrix(tf_t_ai,n_p) 
density_L_amp = tdcc.response_density_matrix(r_t_ai,r_l_ia)

# rel_err_thermo = np.average(np.abs((density_T_amp - exact_density_mat)/exact_density_mat)) 
rel_err_L = np.average(np.abs((density_L_amp - exact_density_mat)/exact_density_mat))



breakpoint()
