import numpy as np
import matplotlib.pyplot as plt
import test_thermofield_boltz_funcs as bz
# import scienceplots
# plt.style.use('science')


# hamiltonian = np.array([[7,9,2,5],[0,2,3,5],[0,0,3,2],[0,0,2,2]]) # good 
# hamiltonian = np.array([[7,9,1,9],[0,2,1,6],[9,0,9,2],[1,3,6,2]]) # bad
# hamiltonian = np.array([[7,9,1,9,0],[0,2,1,6,8],[9,0,9,2,1],[1,3,6,2,7],[12, 2, 4,1,15]]) # bad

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
hamiltonian = np.array([[1,0.2,0.1],
                        [0,  2,  0],
                        [0.1,0.3,3]])


hamiltonian = (hamiltonian+hamiltonian.T)/2

physical_hilbert_space_dim = hamiltonian.shape[0]

# Use IVP solve  
H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde_mat = H_tilde.copy()

H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)
times, t_0_t,t_ai_t =bz.de_time_solver(T_init,100,.1,H_tilde)
breakpoint()
auto_tf_tdcc = np.exp(np.array(t_0_t)).flatten()

energies = np.linalg.eigvalsh(hamiltonian)
evals,evecs =  np.linalg.eigh(H_tilde_mat)

intensities = (evecs[0,:])**2 
ed_signals = []
ed_signal = np.zeros(len(times),dtype=complex)

for idx, val in enumerate(evals):
   ed_signal += intensities[idx]*np.exp(-1j*val*times)
   ed_signals.append(intensities[idx]*np.exp(-1j*val*times))

hbar = .6582119569
time_fs = times*hbar
freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(times),time_fs[1]))
spectra_tf_tdcc = np.abs(np.fft.fftshift(np.fft.fft(auto_tf_tdcc)))
spectra_ed_tdcc = np.abs(np.fft.fftshift(np.fft.fft(ed_signal)))

plt.vlines(energies,0,np.max(spectra_tf_tdcc)*1.1,'orange',label='Exact')
plt.title(r'Spectra of response state survival amplitude')
plt.plot(freq_range,spectra_tf_tdcc,label='tdcc')
plt.legend()
plt.xlim(-10, 10)
plt.show()

# plot 
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))  # Two rows, one column

# Time domain plot (top)
line, = ax1.plot(time_fs, np.abs(auto_tf_tdcc), label='Thermofield CCS', color='C0')
cross, = ax1.plot(time_fs, np.abs(ed_signal), ':', color='C1', label='ED')

ax1.set_xlim(0, 20)
ax1.set_ylabel(f'$|C(t)|$')
ax1.set_xlabel('Time (fs)')

ax1.legend()
# Frequency domain plot (bottom)
ax2.plot(freq_range, np.abs(spectra_ed_tdcc), color='C0')
ax2.plot(freq_range, np.abs(spectra_tf_tdcc), ':', color='C1')

ax2.set_xlim(0, 4)
ax2.set_xlabel('Energy (eV)')
ax2.set_ylabel('Spectral density')

fig.tight_layout(rect=[0, 0, 1, 0.98])  # Prevent legend overlap
fig.savefig("boltzman_system/time_thermofield/time_prop.png", dpi=600,bbox_inches='tight')
plt.show()


# retrieve eigenstate

ens,evs = np.linalg.eigh(hamiltonian)
C,H_prod= bz.thermofield_change_of_basis(hamiltonian)

avg_diffs = []
t_amp_e_diff = []
for i in range(len(energies)):
    orbital_choice = i
    orbital = evs[:,orbital_choice]
    orbital_energy = ens[orbital_choice]
    D_exact = np.outer(orbital,orbital)

    # -----------
    # sanity check check that the t-amplitude refers to the correct energy
    t_ai_eig, t_0_eig = bz.ft_t_ai_amplitude_calculator(orbital_energy,times,np.array(t_0_t).flatten(),t_ai_t)
    cc_energy = H_tilde['h_ij'] + H_tilde['h_ia']@t_ai_eig

    D_thermo = np.zeros((physical_hilbert_space_dim**2,physical_hilbert_space_dim**2))
    D_thermo[0,0] = 1
    D_thermo[1:, 0] = t_ai_eig.reshape(physical_hilbert_space_dim**2 - 1)

    D_prod = C@D_thermo@C.T

    D_physical = D_prod[:,0].reshape(physical_hilbert_space_dim,physical_hilbert_space_dim)
    # ------------
    ret_energy = np.trace(hamiltonian@D_physical)

    print('exact energy',orbital_energy)
    print('CC energy',cc_energy)
    print('ret from density mat energy',ret_energy)
    print('CC energy diff',np.abs(orbital_energy-cc_energy))
    print('density mat energy diff',(np.abs(ret_energy-orbital_energy)))
    print('density mat diff',np.average(np.abs(D_physical-D_exact)))
    avg_diffs.append(np.average(np.abs(D_physical-D_exact)))
    t_amp_e_diff.append(np.abs(orbital_energy-cc_energy))

print('avg_diffs',np.array(avg_diffs))
print('t_amp_e_diff',np.array(t_amp_e_diff).flatten())
breakpoint()


