import numpy as np
import matplotlib.pyplot as plt
import test_thermofield_boltz_funcs as bz
import signal_process as spu
import pandas as pd
# Usage example:
hamiltonian = np.array([[1,0.2,0.1],
                        [0,  2,  0],
                        [0.1,0.3,3]])

# hamiltonian = np.array(
#     [[-1, 0.7, 0.3, 0.4,2],
#     [ 0.7, -3, 0.7, 0.75,0.8], 
#     [ 0.3,  0.7, 3, 0.6,0.75],
#     [ 0.4,  0.75, 0.6, 2,0.2],
#     [ 2,  0.8, 0.75,.2,4]])
hamiltonian = (hamiltonian+hamiltonian.T)/2

physical_hilbert_space_dim = hamiltonian.shape[0]

# Use IVP solve  
H_tilde = bz.H_tilde_maker(hamiltonian)
H_tilde_mat = H_tilde.copy()

H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)
times, t_0_t,t_ai_t =bz.de_time_solver(T_init,10000,.1,H_tilde)
breakpoint()
auto_tf_tdcc = np.exp(np.array(t_0_t)).flatten()

opt_peaks, guess_peaks = spu.peak_detector(times,auto_tf_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)
opt_peaks =  np.sort(np.array(opt_peaks)).real
guess_peaks = np.sort(np.array(guess_peaks)).real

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


# plot FFT for paper 
fig, ax = plt.subplots()
ax.plot(freq_range, spectra_tf_tdcc, label='CCS')

ymin, ymax = ax.get_ylim()
ax.set_ylim(ymin, 1.1*ymax)

for i, E in enumerate(energies):
    if i == 0:
        lab = 'Exact'
    else:
        lab = '_nolegend_'  # excluded from legend
    ax.axvline(E, color='r', linestyle=':', zorder=3, label=lab)

ax.set_xlabel('Energy (eV)')
ax.set_ylabel(r'$|C(\omega)|^2$ (arb. units)')
ax.set_xlim(-5, 5)
# ax.legend()
plt.show()


# retrieve eigenstate

ens,evs = np.linalg.eigh(hamiltonian)
C,H_prod= bz.thermofield_change_of_basis(hamiltonian)
breakpoint()
t_amp_e_exact = []
t_amp_e_opt = []
t_amp_e_guess = []
d_error_max_exact = []
d_error_max_opt = []
d_error_max_guess = []
  
for i in range(len(energies)):
    orbital_choice = i
    orbital = evs[:,orbital_choice]
    orbital_energy = ens[orbital_choice]
    D_exact = np.outer(orbital,orbital)

    # -----------
    # sanity check check that the t-amplitude refers to the correct energy
    t_ai_eig_exact, t_0_eig = bz.ft_t_ai_amplitude_calculator(orbital_energy,times,np.array(t_0_t).flatten(),t_ai_t)
    cc_energy_exact = H_tilde['h_ij'] + H_tilde['h_ia']@t_ai_eig_exact

    D_thermo_exact = np.zeros((physical_hilbert_space_dim**2,physical_hilbert_space_dim**2))
    D_thermo_exact[0,0] = 1
    D_thermo_exact[1:, 0] = t_ai_eig_exact.reshape(physical_hilbert_space_dim**2 - 1)

    D_prod_exact = C@D_thermo_exact@C.T

    D_physical_exact = D_prod_exact[:,0].reshape(physical_hilbert_space_dim,physical_hilbert_space_dim)
    # ------------
    # opt 
    t_ai_eig_opt, t_0_eig = bz.ft_t_ai_amplitude_calculator(opt_peaks[i],times,np.array(t_0_t).flatten(),t_ai_t)
    cc_energy_opt = H_tilde['h_ij'] + H_tilde['h_ia']@t_ai_eig_opt

    D_thermo_opt = np.zeros((physical_hilbert_space_dim**2,physical_hilbert_space_dim**2))
    D_thermo_opt[0,0] = 1
    D_thermo_opt[1:, 0] = t_ai_eig_opt.reshape(physical_hilbert_space_dim**2 - 1)

    D_prod_opt = C@D_thermo_opt@C.T

    D_physical_opt = D_prod_opt[:,0].reshape(physical_hilbert_space_dim,physical_hilbert_space_dim)
    # -----
    # guess
    t_ai_eig_guess, t_0_eig = bz.ft_t_ai_amplitude_calculator(guess_peaks[i],times,np.array(t_0_t).flatten(),t_ai_t)
    cc_energy_guess = H_tilde['h_ij'] + H_tilde['h_ia']@t_ai_eig_guess

    D_thermo_guess = np.zeros((physical_hilbert_space_dim**2,physical_hilbert_space_dim**2))
    D_thermo_guess[0,0] = 1
    D_thermo_guess[1:, 0] = t_ai_eig_guess.reshape(physical_hilbert_space_dim**2 - 1)

    D_prod_guess = C@D_thermo_guess@C.T

    D_physical_guess = D_prod_guess[:,0].reshape(physical_hilbert_space_dim,physical_hilbert_space_dim)
    # --------

    t_amp_e_exact.append(cc_energy_exact.flatten())
    t_amp_e_opt.append(cc_energy_opt.flatten())
    t_amp_e_guess.append(cc_energy_guess.flatten())
    d_error_max_exact.append(np.max(np.abs(D_physical_exact-D_exact)))
    d_error_max_opt.append(np.max(np.abs(D_physical_opt-D_exact)))
    d_error_max_guess.append(np.max(np.abs(D_physical_guess-D_exact)))
    
data = {
    'exact_energies':energies,
    'opt_peaks':opt_peaks,
    'guess_peaks':guess_peaks,
    't_amp_e_exact' : t_amp_e_exact,
    't_amp_e_opt' : t_amp_e_opt,
    't_amp_e_guess' : t_amp_e_guess,
    'd_error_max_exact' : d_error_max_exact,
    'd_error_max_opt' : d_error_max_opt,
    'd_error_max_guess' : d_error_max_guess
}

df = pd.DataFrame(data)
df.to_csv(f"ppr_M11_boltz_{times[-1]*hbar}.csv", index=False)

breakpoint()


