import numpy as np
import tdcc_utils as tdcc
import signal_processing_utils as spu
import matplotlib.pyplot as plt

# Define hamiltonians

# hamiltonian_0  = np.array([[-20, 0.02],
#                         [ 0.02,10,]])

hamiltonian_0  = np.array([[-1, 0.02,0.002],
                        [ 0.02,10,0.02],
                        [ 0.002,0.02,30]])

hamiltonian_1  = np.array([[-1, 0.2, 0.3, 0.4],
                        [ 0.2, -3, 0.7, 0.5], 
                        [ 0.3,  0.7, 3, 0.6],
                        [ 0.4,  0.5, 0.6, 2]])

hamiltonian_2  = np.array([[-7, 0.2, 0.3, 0.4],
                        [ 0.2, -2, 0.7, 0.5], 
                        [ 0.3,  0.7, 5, 0.6],
                        [ 0.4,  0.5, 0.6, 9]])

hamiltonian_3 = np.array(
    [[-1, 0.7, 0.3, 0.4,0.7],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 0.7,  0.8, 0.75,.2,4]])

hamiltonian_4 = np.array(
    [[-1, 0.2, 0.3, 0.4,0.2],
    [ 0.2, -3, 0.2, 0.3,0.8], 
    [ 0.3,  0.2, 3, 0.6,0.3],
    [ 0.4,  0.3, 0.6, 2,0.2],
    [ 0.2,  0.8, 0.3,.2,4]])

hamiltonian_5 = np.array(
    [[-1, 0.2, 0.3, 0.1,0.2],
    [ 0.2, -3, 0.2, 0.3,0.25], 
    [ 0.3,  0.2, 3, 0.2,0.3],
    [ 0.1,  0.3, 0.2, 2,0.2],
    [ 0.2,  0.25, 0.3,.2,4]])

hamiltonian_6 = np.array([[5.5,2,1,2],
                          [0,5,1,3],
                          [2.5,0.1,2.5,2],
                          [1,3,3,4.2]],
                         dtype=float)

# hamiltonian corresponds to thermofield electronic calculations   
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])
n_el_thermo = 4

# non themro field dependent 
n_el =4
hamiltonian_mat = hamiltonian_thermo
damping = 1
timex = 100
stepsize = 0.1

# thermofield 

ref_temp = 100
tf_hamiltonian_dict,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)
time_TH, T_0_TH_high, T_ai_t_TH = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict,timex,stepsize,'DOP853')

ref_temp = .13
tf_hamiltonian_dict_low,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)
time_TH, T_0_TH_low, T_ai_t_TH = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict_low,timex,stepsize,'DOP853')

ref_temp = .13
tf_hamiltonian_dict_mod,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el,mod=True)
time_TH, T_0_TH_low_mod, T_ai_t_TH = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict_mod,timex,stepsize,'DOP853')

freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(time_TH),time_TH[1]))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(T_0_TH_high)))))
spectra_low = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(T_0_TH_low)))))
spectra_low_mod = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(T_0_TH_low_mod)))))

fig, axes = plt.subplots(3, sharex=True,)

axes[0].set_title(r'Spectra of survival amplitude: High temperature $|\theta(\beta)\rangle$')
axes[0].plot(freq_range, spectra_reg)
axes[0].set_ylabel(f"Amplitude")
axes[1].plot(freq_range, spectra_low)
axes[1].set_ylabel(f"Amplitude")
axes[1].set_title(r'Low temperature (.5 K) $|\theta(\beta)\rangle$ ')
axes[2].plot(freq_range,spectra_low_mod)
axes[2].set_ylabel(f"Amplitude")
axes[2].set_title(r'Low temperature (.15 K) selected eigenstate $|\theta(\beta)\rangle$ ')
axes[2].set_xlim(-4, 12.5)
axes[2].set_xlabel("Eigenvalue eV")

plt.tight_layout()
fig.savefig(f"one_electron_system/thermofield/fermi_timethermo_state_selection.png",dpi = 600, bbox_inches='tight')
plt.show()
   
