import numpy as np
import tdcc_utils_thesis as tdcc
import signal_processing_utils_thesis as spu
import matplotlib.pyplot as plt
import scipy as scp
from scipy.sparse.linalg import LinearOperator, gmres

# hamiltonian corresponds to thermofield electronic calculations   
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

# breakpoint()

n_el = 3 
time = 10000
stepsize = 0.1
hamiltonian_mat = hamiltonian_thermo.copy() #  this is mod from normal thermo
damping = 0.1

hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)

r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')
auto_tdcc = np.exp(np.array(r_t_0_t))


# Response time Density matrix construction 
D_tdcc = []
for idx, val in enumerate(r_time): 
    D_tdcc.append(tdcc.response_density_matrix(r_t_ai_t[idx],r_l_ia_t[idx]))
D_tdcc = np.array(D_tdcc)

# Exact ACL for reference state
x, y = np.linalg.eigh(hamiltonian_mat)

ref_configs = [y[i,:] for i in range(n_el)]

psi_0_og_basis = []
for i in ref_configs:
    psi_0_og_basis.append(y@i.flatten())
psi_0_og_basis = np.array(psi_0_og_basis).T 

auto_exact = []
for idx,val in enumerate(r_time):
    psi_t = []
    for config in ref_configs:
        psi_t_h_basis = config*np.exp(-1j*x*val)
        psi_t_og_basis = y@psi_t_h_basis.flatten()
        psi_t.append(psi_t_og_basis)

    psi_t= np.array(psi_t)
    overlap_mat = psi_0_og_basis.T@psi_t.T
    auto_exact.append(np.linalg.det(overlap_mat))

# Exact density matrix reference state 
D_ref_basis = np.zeros(hamiltonian_mat.shape)
for i in range(n_el):
    D_ref_basis[i,i] += 1
U  = scp.linalg.expm(-1j*hamiltonian_mat*r_time[-1])
U_dagger = U.conj().T
D_exact_t = U@D_ref_basis@U_dagger

error = np.average(np.abs(D_tdcc[-1]-D_exact_t))

# Exact Results 
approx_energies = [-2.06,-3.22,0.32,4.9]
exact_orbs = []
exact_energies = []
exact_density = []
exact_t_amps = []
exact_l_amps = []

for i in approx_energies:
    exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,i)
    exact_t_amp = tdcc.exact_t_amplitudes(canonical_orbits,n_el)

    if n_el == 1:
        exact_l_amp = tdcc.build_Hbar(hamiltonian_dict,exact_t_amp,n_el,exact_energy)[1]
        exact_l_amps.append(exact_l_amp)

    exact_energies.append(exact_energy)
    exact_orbs.append(canonical_orbits)
    exact_density.append(exact_density_mat)
    exact_t_amps.append(exact_t_amp)

# Signal processing
opt_peaks, guess_peaks = spu.peak_detector_og(r_time,auto_tdcc,peak_height_minimum=.001,energy_threshold_ratio=0.026)

# plots 
# Convert to fs 
hbar = .6582119569
r_time_fs = r_time*hbar
breakpoint()
plt.plot(r_time_fs,auto_tdcc,label = 'CCS')
plt.plot(r_time_fs,auto_exact,'--',label = 'Exact')
plt.xlim(0,20)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
plt.legend()
plt.show()

# eV spectra    
freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(r_time_fs),r_time_fs[1]))
spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(auto_exact)))
plt.plot(freq_range,spectra_reg,label='CCS')
plt.plot(freq_range,spectra_ex,'r--',label='Exact')
plt.xlabel('Energy (eV)')
plt.ylabel('Intensity')
plt.legend()
plt.xlim(-5, 5)
plt.show()

# Retrieve density matrix 
t_ai_densities = []
l_ia_densities = []
t_ai_error = []
l_ia_error = []
l_ia_lin_densities = []
l_ia_lin_residuals = []

for idx ,val in enumerate(exact_energies):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    L_ia_lin_soln = tdcc.l_amp_linear_soln(hamiltonian_dict,T_ai_r)
    
    exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
    if n_el == 1:
        exact_l_amp = tdcc.build_Hbar(hamiltonian_dict,exact_t_amp,n_el,val)[1]
        l_ia_error.append(np.average(np.abs(L_ia_r-exact_l_amp)))
    
    l_ia_lin_residuals.append(np.average(np.abs(tdcc.l_residual(hamiltonian_dict,T_ai_r,L_ia_lin_soln))))
    t_ai_error.append(np.average(np.abs(T_ai_r-exact_t_amp)))
    
    t_ai_density = tdcc.t_density_matrix(T_ai_r)
    l_ia_density = tdcc.response_density_matrix(T_ai_r,L_ia_r)
    l_ia_lin_density = tdcc.response_density_matrix(T_ai_r,L_ia_lin_soln)
 
    t_ai_densities.append(t_ai_density)
    l_ia_densities.append(l_ia_density)
    l_ia_lin_densities.append(l_ia_lin_density)

# Retrieve error 
t_ai_d_error = []
l_ia_d_error = []
l_ia_lin_d_error = []

for idx ,val in enumerate(exact_energies):
    t_ai_d_error.append(np.average(np.abs(exact_density[idx]-t_ai_densities[idx])))
    l_ia_d_error.append(np.average(np.abs(exact_density[idx]-l_ia_densities[idx])))
    l_ia_lin_d_error.append(np.average(np.abs(exact_density[idx]-l_ia_lin_densities[idx])))

print('t_ai_d_err:',t_ai_d_error)
print('l_ia_d_err:',l_ia_d_error)
print('t_ai_err:',t_ai_error)    
print('l_ia_err:',l_ia_error)  
print('l_ia_lin_d_error:',l_ia_lin_d_error)
print('l_ia_fft_res:',l_ia_lin_residuals)
print('guess peaks',guess_peaks)
print('opt peaks',opt_peaks)
breakpoint()


# Retrieve proof of concept results
guess10 = [-3.27577639,	0.40947205]
opt10 = [-3.23342647,	0.31555297]	
guess100 = [-3.22259820514598,	0.330522892835485]
opt100 = [-3.22855133941317,	0.321635784971072]
guess1000 = [-3.22963350769696,	0.322549825352577]
opt1000 = [-3.2284104234718,	0.32148230583505]
guess10000 = [-3.22826992126987,	0.321338166644465]
opt10000 = [-3.22840993204742,	0.321482863385913]

if time == 10:
    guess_arr = guess10
    opt_arr = opt10
elif time == 100:
    guess_arr = guess100
    opt_arr = opt100
elif time == 1000:
    guess_arr = guess1000
    opt_arr = opt1000
elif time == 10000:
    guess_arr = guess10000
    opt_arr = opt10000
    
guess_densities = []
opt_densities = []
guess_tai = []
opt_tai = []

for idx ,val in enumerate(guess10):
    guess_T_ai_r, _ = tdcc.ft_t_ai_amplitude_calculator(guess_arr[idx],r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
    opt_T_ai_r, _ = tdcc.ft_t_ai_amplitude_calculator(opt_arr[idx],r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)

    guess_t_ai_density = tdcc.t_density_matrix(guess_T_ai_r)
    opt_t_ai_density = tdcc.t_density_matrix(opt_T_ai_r)
    
    guess_tai.append(guess_T_ai_r)
    opt_tai.append(opt_T_ai_r)
    
    guess_densities.append(guess_t_ai_density)
    opt_densities.append(opt_t_ai_density)    
    
print('guess density error',
np.average(np.abs(guess_densities[0]-exact_density[1])),
np.average(np.abs(guess_densities[1]-exact_density[2])))

print('opt density error',
np.average(np.abs(opt_densities[0]-exact_density[1])),
np.average(np.abs(opt_densities[1]-exact_density[2])))

print('guess t_amp error',
np.average(np.abs(guess_tai[0]-exact_t_amps[1])),
np.average(np.abs(guess_tai[1]-exact_t_amps[2])))

print('opt t_amp error',
np.average(np.abs(opt_tai[0]-exact_t_amps[1])),
np.average(np.abs(opt_tai[1]-exact_t_amps[2])))

