import numpy as np
import tdcc_utils_debug as tdcc
# import signal_processing_utils as spu
import matplotlib.pyplot as plt


hamiltonian_0  = np.array([[-1.6782638717, 0.02,0.002],
                        [ 0.02,10.34893274890,0.02],
                        [ 0.002,0.02,30.21380912834]])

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
    [ 0.4,  0.75, 0.6, 2.5,0.2],
    [ 2,  0.8, 0.75,.2,9]])

# hamiltonian_thermo = np.array(
#     [[-1.6678687, 0.7, 0.3, 0.4,2],
#     [ 0.7, -3.897897, 0.7, 0.75,0.8], 
#     [ 0.3,  0.7, 3.999, 0.6,0.75],
#     [ 0.4,  0.75, 0.6, 2.5,0.2],
#     [ 2,  0.8, 0.75,.2,9.555565]])
n_el_thermo = 4

# non themro field dependent 
n_el =2
hamiltonian_mat = (hamiltonian_thermo)
damping = 2
time = 100
stepsize = 0.1
# thermofield 



breakpoint()


ref_temp = 1000
# tf_hamiltonian_dict,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)

r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')
# time_TH, T_0_TH, T_ai_t_TH = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict,timex,stepsize,'DOP853')

# tdcc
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

hbar = 2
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

r_time_comp = hbar*r_time

auto_phys = []
for idx,val in enumerate(r_time):
    psi_t = []
    for config in ref_configs:
        psi_t_h_basis = config*np.exp(-1j*x*val/hbar)
        psi_t_og_basis = y@psi_t_h_basis.flatten()
        psi_t.append(psi_t_og_basis)

    psi_t= np.array(psi_t)
    overlap_mat = psi_0_og_basis.T@psi_t.T
    auto_phys.append(np.linalg.det(overlap_mat))

plt.plot(r_time,auto_phys,'x')
plt.plot(r_time_comp[:int(len(r_time_comp)/2)],auto[:int(len(r_time_comp)/2)],'x')
plt.show()

freq_range_phys = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(r_time),r_time[1]))
freq_range_comp = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(r_time_comp),r_time_comp[1]))

spectra_phys = np.abs(np.fft.fftshift(np.fft.fft(auto_phys)))
spectra_comp = np.abs(np.fft.fftshift(np.fft.fft(auto)))
plt.title(r'Spectra of response state survival amplitude')
plt.plot(freq_range_phys,spectra_phys,label='tdcc')
plt.plot(freq_range_comp,spectra_comp,'r--',label='exact')
plt.legend()
plt.xlim(-10, 10)
plt.show()


breakpoint()
    
D_ex =[]
for idx,val in enumerate(r_time):
    D_n = 0
    for config in ref_configs:
        psi_t_h_basis = config*np.exp(-1j*x*val)
        psi_t_og_basis = y@psi_t_h_basis.flatten()
        D_n += np.outer(psi_t_og_basis,(psi_t_og_basis).conj())
    D_ex.append(D_n)

import scipy as scp 

# # marcels way
# np.ones(n_el) 
# D_0 = np.array([[1,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]])
# D_1 = np.array([[0,0,0,0,0],[0,1,0,0,0],[0,0,0,0,0],[0,0,0,0,0],[0,0,0,0,0]])
# D_2 = np.array([[0,0,0,0,0],[0,0,0,0,0],[0,0,1,0,0],[0,0,0,0,0],[0,0,0,0,0]])
# U  = scp.linalg.expm(-1j*hamiltonian_mat*r_time[100])
# U_dagger = U.conj().T
# works = U@D_0@U_dagger+U@D_1@U_dagger+U@D_2@U_dagger
# correct_density_expr = np.einsum('pr,rs,sq->pq',U,(D_0+D_1+D_2),U_dagger)
# correct_density_expr = U@(D_0+D_1+D_2)@U_dagger.T
# doesnt_work = U@(D_0+D_1+D_2)@U_dagger
# D_ = D_0+D_1+D_2


freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(r_time),r_time[1]))
spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(auto)))
plt.title(r'Spectra of response state survival amplitude')
plt.plot(freq_range,spectra_reg,label='tdcc')
plt.plot(freq_range,spectra_ex,'r--',label='exact')
plt.xlim(-10, 10)
plt.show()

exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,-4,thermofield=True)

breakpoint()




exact_t_amp = tdcc.exact_t_amplitudes(canonical_orbits,n_el)
if n_el == 1:
    exact_l_amp = tdcc.build_Hbar(hamiltonian_dict,exact_t_amp,n_el,exact_energy)[1]

r_t_ai, r_l_ia = tdcc.ft_t_ai_amplitude_calculator(exact_energy,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)

tdcc.L_stationary_cond(hamiltonian_dict,exact_t_amp,exact_l_amp)

# density_T_amp = tdcc.thermofield_density_matrix(tf_t_ai,n_p) 
density_L_amp = tdcc.response_density_matrix(r_t_ai,r_l_ia)

# rel_err_thermo = np.average(np.abs((density_T_amp - exact_density_mat)/exact_density_mat)) 
rel_err_L = np.average(np.abs((density_L_amp - exact_density_mat)/exact_density_mat))

breakpoint()
