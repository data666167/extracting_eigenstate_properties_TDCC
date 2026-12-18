import numpy as np
import tdcc_utils_debug as tdcc
# import signal_processing_utils as spu
import matplotlib.pyplot as plt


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
    [ 2,  0.8, 0.75,.2,9]])
n_el_thermo = 4

# non themro field dependent 
n_el =2
hamiltonian_mat = np.diag(np.diag(hamiltonian_thermo))
damping = 2
time = 100
stepsize = 0.1
# thermofield 

ref_temp = 100
tf_hamiltonian_dict,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)

r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')

x, y = np.linalg.eigh(hamiltonian_mat)

# (x: eigenvalues, y: eigenvectors in columns)
psi0 = np.zeros(y.shape[0], dtype=complex)
psi0[0] = 0  # occupying orbital 1
psi0[1] = 1  # occupying orbital 2

# Expansion coefficients of psi0 in eigenbasis:
c = y.T@ psi0  # shape (n,)



# x,y = np.linalg.eigh(hamiltonian_mat)
# sig = []
# c = y[:, 0] + y[:, 1] 
# for idx, val in enumerate(r_time):
#     sig.append(np.sum(0.5*np.abs(c)**2 * np.exp(-1j * val * x)))


freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(r_time),r_time[1]))
spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(sig)))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(r_t_0_t)))))

plt.title(r'Spectra of response state survival amplitude')
plt.plot(freq_range,spectra_reg)
plt.plot(freq_range,spectra_ex,'r--')
plt.xlim(-4, 12.5)
plt.show()


# breakpoint()
# # psi_0 = (y[0,:])*np.exp(-1j*v.T)

# ref_configs = np.array([y[i,:] for i in range(n_el)])
# if ref_configs.shape[0] > 1:
#     ref_configs = np.sum(ref_configs,axis = 0)

# sig_t= []
# for idx,val in enumerate(r_time):
#     sig_ = np.sum((ref_configs**2)*np.exp(-1j*val*x))  
#     sig_t.append(sig_)
# sig_t = np.array(sig_t)        
    
# D_ex = []
# for idx,val in enumerate(r_time):
#     psi_t_h_basis = ref_configs*np.exp(-1j*x*val)
#     psi_t_og_basis = y@psi_t_h_basis.flatten()
#     D_ex.append(np.outer(psi_t_og_basis,(psi_t_og_basis).conj()))

D = []
for idx, val in enumerate(r_time): 
    D.append(tdcc.response_density_matrix(r_t_ai_t[idx],r_l_ia_t[idx]))
D = np.array(D)
breakpoint()


exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,-4,thermofield=False)

breakpoint()
# eigvals,eigvecs = np.linalg.eigh(hamiltonian_mat) 
# mask= eigvals[:, None] - eigvals[None, :]
# phase = np.exp(1j*mask*r_time[:,np.newaxis,np.newaxis]) 
# exact_time_dep_mat = exact_density_mat*phase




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

# t_density_matrix
# exact: array([[-0.37588442, -0.1904665 , -0.49078093, -0.23727336]])
# fft 100: array([[-0.37537997+0.j, -0.19010443+0.j, -0.48874897+0.j,-0.23623773+0.j]])
# fft 1000: array([[-0.37594055+0.j, -0.19052191+0.j, -0.49105354+0.j,-0.23741353+0.j]])
# fft 10000:  -0.37588292+0.j, -0.19046308+0.j, -0.49075808+0.j, -0.23726199+0.j