import numpy as np
import tdcc_utils_thesis_tnoe as tdcc
import signal_process as sp
import matplotlib.pyplot as plt
import pandas as pd

# This was used to check the size of the lambda amplitudes:

# non themro field dependent 
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

# TO DO LOGS AND TESTOUT  TNOE YOU MUST LOOK AT THE PROPAGATION FUNCTION
# if chemical_pot := False
#     dt_0 = -1j*(static_qauntities['h0'] +  np.einsum('ia,ai->',static_qauntities['h1'],T_ai)-(alpha * n_el))
#     dT_ai = -1j*(dT_H - alpha*dT_D1)

# y_dt = np.concatenate((dT_ai.flatten(),np.array([dt_0])))

# if logs := False:

  

n_el = 3
hamiltonian_mat = hamiltonian_thermo.copy()

# breakpoint()
damping = 1
time = 100
stepsize = 0.1

# tnoe hamiltnian
 

def tnoe_qauntities(Hamiltonian,n_el):
    num_orbs = np.shape(Hamiltonian)[0]
    d1 = np.eye(num_orbs)
    f = n_el/num_orbs
    fbar = 1-f 

    # zeroth order qauntities 
    h0 = f*np.trace(Hamiltonian)
    d0 = f*np.trace(d1)
    
    tnoe_dict = {'h0':h0,'h1':Hamiltonian,'h_vrt_occ':Hamiltonian,'h_occ_vrt':Hamiltonian,'d0':d0,'d1':d1,'f':f,'fbar':fbar}

    # static_qauntities = (H,D,f,fbar)
    return (tnoe_dict)

diag = np.diag(np.linalg.eigvalsh(hamiltonian_mat))
tnoe_stuff = tnoe_qauntities(diag,n_el)

# thermofield 
high_temp = 1000
import time as tim
start = tim.time()
# h_dict_hi,n_p_hi,h_tilde_mat_hi = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,high_temp,n_el,high_temp_limit=True)
# print(np.linalg.eigvalsh(h_tilde_mat_hi))
# breakpoint()
from contextlib import redirect_stdout
with open("tnoe_propagation_diag.log", "w", encoding="utf-8", buffering=1) as logfile:
    with redirect_stdout(logfile):
        time_tnoe, t_0_tnoe, t_ai_t_tnoe = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_prop,tnoe_stuff,time,stepsize,'DOP853')
end = tim.time()
print('timing',end-start)

auto_tdcc = np.exp(np.array(t_0_tnoe))
# opt_peaks, guess_peaks = sp.peak_detector(time_tnoe,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)

hbar = .6582119569
time_fs = time_tnoe*hbar

freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(t_0_tnoe)))))

plt.plot(freq_range,spectra_hi)
plt.ylabel((r'$|C(\omega)|^2$ (arb. units)'))
plt.xlim(-6, 8)
plt.xlabel("Energy (eV)")
plt.show()
breakpoint()    


# Exact Results 

exact_orbs = []
exact_energies = []
exact_density = []
n_els =[]

for i in opt_peaks:
    exact_energy, exact_density_mat, canonical_orbits, num_el = tdcc.exact_solution(hamiltonian_mat,n_el,i,thermofield=True)
    
    n_els.append(num_el)
    exact_energies.append(exact_energy)
    exact_orbs.append(canonical_orbits)
    exact_density.append(exact_density_mat)

# Retrieve density matrix 
exact_t_ai_hi_densities = []
exact_t_ai_thou_hi_densities = []
exact_l_ia_hi_densities = []
exact_E_his = []

for idx ,val in enumerate(exact_energies):

    T_ai_hi, _ = tdcc.ft_t_ai_amplitude_calculator(val,time_hi,t_0_hi,t_ai_t_hi)
    L_ia_hi = tdcc.l_amp_linear_soln(h_dict_hi,T_ai_hi)
    # breakpoint()
    E_hi = tdcc.energy_eqaution(T_ai_hi,h_dict_hi)
    
    density_bg_hi = tdcc.t_density_matrix(T_ai_hi) 
    density_thouless_hi = tdcc.get_physical_density_matrix(density_bg_hi,n_p_hi) 
    density_thermo_hi = tdcc.thermofield_density_matrix(T_ai_hi,n_p_hi)
    density_L_ia_bg_hi = tdcc.response_density_matrix(T_ai_hi,L_ia_hi) 
    density_L_ia_hi = tdcc.get_physical_density_matrix(density_L_ia_bg_hi,n_p_hi)
    
    exact_t_ai_hi_densities.append(density_thermo_hi)
    exact_t_ai_thou_hi_densities.append(density_thouless_hi)
    exact_l_ia_hi_densities.append(density_L_ia_hi)
    exact_E_his.append(E_hi)
    
opt_t_ai_hi_densities = []
opt_t_ai_thou_hi_densities = []
opt_l_ia_hi_densities = []
opt_Tai_E = []
opt_E_his = []
L_ia_hi_list = []

for idx ,val in enumerate(opt_peaks):

    T_ai_hi, _ = tdcc.ft_t_ai_amplitude_calculator(val,time_hi,t_0_hi,t_ai_t_hi)
    L_ia_hi = tdcc.l_amp_linear_soln(h_dict_hi,T_ai_hi)
    E_hi = tdcc.energy_eqaution(T_ai_hi,h_dict_hi)
    
    density_bg_hi = tdcc.t_density_matrix(T_ai_hi) 
    density_thouless_hi = tdcc.get_physical_density_matrix(density_bg_hi,n_p_hi) 
    density_thermo_hi = tdcc.thermofield_density_matrix(T_ai_hi,n_p_hi)
    density_L_ia_bg_hi = tdcc.response_density_matrix(T_ai_hi,L_ia_hi) 
    density_L_ia_hi = tdcc.get_physical_density_matrix(density_L_ia_bg_hi,n_p_hi)

    opt_t_ai_hi_densities.append(density_thermo_hi)
    opt_t_ai_thou_hi_densities.append(density_thouless_hi)
    opt_l_ia_hi_densities.append(density_L_ia_hi)
    # opt_Tai_E.append(tdcc.coupled_cluster_energy(h_tilde_mat_hi,T_ai_hi))
    opt_E_his.append(E_hi)
    L_ia_hi_list.append(L_ia_hi.flatten())
    # breakpoint()

dataL = {'L_ai':L_ia_hi_list}
dfL = pd.DataFrame(dataL)
dfL.to_csv(f"L_ia_aug_11_{n_el}_{time}.csv", index=False)

breakpoint()

guess_t_ai_hi_densities = []
guess_t_ai_thou_hi_densities = []
guess_l_ia_hi_densities = []
guess_E_his = []

for idx ,val in enumerate(guess_peaks):

    T_ai_hi, _ = tdcc.ft_t_ai_amplitude_calculator(val,time_hi,t_0_hi,t_ai_t_hi)
    L_ia_hi = tdcc.l_amp_linear_soln(h_dict_hi,T_ai_hi)
    E_hi = tdcc.energy_eqaution(T_ai_hi,h_dict_hi)
    
    density_bg_hi = tdcc.t_density_matrix(T_ai_hi) 
    density_thouless_hi = tdcc.get_physical_density_matrix(density_bg_hi,n_p_hi) 
    density_thermo_hi = tdcc.thermofield_density_matrix(T_ai_hi,n_p_hi)
    density_L_ia_bg_hi = tdcc.response_density_matrix(T_ai_hi,L_ia_hi) 
    density_L_ia_hi = tdcc.get_physical_density_matrix(density_L_ia_bg_hi,n_p_hi)
    
    guess_t_ai_hi_densities.append(density_thermo_hi)
    guess_t_ai_thou_hi_densities.append(density_thouless_hi)
    guess_l_ia_hi_densities.append(density_L_ia_hi)
    guess_E_his.append(E_hi)
    # breakpoint()

    
    
# breakpoint() 
# Retrieve density matrix error 
exact_t_ai_d_error = []
exact_l_ia_lin_d_error = []
exact_t_ai_d_thou_error = []
opt_t_ai_d_error = []
opt_l_ia_lin_d_error = []
opt_t_ai_d_thou_error = []
guess_t_ai_d_error = []
guess_l_ia_lin_d_error = []
guess_t_ai_d_thou_error = []

for idx, val in enumerate(exact_energies):
    exact_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-exact_t_ai_hi_densities[idx])))
    exact_l_ia_lin_d_error.append(np.max(np.abs(exact_density[idx]-exact_l_ia_hi_densities[idx])))
    exact_t_ai_d_thou_error.append(np.max(np.abs(exact_density[idx]-exact_t_ai_thou_hi_densities[idx])))
    
    opt_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-opt_t_ai_hi_densities[idx])))
    opt_l_ia_lin_d_error.append(np.max(np.abs(exact_density[idx]-opt_l_ia_hi_densities[idx])))
    opt_t_ai_d_thou_error.append(np.max(np.abs(exact_density[idx]-opt_t_ai_thou_hi_densities[idx])))
    
    guess_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-guess_t_ai_hi_densities[idx])))
    guess_l_ia_lin_d_error.append(np.max(np.abs(exact_density[idx]-guess_l_ia_hi_densities[idx])))
    guess_t_ai_d_thou_error.append(np.max(np.abs(exact_density[idx]-guess_t_ai_thou_hi_densities[idx])))
    breakpoint()

  
    
data = {
'exact_energies':exact_energies, 
'n_els':n_els ,
'guess_E_his':guess_E_his,
'opt_E_his':opt_E_his ,
'opt_T_ai_E':opt_Tai_E,
'exact_E_his':exact_E_his ,
'guess_peaks':guess_peaks,
'opt_peaks':opt_peaks,
'guess_t_ai_d_error':guess_t_ai_d_error ,
'guess_l_ia_lin_d_error':guess_l_ia_lin_d_error ,
'guess_t_ai_d_thou_error':guess_t_ai_d_thou_error ,    
'opt_t_ai_d_error':opt_t_ai_d_error ,
'opt_l_ia_lin_d_error':opt_l_ia_lin_d_error ,
'opt_t_ai_d_thou_error':opt_t_ai_d_thou_error ,
'exact_t_ai_d_error':exact_t_ai_d_error ,
'exact_l_ia_lin_d_error':exact_l_ia_lin_d_error ,
'exact_t_ai_d_thou_error':exact_t_ai_d_thou_error ,
}

df = pd.DataFrame(data)

df.to_csv(f"ppr_tnoe_Nov_{n_el}_{time}.csv", index=False)
    
breakpoint()