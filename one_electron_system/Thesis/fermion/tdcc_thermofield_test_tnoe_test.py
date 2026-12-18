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
# diag = np.diag(np.linalg.eigvalsh(hamiltonian_mat))
tnoe_stuff = tnoe_qauntities(hamiltonian_mat,n_el)

# TNOE
import time as tim
start = tim.time()
time_tnoe, t_0_tnoe, t_ai_t_tnoe = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_prop,tnoe_stuff,time,stepsize,'DOP853')
end = tim.time()
print('timing',end-start)

auto_tdcc = np.exp(np.array(t_0_tnoe))
opt_peaks, guess_peaks = sp.peak_detector(time_tnoe,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)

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


opt_tnoe_density_matrices = []

for idx ,val in enumerate(opt_peaks):

    integrand_T_0 = np.exp(1j*val*time_tnoe) * np.exp(t_0_tnoe)
    # breakpoint()
    integrand_T_ai = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_ai_t_tnoe + tnoe_stuff['d1']*tnoe_stuff['f']))
    density_mat = np.trapezoid(integrand_T_ai,time_tnoe,axis=0) + np.trapezoid(integrand_T_ai.conj(),time_tnoe,axis=0)
    norm_coeff = np.trapezoid(integrand_T_0,time_tnoe) + np.trapezoid(integrand_T_0.conj(),time_tnoe)
    density_mat /= norm_coeff
    opt_tnoe_density_matrices.append(density_mat)
    
# breakpoint()

# Retrieve density matrix error 
opt_t_ai_d_error = []


for idx, val in enumerate(exact_energies):    
    opt_t_ai_d_error.append(np.max(np.abs(exact_density[idx]-opt_tnoe_density_matrices[idx])))


breakpoint()

  
    
data = {
'exact_energies':exact_energies, 
'n_els':n_els ,
'guess_peaks':guess_peaks,
'opt_peaks':opt_peaks,
'opt_t_ai_d_error':opt_t_ai_d_error,
}

df = pd.DataFrame(data)

df.to_csv(f"ppr_tnoe_Nov_{n_el}_{time}.csv", index=False)
    
breakpoint()