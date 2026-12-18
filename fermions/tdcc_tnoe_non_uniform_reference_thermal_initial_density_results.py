import numpy as np
from . import tdcc_utils as tdcc
from . import thermodynamic_utils as th
import scipy as scp
import matplotlib.pyplot as plt
import textwrap
import pandas as pd
import time as tm
import signal_processing.signal_process as sp

hamiltonian = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])


n_el = 3


# thermal propagation 
imag_time = np.linspace(0,10,1000)

tnoe_init_T, tnoe_static = th.tnoe_qauntities(hamiltonian,n_el)
tnoe_t0, tnoe_t1 = tnoe_init_T

tnoe_y_init = np.concatenate((np.array([tnoe_t0]),tnoe_t1.flatten()))

tnoe_y_sol = scp.integrate.solve_ivp(th.tnoe_prop,(0,imag_time[-1]),tnoe_y_init,
                                t_eval=(imag_time),args=(tnoe_static,),
                                method='DOP853',rtol=1e-12,atol=1e-13)

tnoe_t_0_values = (np.exp(np.array([tnoe_y_sol.y.T[i][:1] for i in range(len(tnoe_y_sol.t))])))
tnoe_t_ai_values = np.array([tnoe_y_sol.y.T[i][1:].reshape((hamiltonian.shape)) for i in range(len(tnoe_y_sol.t))])

H,D,f,fbar = tnoe_static
thermal_RDM = []

for t_mat in tnoe_t_ai_values:
    thermal_RDM.append(f*D['d1']+t_mat)

# initial_density_matrices with good temperatures
# check at index 0 it returns back the normal high tempreture results 
# 0.5 at index 50 and .1 at index 100
# Would be good to see everything works 
beta_indices = [50,100]
for beta_index  in beta_indices:
    # beta_index =  50
    initial_density_matrix = thermal_RDM[beta_index]

    init_density_commutativity = (initial_density_matrix@hamiltonian - hamiltonian@initial_density_matrix)
    print('initial density commutes with hamiltonian:',(init_density_commutativity<1e-10).any())


    # time propagation
    beta = 0.1
    tnoe_dict = tdcc.tnoe_reference_qauntities(hamiltonian,n_el,beta,initial_density_matrix)

    stepsize = 0.1
    times = [100,1000,10000]
    for time in times:
        # The T_ai equations are not affected by including the residual equations, 
        # Results demonstrates the fact that we cannot extract time propagated L-amplitudes from via our fourier procedure 
        # Rather linear extraction matters more  
        start = tm.time()
        prop_time, t_0_t, t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_reference_prop,tnoe_dict,time,stepsize,'DOP853')
        auto_tdcc = np.exp(np.array(t_0_t))
        end = tm.time()
        print('time for propagation:',end-start,' seconds')
        
        # signal process
        opt_peaks, guess_peaks = sp.peak_detector(prop_time,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.01)

        # Exact Results 
        exact_orbs = []
        exact_energies = []
        exact_density = []
        n_els =[]

        for i in opt_peaks:
            exact_energy, exact_density_mat, canonical_orbits, num_el = tdcc.exact_solution(hamiltonian,n_el,i,thermofield=True)        
            n_els.append(num_el)
            exact_energies.append(exact_energy)
            exact_orbs.append(canonical_orbits)
            exact_density.append(exact_density_mat)

        data = {'exact energy': exact_energies,
                'number of electrons':n_els}
        result_methods = ['EX','FFT','OPT']
        energies = [exact_energies,guess_peaks,opt_peaks] 
        
        for i,result_method in enumerate(result_methods):
            
            # Errors to be collected 
            Tnoe_T_ai_density_errors = []
            Retrieved_energy_errors = []
            
            for idx, val in enumerate(energies[i]):
                # Extract eigenstate density matrix 
                Tnoe_T_ai_density_matrix = tdcc.tnoe_reference_density_matrix(val,prop_time,t_0_t,t_ai_t,tnoe_dict)
                
                # Measures of error 
                Tnoe_T_ai_density_error = np.max(np.abs(Tnoe_T_ai_density_matrix-exact_density[idx]))
                Retrieved_energy_error = np.abs(val-exact_energies[idx])
                
                # Add errors to files
                Tnoe_T_ai_density_errors.append(Tnoe_T_ai_density_error)
                Retrieved_energy_errors.append(Retrieved_energy_error)
            
            data[f'{result_method} Max Tnoe T_ai density error'] = Tnoe_T_ai_density_errors
            data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
        
        init_temp = np.round(imag_time[beta_index],2)
        csv_df = pd.DataFrame(data)
        csv_df.to_csv(f"./fermions/results/Tnoe_time_prop_{n_el}_{time}_beta_{beta}_inittemp_{init_temp}.csv", index=False)

if plotting := False:    
    hbar = .6582119569
    time_fs = prop_time*hbar

    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
    spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))

    plt.plot(freq_range,spectra_hi)
    plt.ylabel((r'$|C(\omega)|^2$ (arb. units)'))
    plt.xlim(-6, 8)
    plt.xlabel("Energy (eV)")
    plt.show()



    
# # time propagation 
# beta = 0.1
# tnoe_dict = tdcc.tnoe_reference_qauntities(hamiltonian,n_el,beta,initial_density_matrix)

# stepsize = 0.1
# time = 100
# start = tm.time()
# prop_time, t_0_t, t_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tnoe_reference_prop,tnoe_dict,time,stepsize,'DOP853')
# auto_tdcc = np.exp(np.array(t_0_t))
# end = tm.time()
# print('time for propagation:',end-start,' seconds')

# hbar = .6582119569
# time_fs = prop_time*hbar

# freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(time_fs),time_fs[1]))
# spectra_hi = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))

# plt.plot(freq_range,spectra_hi)
# plt.ylabel((r'$|C(\omega)|^2$ (arb. units)'))
# plt.xlim(-6, 8)
# plt.xlabel("Energy (eV)")
# plt.show()
# breakpoint()