import numpy as np
from . import tdcc_utils as tdcc
import signal_processing.signal_process as sp
import matplotlib.pyplot as plt
# import scipy as scp
# from scipy.sparse.linalg import LinearOperator, gmres
import time as tm
# import itertools as itool 
# from collections import defaultdict
import pandas as pd


hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 2,  0.8, 0.75,.2,4]])

# initialize var for propagation
times = [100,1000,10000]
n_el = 3 
stepsize = 0.1
hamiltonian_mat = hamiltonian_thermo.copy()
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)

for time in times:

    # The T_ai equations are not affected by including the residual equations, 
    # Results demonstrates the fact that we cannot extract time propagated L-amplitudes from via our fourier procedure 
    # Rather linear extraction matters more  
    start = tm.time()
    r_time, r_t_0_t,r_t_ai_t, r_l_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')
    auto_tdcc = np.exp(np.array(r_t_0_t))
    end = tm.time()
    print('time for propagation:',end-start,' seconds')
    # signal process
    opt_peaks, guess_peaks = sp.peak_detector(r_time,auto_tdcc,peak_height_minimum=.0025,energy_threshold_ratio=0.001)

    # Retrieve Exact Results for comparison
    exact_orbs = []
    exact_energies = []
    exact_density = []
    exact_t_amps = []

    for i in opt_peaks:
        exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,i)
        exact_t_amp = tdcc.exact_t_amplitudes(canonical_orbits,n_el)

        exact_energies.append(exact_energy)
        exact_orbs.append(canonical_orbits)
        exact_density.append(exact_density_mat)
        exact_t_amps.append(exact_t_amp)

    data = {'exact energy': exact_energies,}
    result_methods = ['EX','FFT','OPT']
    energies = [exact_energies,guess_peaks,opt_peaks] 
    
    for i,result_method in enumerate(result_methods):
        
        # Errors to be collected 
        Thouless_T_ai_density_errors = []
        Linear_solved_L_ia_density_errors = []
        extracted_t_amp_errors = []
        max_L_ia_residuals = []
        CC_energy_errors = []
        Retrieved_energy_errors = []
        # breakpoint()
        for idx, val in enumerate(energies[i]):
            # Extract values 
            Extracted_T_ai_r, Extracted_L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,r_time,r_t_0_t,r_t_ai_t,r_l_ia_t)
            Linear_solved_L_ia = tdcc.l_amp_linear_soln(hamiltonian_dict,Extracted_T_ai_r)
            
            exact_t_amp = tdcc.exact_t_amplitudes(exact_orbs[idx],n_el)
            
            # Construct density matrices
            Thouless_T_ai_density_matrix = tdcc.t_density_matrix(Extracted_T_ai_r)
            Linear_solved_L_ia_density_matrix = tdcc.response_density_matrix(Extracted_T_ai_r,Linear_solved_L_ia)
            
            # Additional comparison calculation
            Coupled_cluster_energy = tdcc.energy_eqaution(Extracted_T_ai_r,hamiltonian_dict)
            L_residual = tdcc.l_residual(hamiltonian_dict,Extracted_T_ai_r,Linear_solved_L_ia)
            
            # Measures of error 
            Thouless_T_ai_density_error = np.max(np.abs(Thouless_T_ai_density_matrix-exact_density[idx]))
            Linear_solved_L_ia_density_error = np.max(np.abs(Linear_solved_L_ia_density_matrix-exact_density[idx]))
            extracted_t_amp_error = np.max(np.abs(Extracted_T_ai_r-exact_t_amp))
            max_L_ia_residual = np.max(np.abs(L_residual))
            CC_energy_error = np.abs(Coupled_cluster_energy-exact_energies[idx])
            Retrieved_energy_error = np.abs(val-exact_energies[idx])
            
            # Add errors to files
            Thouless_T_ai_density_errors.append(Thouless_T_ai_density_error)
            Linear_solved_L_ia_density_errors.append(Linear_solved_L_ia_density_error)
            extracted_t_amp_errors.append(extracted_t_amp_error)
            max_L_ia_residuals.append(max_L_ia_residual)
            CC_energy_errors.append(CC_energy_error)
            Retrieved_energy_errors.append(Retrieved_energy_error)
        
        data[f'{result_method} Max Thouless T_ai density error'] = Thouless_T_ai_density_errors
        data[f'{result_method} Max Linear solved L_ia density error'] = Linear_solved_L_ia_density_errors
        data[f'{result_method} Max Extracted T_ai error'] = extracted_t_amp_errors
        data[f'{result_method} Max L_ia residual'] = max_L_ia_residuals
        data[f'{result_method} CC_energy error'] = CC_energy_errors
        data[f'{result_method} Retrieved energy error'] = Retrieved_energy_errors
        
    csv_df = pd.DataFrame(data)
    csv_df.to_csv(f"./fermions/results/Regular_time_prop_{n_el}_{time}.csv", index=False)

if plotting := False:
    # Plotting results
    hbar = .6582119569
    r_time_fs = r_time*hbar

    ## Exact ACL for reference state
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

    ## eV spectra    
    freq_range = -2*np.pi*hbar*np.fft.fftshift(np.fft.fftfreq(len(r_time_fs),r_time_fs[1]))
    spectra_ex = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))
    spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(auto_exact)))
    plt.plot(freq_range,spectra_reg,label='CCS')
    plt.plot(freq_range,spectra_ex,':',label='Exact')
    plt.xlabel('Energy (eV)')
    plt.ylabel('$|C(\omega)|^2$ (arb. units)')
    plt.legend()
    plt.xlim(-7, 7)
    plt.show()

    # There are 2 additional peaks which do not meet our peak thresholds  
    # They need to be highlighted for the paper
    if paper_figure := True:
        exact_energies.append(3.0182047856550396)
        exact_energies.append(5.429159677502292)

    # plot FFT for paper 
    fig, ax = plt.subplots()
    ax.plot(freq_range, spectra_reg, label='CCS')

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, 1.1*ymax)

    for i, E in enumerate(exact_energies):
        if i == 0:
            lab = 'Exact'
        else:
            lab = '_nolegend_'  # excluded from legend
        ax.axvline(E, color='r', linestyle=':', zorder=3, label=lab)

    ax.set_xlabel('Energy (eV)')
    ax.set_ylabel(r'$|C(\omega)|^2$ (arb. units)')
    ax.set_xlim(-7, 7)
    plt.show()