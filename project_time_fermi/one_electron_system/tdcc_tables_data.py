import numpy as np
import tdcc_utils as tdcc
import signal_processing_utils as spu
import pandas as pd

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
timex = 1000
stepsize = 0.1

# thermofield 

ref_temp = 100




# initial hamiltonians  
hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)
tf_hamiltonian_dict,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)

# propagate all signals 
time, T_0, T_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,hamiltonian_dict,timex,stepsize,'DOP853')
time_R, T_0_R,T_ai_t_R, L_ia_t_R = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,timex,stepsize,'DOP853')
time_TH, T_0_TH, T_ai_t_TH = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict,timex,stepsize,'DOP853')

# Eigenstate selection
# requires some manual work 
exact_eigenvalues = []
exact_density_matrices = []
### eigenstate selection
max_peak_energy,energies,freqs = tdcc.energy_finder(T_0,time)
opt_eigenvalues, guess_eigenvalues = spu.peak_detector(time,np.exp(T_0),peak_height_minimum=.0005,energy_threshold_ratio=0.026)
for val in opt_eigenvalues:
    exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,val,thermofield=False)
    exact_eigenvalues.append(exact_energy)
    exact_density_matrices.append(exact_density_mat)

max_peak_energy,energies,freqs = tdcc.energy_finder(T_0_TH,time_TH)
opt_peaks_TH, guess_peaks_TH = spu.peak_detector_og(time_TH,np.exp(T_0_TH),peak_height_minimum=.0005,energy_threshold_ratio=0.026)

peak_idx_100 = [1,4,2]
peak_idx_200 = [2,4,3]
peak_idx_1000 = [1,2,4]
peak_idx_10000 = [2,5,4]
breakpoint()
if timex == 100:
    peaks_to_use = peak_idx_100
elif timex == 200:
    peaks_to_use = peak_idx_200
elif timex == 1000:
    peaks_to_use = peak_idx_1000
elif timex == 10000:
    peaks_to_use = peak_idx_1000
else:
    breakpoint()
guess_eigenvalues_TH = [guess_peaks_TH[idx] for idx in peaks_to_use]
opt_eigenvalues_TH = [opt_peaks_TH[idx] for idx in peaks_to_use]


breakpoint()
df_eigenvalues = pd.DataFrame({
    'exact_eigenvalues':exact_eigenvalues,
    'guess_eigenvalues': guess_eigenvalues,
    'guess_eigenvalues_TH': guess_eigenvalues_TH,
    'opt_eigenvalues': opt_eigenvalues,
    'opt_eigenvalues_TH': opt_eigenvalues_TH,
})

df_eigenvalues.to_csv(f'eigenvalues_estimation_{timex}.csv')

guess_eigenvalues_results_thermo = {}
guess_eigenvalues_results_thermo_thouless = {}
guess_eigenvalues_results_respon ={}
guess_eigenvalues_results = {}

opt_eigenvalues_results_thermo = {}
opt_eigenvalues_results_thermo_thouless = {}
opt_eigenvalues_results_respon = {}
opt_eigenvalues_results = {}

exact_eigenvalues_results_thermo = {}
exact_eigenvalues_results_thermo_thouless = {}
exact_eigenvalues_results_respon ={}
exact_eigenvalues_results = {}



for idx, val in enumerate(guess_eigenvalues):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,time_R,T_0_R,T_ai_t_R,L_ia_t_R)
    T_ai,fT_0 = tdcc.ft_t_ai_amplitude_calculator(val,time,T_0,T_ai_t) 
    
    # optimization 
    opt_T_ai = tdcc.t_amp_optimization(hamiltonian_dict,T_ai,damping)
    opt_L_ai_T = tdcc.l_amp_optimization(hamiltonian_dict,T_ai_r,L_ia_r,damping) 
    opt_L_ai_T_opt = tdcc.l_amp_optimization(hamiltonian_dict,opt_T_ai,L_ia_r,damping) 
    # breakpoint()
    
    # Density matrix retrieval 
    density_T_amp = tdcc.t_density_matrix(T_ai) 
    # opt_density_T_amp = tdcc.t_density_matrix(opt_T_ai)
    density_L_amp = tdcc.response_density_matrix(T_ai_r,L_ia_r)
    # opt_L_ai_T_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T)
    # opt_L_ai_T_opt_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T_opt)
    
    # eigenvalues results
    eig_density_T_amp = np.trace(hamiltonian_mat@density_T_amp)
    eig_density_L_amp = np.trace(hamiltonian_mat@density_L_amp)
    # eig_opt_L_ai_T_opt_density_L_amp = np.trace(hamiltonian_mat@opt_L_ai_T_opt_density_L_amp)
    
    # idempotency results 
    ide_density_T_amp = np.average(np.abs(density_T_amp-density_T_amp@density_T_amp))
    ide_density_L_amp = np.average(np.abs(density_L_amp-density_L_amp@density_L_amp))
    # ide_opt_L_ai_T_opt_density_L_amp = np.trace(opt_L_ai_T_opt_density_L_amp@opt_L_ai_T_opt_density_L_amp)
    
    # error results 
    ed_d_mat = exact_density_matrices[idx] 
    
    rel_err_T = np.average(np.abs((density_T_amp - ed_d_mat)/ed_d_mat)) 
    rel_err_L = np.average(np.abs((density_L_amp - ed_d_mat)/ed_d_mat))  
    
    guess_eigenvalues_results[val] = [eig_density_T_amp,
                                      ide_density_T_amp,
                                      rel_err_T]
    guess_eigenvalues_results_respon[val] = [eig_density_L_amp,
                                            ide_density_L_amp,
                                            rel_err_L] 
    

for idx, val in enumerate(opt_eigenvalues):
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,time_R,T_0_R,T_ai_t_R,L_ia_t_R)
    T_ai,fT_0 = tdcc.ft_t_ai_amplitude_calculator(val,time,T_0,T_ai_t) 
    
    # optimization 
    opt_T_ai = tdcc.t_amp_optimization(hamiltonian_dict,T_ai,damping)
    opt_L_ai_T = tdcc.l_amp_optimization(hamiltonian_dict,T_ai_r,L_ia_r,damping) 
    opt_L_ai_T_opt = tdcc.l_amp_optimization(hamiltonian_dict,opt_T_ai,L_ia_r,damping) 
    # breakpoint()
    
    # Density matrix retrieval 
    density_T_amp = tdcc.t_density_matrix(T_ai) 
    density_L_amp = tdcc.response_density_matrix(T_ai_r,L_ia_r)
    # opt_density_T_amp = tdcc.t_density_matrix(opt_T_ai)
    # opt_L_ai_T_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T)
    # opt_L_ai_T_opt_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T_opt)
    
    # eigenvalues results
    eig_density_T_amp = np.trace(hamiltonian_mat@density_T_amp)
    eig_density_L_amp = np.trace(hamiltonian_mat@density_L_amp)
    # eig_opt_L_ai_T_opt_density_L_amp = np.trace(hamiltonian_mat@opt_L_ai_T_opt_density_L_amp)
    
    # idempotency results 
    ide_density_T_amp = np.average(np.abs(density_T_amp-density_T_amp@density_T_amp))
    ide_density_L_amp = np.average(np.abs(density_L_amp-density_L_amp@density_L_amp))
    # ide_opt_L_ai_T_opt_density_L_amp = np.trace(opt_L_ai_T_opt_density_L_amp@opt_L_ai_T_opt_density_L_amp)
     
    ed_d_mat = exact_density_matrices[idx] 
    
    rel_err_T = np.average(np.abs((density_T_amp - ed_d_mat)/ed_d_mat)) 
    rel_err_L = np.average(np.abs((density_L_amp - ed_d_mat)/ed_d_mat))
    
    opt_eigenvalues_results[val] = [eig_density_T_amp,
                                      ide_density_T_amp,
                                      rel_err_T]
    opt_eigenvalues_results_respon[val] = [eig_density_L_amp,
                                            ide_density_L_amp,
                                            rel_err_L]


for idx, val in enumerate(guess_eigenvalues_TH):
    T_ai_TH,fT_0 = tdcc.ft_t_ai_amplitude_calculator(val,time_TH,T_0_TH,T_ai_t_TH)
    
    # opt
    T_ai_thermo_TH_opt = tdcc.thermofield_opt(tf_hamiltonian_dict,T_ai_TH,n_p)
    T_ai_T_TH_opt = tdcc.t_amp_optimization(tf_hamiltonian_dict,T_ai_TH,damping)
    # breakpoint()
    
    # density matrix building     
    density_T_amp_bg = tdcc.t_density_matrix(T_ai_TH) 
    density_T_amp_thermo = tdcc.get_physical_density_matrix(density_T_amp_bg,n_p) 
    density_thermo = tdcc.thermofield_density_matrix(T_ai_TH,n_p)
    # breakpoint()
    eig_density_T_amp_thermo = np.trace(hamiltonian_mat@density_T_amp_thermo)
    eig_density_thermo = np.trace(hamiltonian_mat@density_thermo)
    
    ide_density_T_amp_thermo = np.average(np.abs(density_T_amp_thermo-density_T_amp_thermo@density_T_amp_thermo))
    ide_density_thermo = np.average(np.abs(density_thermo-density_thermo@density_thermo))
    
 
    ed_d_mat = exact_density_matrices[idx] 
    
    rel_err_T_thermo = np.average(np.abs((density_T_amp_thermo - ed_d_mat)/ed_d_mat)) 
    rel_err_thermo = np.average(np.abs((density_thermo - ed_d_mat)/ed_d_mat))
    
    guess_eigenvalues_results_thermo_thouless[val] = [eig_density_T_amp_thermo,
                                                      ide_density_T_amp_thermo,
                                                      rel_err_T_thermo]
    guess_eigenvalues_results_thermo[val] = [eig_density_thermo,
                                             ide_density_thermo,
                                             rel_err_thermo]
                
for idx, val in enumerate(opt_eigenvalues_TH):
    T_ai_TH,fT_0 = tdcc.ft_t_ai_amplitude_calculator(val,time_TH,T_0_TH,T_ai_t_TH)
    
    # opt
    T_ai_thermo_TH_opt = tdcc.thermofield_opt(tf_hamiltonian_dict,T_ai_TH,n_p)
    T_ai_T_TH_opt = tdcc.t_amp_optimization(tf_hamiltonian_dict,T_ai_TH,damping)
    # breakpoint()
    
    # density matrix building     
    density_T_amp_bg = tdcc.t_density_matrix(T_ai_TH) 
    density_T_amp_thermo = tdcc.get_physical_density_matrix(density_T_amp_bg,n_p) 
    density_thermo = tdcc.thermofield_density_matrix(T_ai_TH,n_p)
    
    # eig test
    eig_density_T_amp_thermo = np.trace(hamiltonian_mat@density_T_amp_thermo)
    eig_density_thermo = np.trace(hamiltonian_mat@density_thermo)
    
    # idempotency
    ide_density_T_amp_thermo = np.average(np.abs(density_T_amp_thermo-density_T_amp_thermo@density_T_amp_thermo))
    ide_density_thermo = np.average(np.abs(density_thermo-density_thermo@density_thermo))
    
    # opt_eigenvalues_results_thermo_thouless[val] = [eig_density_T_amp_thermo,ide_density_T_amp_thermo]
    # opt_eigenvalues_results_thermo[val] = [eig_density_thermo,ide_density_thermo]
    
    ed_d_mat = exact_density_matrices[idx] 
    
    rel_err_T_thermo = np.average(np.abs((density_T_amp_thermo - ed_d_mat)/ed_d_mat)) 
    rel_err_thermo = np.average(np.abs((density_thermo - ed_d_mat)/ed_d_mat))
    
    opt_eigenvalues_results_thermo_thouless[val] = [eig_density_T_amp_thermo,
                                                      ide_density_T_amp_thermo,
                                                      rel_err_T_thermo]
    opt_eigenvalues_results_thermo[val] = [eig_density_thermo,
                                             ide_density_thermo,
                                             rel_err_thermo]
    

for idx,val in enumerate(exact_eigenvalues):
    
    T_ai_r, L_ia_r = tdcc.ft_t_ai_amplitude_calculator(val,time_R,T_0_R,T_ai_t_R,L_ia_t_R)
    T_ai,fT_0 = tdcc.ft_t_ai_amplitude_calculator(val,time,T_0,T_ai_t) 
    
    # optimization 
    opt_T_ai = tdcc.t_amp_optimization(hamiltonian_dict,T_ai,damping)
    opt_L_ai_T = tdcc.l_amp_optimization(hamiltonian_dict,T_ai_r,L_ia_r,damping) 
    opt_L_ai_T_opt = tdcc.l_amp_optimization(hamiltonian_dict,opt_T_ai,L_ia_r,damping) 
    # breakpoint()
    
    # Density matrix retrieval 
    density_T_amp = tdcc.t_density_matrix(T_ai) 
    density_L_amp = tdcc.response_density_matrix(T_ai_r,L_ia_r)
    # opt_density_T_amp = tdcc.t_density_matrix(opt_T_ai)
    # opt_L_ai_T_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T)
    # opt_L_ai_T_opt_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T_opt)
    
    # eigenvalues results
    eig_density_T_amp = np.trace(hamiltonian_mat@density_T_amp)
    eig_density_L_amp = np.trace(hamiltonian_mat@density_L_amp)
    # eig_opt_L_ai_T_opt_density_L_amp = np.trace(hamiltonian_mat@opt_L_ai_T_opt_density_L_amp)
    
    # idempotency results 
    ide_density_T_amp = np.average(np.abs(density_T_amp-density_T_amp@density_T_amp))
    ide_density_L_amp = np.average(np.abs(density_L_amp-density_L_amp@density_L_amp))
    # ide_opt_L_ai_T_opt_density_L_amp = np.trace(opt_L_ai_T_opt_density_L_amp@opt_L_ai_T_opt_density_L_amp)
    
    # exact_eigenvalues_results[val] = [eig_density_T_amp,
    #                                   ide_density_T_amp]
    # exact_eigenvalues_results_respon[val] = [eig_density_L_amp,
    #                                         ide_density_L_amp]
    
    ##### THERMO 
    T_ai_TH,fT_0 = tdcc.ft_t_ai_amplitude_calculator(val,time_TH,T_0_TH,T_ai_t_TH)
    
    # opt
    T_ai_thermo_TH_opt = tdcc.thermofield_opt(tf_hamiltonian_dict,T_ai_TH,n_p)
    T_ai_T_TH_opt = tdcc.t_amp_optimization(tf_hamiltonian_dict,T_ai_TH,damping)
    # breakpoint()
    
    # density matrix building     
    density_T_amp_bg = tdcc.t_density_matrix(T_ai_TH) 
    density_T_amp_thermo = tdcc.get_physical_density_matrix(density_T_amp_bg,n_p) 
    density_thermo = tdcc.thermofield_density_matrix(T_ai_TH,n_p)
    
    # eig test
    eig_density_T_amp_thermo = np.trace(hamiltonian_mat@density_T_amp_thermo)
    eig_density_thermo = np.trace(hamiltonian_mat@density_thermo)
    
    # idempotency
    ide_density_T_amp_thermo = np.average(np.abs(density_T_amp_thermo-density_T_amp_thermo@density_T_amp_thermo))
    ide_density_thermo = np.average(np.abs(density_thermo-density_thermo@density_thermo))
    
    # exact_eigenvalues_results_thermo[val] = [eig_density_T_amp_thermo,
    #                                          eig_density_thermo,
    #                                          ide_density_T_amp_thermo,
    #                                          ide_density_thermo]
    
    ed_d_mat = exact_density_matrices[idx] 
    
    rel_err_T = np.average(np.abs((density_T_amp - ed_d_mat)/ed_d_mat)) 
    rel_err_L = np.average(np.abs((density_L_amp - ed_d_mat)/ed_d_mat))
    
    rel_err_T_thermo = np.average(np.abs((density_T_amp_thermo - ed_d_mat)/ed_d_mat)) 
    rel_err_thermo = np.average(np.abs((density_thermo - ed_d_mat)/ed_d_mat))
    
    exact_eigenvalues_results[val] = [eig_density_T_amp,
                                      ide_density_T_amp,
                                      rel_err_T]
    exact_eigenvalues_results_respon[val] = [eig_density_L_amp,
                                            ide_density_L_amp,
                                            rel_err_L]
    
    exact_eigenvalues_results_thermo_thouless[val] = [eig_density_T_amp_thermo,
                                                      ide_density_T_amp_thermo,
                                                      rel_err_T_thermo]
    exact_eigenvalues_results_thermo[val] = [eig_density_thermo,
                                             ide_density_thermo,
                                             rel_err_thermo]
    
    # exact_eigenvalues_results_thermo[val] = [eig_density_thermo,ide_density_thermo]
    # exact_eigenvalues_results_thermo_thouless[val] = [eig_density_T_amp_thermo,ide_density_T_amp_thermo]
    
    # exact_eigenvalues_results[val] = [eig_density_T_amp,
    #                                   ide_density_T_amp]
    # exact_eigenvalues_results_respon[val] = [eig_density_L_amp,
    #                                         ide_density_L_amp]

breakpoint()

df_guess_eigenvalues = pd.DataFrame([(k, *v) for k, v in guess_eigenvalues_results.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_guess_eigenvalues_respon = pd.DataFrame([(k, *v) for k, v in guess_eigenvalues_results_respon.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_guess_eigenvalues_thermo =pd.DataFrame([(k, *v) for k, v in guess_eigenvalues_results_thermo_thouless.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_guess_eigenvalues_thermo_thouless = pd.DataFrame([(k, *v) for k, v in guess_eigenvalues_results_thermo.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])

df_opt_eigenvalues = pd.DataFrame([(k, *v) for k, v in opt_eigenvalues_results.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_opt_eigenvalues_respon = pd.DataFrame([(k, *v) for k, v in opt_eigenvalues_results_respon.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_opt_eigenvalues_thermo =pd.DataFrame([(k, *v) for k, v in opt_eigenvalues_results_thermo_thouless.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_opt_eigenvalues_thermo_thouless = pd.DataFrame([(k, *v) for k, v in opt_eigenvalues_results_thermo.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])

df_exact_eigenvalues = pd.DataFrame([(k, *v) for k, v in exact_eigenvalues_results.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_exact_eigenvalues_respon = pd.DataFrame([(k, *v) for k, v in exact_eigenvalues_results_respon.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_exact_eigenvalues_thermo =pd.DataFrame([(k, *v) for k, v in exact_eigenvalues_results_thermo.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])
df_exact_eigenvalues_thermo_thouless =pd.DataFrame([(k, *v) for k, v in exact_eigenvalues_results_thermo_thouless.items()], columns=['key', 'eigenvalue_result', 'idemnopotency','element_err'])

df_guess_eigenvalues['source'] = 'guess_eigenvalues_results'
df_guess_eigenvalues_respon['source'] = 'guess_eigenvalues_results_respon'
df_guess_eigenvalues_thermo['source'] = 'guess_eigenvalues_thermo' 
df_guess_eigenvalues_thermo_thouless['source'] = 'guess_eigenvalues_thermo_thouless' 

df_opt_eigenvalues['source'] = 'opt_eigenvalues_results'
df_opt_eigenvalues_respon['source'] = 'opt_eigenvalues_results_respon'
df_opt_eigenvalues_thermo['source'] = 'opt_eigenvalues_thermo'
df_opt_eigenvalues_thermo_thouless['source'] = 'opt_eigenvalues_thermo_thouless' 

df_exact_eigenvalues['source'] = 'exact_eigenvalues_results'
df_exact_eigenvalues_respon['source'] = 'exact_eigenvalues_results_respon'
df_exact_eigenvalues_thermo['source'] = 'exact_eigenvalues_thermo'
df_exact_eigenvalues_thermo_thouless['source'] = 'exact_eigenvalues_thermo_thouless' 


df_all = pd.concat([df_guess_eigenvalues
                    ,df_guess_eigenvalues_respon
                    ,df_guess_eigenvalues_thermo
                    ,df_guess_eigenvalues_thermo_thouless
                    ,df_opt_eigenvalues
                    ,df_opt_eigenvalues_respon
                    ,df_opt_eigenvalues_thermo
                    ,df_opt_eigenvalues_thermo_thouless
                    ,df_exact_eigenvalues
                    ,df_exact_eigenvalues_respon
                    ,df_exact_eigenvalues_thermo
                    ,df_exact_eigenvalues_thermo_thouless], ignore_index=True)
cols = ['source'] + [col for col in df_all.columns if col != 'source']
df_all = df_all[cols]
df_all.to_csv(f'results_{timex}.csv')





# user determines eigenstate of interest 
# print('The following energies were found: \n',energies)
# print('Please choose the index of the state you wish to probe \n if you choose the maximum peak then type: max')
# energy_of_interest = (input('Index of the state of interest:'))

# if energy_of_interest == 'max':
#     energy_of_interest = max_peak_energy
#     print('State of interest:',energy_of_interest)
# else:    
#     energy_of_interest = energies[int(energy_of_interest)]
#     print('State of interest:',energy_of_interest)

# idx = np.where(freqs == -energy_of_interest)[0][0]
# left_neighbor = freqs[idx - 1] if idx > 0 else None
# right_neighbor = freqs[idx + 1] if idk < len(freqs) - 1 else None
# opt_chosen_peak  = spu.newtons_method(np.exp(T_0),t,energy_of_interest,left_neighbor,right_neighbor)
# breakpoint()

#  Debugging utils
# energies = energy_of_interest
# breakpoint()
# for i in energies: 


    # obtain properties 
    # if response == True:
    #     T_ai, L_ia = tdcc.ft_t_ai_amplitude_calculator(i,t,T_0,T_ai_t,L_ia_t)
    #     density_L_amp = tdcc.response_density_matrix(T_ai,L_ia)

    # else:
    #     T_ai,fT_0 = tdcc.ft_t_ai_amplitude_calculator(i,t,T_0,T_ai_t)   

    # # breakpoint()
        
    # if thermofield == True:
    #     density_bg = density_T_amp.copy()
    #     # thermofield_mat = hamiltonian_dict
    #     # tdcc.exact_solution(hamiltonian_mat,n_el,energy_of_interest,thermofield=thermofield)
    #     # mu, n_p = tdcc.fermi_dirac_stats(hamiltonian_mat,ref_temp,n_el) 
        
    #     density_T_amp = tdcc.get_physical_density_matrix(density_T_amp,n_p) 
    #     density_thermo = tdcc.thermofield_density_matrix(T_ai,n_p)
        
    #     # T_amp optimization using residual 
    #     T_ai_opt = tdcc.thermofield_opt(hamiltonian_dict,T_ai,n_p)
    #     density_T_amp_opt = tdcc.t_density_matrix(T_ai_opt)
        
        


    # # the T-amplitudes thermofield theory can not be opt 

    # ##  Results      
    # # check T_amps
    # if not thermofield:
    #     exact_T_ai = tdcc.exact_t_amplitudes(canonical_orbits,n_el)
    #     print('T_ai:',T_ai)
    #     print('Exact T_ai',exact_T_ai)
    #     print('T-amplitude absolute difference ft-T amp, exact T_amp: \n',np.abs(T_ai-exact_T_ai))
    #     breakpoint()

    # print('State chosen:', exact_energy)
    # print('State from optimization:',tdcc.coupled_cluster_energy(hamiltonian_dict,opt_T_ai))
    # print('Density matrix absolute difference T-amp density, exact: \n',np.abs(density_T_amp-exact_density_mat)/np.abs(exact_density_mat))

    # if response == True:
        
    #     if n_el == 1:
    #         h_bar, exact_bar_L_ia = tdcc.build_Hbar(hamiltonian_dict,T_ai,n_el,exact_energy)
    #         _, opt_exact_bar_L_ia = tdcc.build_Hbar(hamiltonian_dict,opt_T_ai,n_el,exact_energy)
            
    #         print('L-amplitude absolute difference ft-L amp, exact L_amp: \n',np.abs(L_ia-exact_bar_L_ia))
    #         print('L-amplitude absolute difference ft-opt L amp, exact opt_L_amp: \n',np.abs(opt_L_ai_T-opt_exact_bar_L_ia))
    #         print('L-amplitude absolute difference ft-opt L opt T amp, exact opt L_amp: \n',np.abs(opt_L_ai_T_opt-opt_exact_bar_L_ia))
            
    #         exact_density_bar_L_amp = tdcc.response_density_matrix(T_ai,exact_bar_L_ia)
    #         opt_exact_density_bar_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_exact_bar_L_ia)

    #     stationary_cond = tdcc.L_stationary_cond(hamiltonian_dict,T_ai,L_ia)
    #     print('Higher than 1 electron can only check stationary condition to ensure L is appropriate:',stationary_cond)


    # if thermofield == True:
    #     eigenvalue_thermo_result = np.trace(hamiltonian_mat@density_thermo)
    #     eigenvalue_thermo_T_amp_result = np.trace(hamiltonian_mat@density_T_amp)
    #     idempotency = (density_thermo@density_thermo) 
    #     print('eigenvalue_result_thermo:',eigenvalue_thermo_result)
    #     print('eigenvalue_result_thermo Tamp:',eigenvalue_thermo_T_amp_result)
    #     print('idempotency',idempotency)
    #     # print('Density matrix absolute difference thermofield derived - exact', np.abs(density_thermo-exact_density_mat)/np.abs(exact_density_mat))
    #     # breakpoint()


    # else:
    #     density_T_amp = tdcc.t_density_matrix(T_ai)
    #     print('eigenvalue_T_amp',np.trace(hamiltonian_mat@density_T_amp))
    #     # print('Density matrix absolute difference T-amp density, exact',np.abs(density_T_amp-exact_density_mat))


    # if response == True:
    #     eigenvalue_result_response = np.trace(hamiltonian_mat@density_L_amp)
    #     idempotency = (density_L_amp@density_L_amp)
    #     print('eigenvalue_result_response:',eigenvalue_result_response)
    #     print('idempotency',idempotency)

            
    # breakpoint()