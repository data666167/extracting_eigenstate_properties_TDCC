import numpy as np
import tdcc_utils_backup as tdcc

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


# hamiltonian_7 = np.zeros((10,10))
# hamiltonian_7 + np.diag((-2,-4.2,-6.5,0.5,1,
#                          2.5,3.7,5,6,))

hamiltonian_100 = np.zeros((100,100))

diag = np.diag(np.diag(hamiltonian_6))
hamiltonian_6 -= diag 
hamiltonian_6 += hamiltonian_6.T
hamiltonian_6 *= 0.4
hamiltonian_6 += diag


# non themro field dependent 
n_el =1
hamiltonian_mat = hamiltonian_2
damping = 1
time = 10000
stepsize = 0.1

# thermofield 
thermofield = False
ref_temp = 1

# response dependent 
response = True

if thermofield == True:
    hamiltonian_dict,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)

else: 
    hamiltonian_dict = tdcc.get_hamiltonian_dict(hamiltonian_mat,n_el)


# propagation 
if response == True:
    t, T_0,T_ai_t, L_ia_t = tdcc.solve_ivp_wrapper_T_0(tdcc.response_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')

else: 
    t, T_0,T_ai_t = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,hamiltonian_dict,time,stepsize,'DOP853')

# eigenstate selection
max_peak_energy,energies = tdcc.energy_finder(T_0,t)
    # user determines eigenstate of interest 
print('The following energies were found: \n',energies)
print('Please choose the index of the state you wish to probe \n if you choose the maximum peak then type: max')
energy_of_interest = (input('Index of the state of interest:'))

if energy_of_interest == 'max':
    energy_of_interest = max_peak_energy
    print('State of interest:',energy_of_interest)
else:    
    energy_of_interest = energies[int(energy_of_interest)]
    print('State of interest:',energy_of_interest)

#  Debugging utils
exact_energy, exact_density_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,energy_of_interest,thermofield=thermofield)

# obtain properties 
if response == True:
    T_ai, L_ia = tdcc.ft_t_ai_amplitude_calculator(exact_energy,t,T_0,T_ai_t,L_ia_t)
    density_L_amp = tdcc.response_density_matrix(T_ai,L_ia)

else:
    T_ai,fT_0 = tdcc.ft_t_ai_amplitude_calculator(exact_energy,t,T_0,T_ai_t)   

density_T_amp = tdcc.t_density_matrix(T_ai) 
# breakpoint()
    
if thermofield == True:
    density_bg = density_T_amp.copy()
    # thermofield_mat = hamiltonian_dict
    # tdcc.exact_solution(hamiltonian_mat,n_el,energy_of_interest,thermofield=thermofield)
    # mu, n_p = tdcc.fermi_dirac_stats(hamiltonian_mat,ref_temp,n_el) 
     
    density_T_amp = tdcc.get_physical_density_matrix(density_T_amp,n_p) 
    density_thermo = tdcc.thermofield_density_matrix(T_ai,n_p)
    # breakpoint()
    # T_amp optimization using residual 
    T_ai_opt = tdcc.thermofield_opt(hamiltonian_dict,T_ai,n_p)
    density_T_amp_opt = tdcc.t_density_matrix(T_ai_opt)
    density_T_amp_opt = tdcc.get_physical_density_matrix(density_T_amp_opt,n_p)
    density_thermo_opt = tdcc.thermofield_density_matrix(T_ai_opt,n_p)
    
    a = np.abs(density_T_amp-exact_density_mat)/np.abs(exact_density_mat)
    b = np.abs(density_T_amp_opt-exact_density_mat)/np.abs(exact_density_mat)
    c = np.abs(density_thermo-exact_density_mat)/np.abs(exact_density_mat)
    d = np.abs(density_thermo_opt-exact_density_mat)/np.abs(exact_density_mat)
    
    breakpoint()
    
    e = np.abs(np.einsum('ia,ai->',hamiltonian_dict['h_occ_vrt'],T_ai) + np.trace(hamiltonian_dict['h_occ_occ']) - exact_energy)/exact_energy
    f = np.abs(np.einsum('ia,ai->',hamiltonian_dict['h_occ_vrt'],T_ai_opt) + np.trace(hamiltonian_dict['h_occ_occ']) - exact_energy)/exact_energy
    # tdcc.exact_solution(h_tilde_mat,n_el,energy_of_interest,thermofield=thermofield)
    breakpoint()
    
    dim = hamiltonian_mat.shape[0]
    thermofield_ham = np.zeros((2*dim,2*dim))
    thermofield_ham[:dim,:dim]  =  hamiltonian_dict['h_occ_occ']  
    thermofield_ham[dim:, dim:] =  hamiltonian_dict['h_vrt_vrt'] 
    thermofield_ham[dim:, :dim] =  hamiltonian_dict['h_vrt_occ'] 
    thermofield_ham[:dim, dim:] =  hamiltonian_dict['h_occ_vrt'] 
    # breakpoint()
    

# optimizations 
opt_T_ai = tdcc.t_amp_optimization(hamiltonian_dict,T_ai,damping)
breakpoint()
opt_density_T_amp = tdcc.t_density_matrix(opt_T_ai)
# print(np.abs(opt_density_T_amp-exact_density_mat))

if response == True:
    opt_L_ai_T = tdcc.l_amp_optimization(hamiltonian_dict,T_ai,L_ia,damping) 
    
    # uses optimized T_ai
    opt_L_ai_T_opt = tdcc.l_amp_optimization(hamiltonian_dict,opt_T_ai,L_ia,damping) 

    opt_L_ai_T_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T)
    opt_L_ai_T_opt_density_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_L_ai_T_opt)

# the T-amplitudes thermofield theory can not be opt 

##  debug checks     
# check T_amps
if not thermofield:
    exact_T_ai = tdcc.exact_t_amplitudes(canonical_orbits,n_el)
    print('T_ai:',T_ai)
    print('Exact T_ai',exact_T_ai)
    print('T-amplitude absolute difference ft-T amp, exact T_amp: \n',np.abs(T_ai-exact_T_ai))
    # breakpoint()

print('State chosen:', exact_energy)
print('State from optimization:',tdcc.coupled_cluster_energy(hamiltonian_dict,opt_T_ai))
print('Density matrix absolute difference T-amp density, exact: \n',np.abs(density_T_amp-exact_density_mat)/np.abs(exact_density_mat))
# breakpoint()
# check L_amps
if response == True:
    
    # can compare exact if n_el = 1 
    if n_el == 1:
        h_bar, exact_bar_L_ia = tdcc.build_Hbar(hamiltonian_dict,T_ai,n_el,exact_energy)
        _, opt_exact_bar_L_ia = tdcc.build_Hbar(hamiltonian_dict,opt_T_ai,n_el,exact_energy)
        
        print('L-amplitude absolute difference ft-L amp, exact L_amp: \n',np.abs(L_ia-exact_bar_L_ia))
        breakpoint()
        print('L-amplitude absolute difference ft-opt L amp, exact opt_L_amp: \n',np.abs(opt_L_ai_T-opt_exact_bar_L_ia))
        print('L-amplitude absolute difference ft-opt L opt T amp, exact opt L_amp: \n',np.abs(opt_L_ai_T_opt-opt_exact_bar_L_ia))
        
        exact_density_bar_L_amp = tdcc.response_density_matrix(T_ai,exact_bar_L_ia)
        opt_exact_density_bar_L_amp = tdcc.response_density_matrix(opt_T_ai,opt_exact_bar_L_ia)

    stationary_cond = tdcc.L_stationary_cond(hamiltonian_dict,T_ai,L_ia)
    print('Higher than 1 electron can only check stationary condition to ensure L is appropriate:',stationary_cond)


if thermofield == True:
    print('Density matrix absolute difference thermofield derived - exact', np.abs(density_thermo-exact_density_mat)/np.abs(exact_density_mat))
    breakpoint()

# check density matrix 
else:
    density_T_amp = tdcc.t_density_matrix(T_ai)
    print('Density matrix absolute difference T-amp density, exact',np.abs(density_T_amp-exact_density_mat))


if response == True:
    print('Density matrix absolute difference L-amp density, exact',np.abs(density_L_amp-exact_density_mat))
    print('Density matrix absolute difference opt L-amp density, exact',np.abs(opt_L_ai_T_density_L_amp- exact_density_mat))
    print('Density matrix absolute difference opt L opt T amp density, exact',np.abs(opt_L_ai_T_opt_density_L_amp-exact_density_mat))
    
    if n_el == 1:
        print('Density matrix absolute difference Hbar L density, exact',np.abs(exact_density_bar_L_amp - exact_density_mat))
        print('Density matrix absolute difference Hbar opt L-amp density, exact',np.abs(opt_exact_density_bar_L_amp - exact_density_mat))

        


# breakpoint()
# exact_intensity = fourier_transforms(np.exp(T_0),t,t[1],exact_energy)
# exact_T0_signal = exact_intensity*np.exp(1j * exact_energy * time)
# exact_T_ai_signal = np.exp(1j * exact_energy * time)*exact_T_ai
    