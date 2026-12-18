import numpy as np
import scipy as scp
from typing import Tuple, List, Dict, Union, Callable 
import numpy as np 
import scipy as scp
import itertools as itool 
import matplotlib.pyplot as plt

# population in high temperature limit Ni,np formula stat mech 
# Its the density matrix in diagonal basis 
# Thermofield density matrix
# Initialize harmonic oscillator oscillator density matrix calculate physical density
# Simple harmonic oscillator that approximates hamiltonian
# Take diagonal components of the full hamiltonian   
# Transform physical density matrix to thermofield basis this diagonal operator
# Displacement amplitudes T_1 displacment of ground lambda_i/Omega_i          
# for aprroximate hamiltonian linear displacement + diagonal quadratic term   
def analytic_boltzmann_factor(state_energies,beta):
    boltzmann_factors = np.exp(-beta*state_energies) # partial state occupation
    
    return(boltzmann_factors)

def analytic_calculations_boltzmann(Energy_eigenvalues,beta):
        # Calculate partition function based on boltzmann dist
        analytic_boltzmann_factors = analytic_boltzmann_factor(Energy_eigenvalues,beta)
        
        # Partition function for a 1-particle system  
        Z_1 = np.sum(analytic_boltzmann_factors) 
        
        # leave room for multiparticle system 
        Z = Z_1
       
        # 1-particle partial occupation of states
        partial_occupations = analytic_boltzmann_factors /Z_1
        
        # calculate thermal internal Energy
        internal_energy = np.sum(Energy_eigenvalues * partial_occupations)

        return partial_occupations, Z, internal_energy

def compound_space_z(beta,H_tilde):
    eig_val_x, Vecs_x = np.linalg.eigh(H_tilde)
    V_0 = Vecs_x[:,0]
    Z = np.sum(((V_0)**2)*np.exp(-beta*eig_val_x))
    return(Z)

def thermofield_change_of_basis(hamiltonian):
    # place hamiltonian in tensor product basis 
    d_pq = np.eye(hamiltonian.shape[0],hamiltonian.shape[1]) 
    primitive_hamiltonian = np.kron(hamiltonian,d_pq)

    # Constants  
    physical_hilbert_dim = np.shape(hamiltonian)[0]

    # Create Uniform state vector 1st diagonal basis vector 
    u_vec = (np.ones(physical_hilbert_dim)*physical_hilbert_dim)**-0.5

    # Create set of orthogonal vectors from U to define diagonal basis vectors 
    # This is the diagonal basis vectors which need to be pruned    
    diagonal_vecs = []
    for n in range(physical_hilbert_dim):
        diagonal_vec = -(1/np.sqrt(physical_hilbert_dim))*np.copy(u_vec)
        diagonal_vec[n] +=  1
        diagonal_vecs.append(diagonal_vec)  
    # breakpoint()
    diagonal_vecs = np.array(diagonal_vecs)

    # The diagonal basis is now over-complete we need to use a lowdin procedure 
    overlap_matrix = diagonal_vecs.T@diagonal_vecs
    eig_vals_lowdin,eig_vecs_lowdin = np.linalg.eigh(overlap_matrix)

    # Check for eigenvalues that are zero they are linear dependent and can be removed 
    # this hardcoded because the there should only be 1 excess basis vector and all other eigenvalues will be 1 
    linearly_independent_eigvals = eig_vals_lowdin[1:]
    # print(linearly_independent_eigvals)

    # Remove linear dependent vector from set of eigenvectors  
    # Columns of eigh output are the eigenvectors 
    linearly_independent_vecs = eig_vecs_lowdin[:,1:]

    # Find the reduced basis set 
    # Note: columns are basis vectors  
    # Reduced basis written C_{m\lambda}
    reduced_basis = diagonal_vecs@linearly_independent_vecs

    # Create diagonal state basis including
    # Diagonal basis as C_{m\lambda} 
    diagonal_basis = np.zeros((physical_hilbert_dim,physical_hilbert_dim)) 
    diagonal_basis[:,0] = u_vec
    diagonal_basis[:,1:] = reduced_basis

    # Construct change of basis matrix for primitive tensor prod basis to diagonal tensor prod basis 
    change_of_basis_matrix = np.zeros((primitive_hamiltonian.shape))

    # necessary counter for non diagonal basis vectors in tensor product basis
    counter = 0
    
    primitive_basis_order = []
    for col in range(primitive_hamiltonian.shape[0]):
        for i in range(physical_hilbert_dim):
            for j in range(physical_hilbert_dim):
                
                primitive_basis_order.append((i,j))
                
                # map diagonal vectors to primitive tensor product basis 
                if i == j and col < (primitive_hamiltonian.shape[0])**0.5:
                    change_of_basis_matrix[:,col][i*physical_hilbert_dim+j] = diagonal_basis[i,col] 
                
                # makes sure the rest of the basis vectors from tensor product basis are in change of basis 
                # Ensure there are no diagonal components as diagonal vectors in primitive tensor prod basis is given above 
                elif col >= (primitive_hamiltonian.shape[0])**0.5 and i != j:

                    if not np.any(change_of_basis_matrix[:,col]): # if column after diagonal vectors in tensor basis is zeros    
                        
                        # column is not the first column after diagonal insertion 
                        # and column index is mod divisible by number of elements for diagonal component
                        # we add in additional displacment such that vector added never has diagonal component in primitive tensor basis  
                        if counter > 0 and col % (primitive_hamiltonian.shape[0])**0.5 == 0: 
                            counter += 1 
                        
                        # add tensor prod basis vector in orginal basis set                  
                        change_of_basis_matrix[:,col][i*physical_hilbert_dim+j+counter] = 1
                        
                        # displace vector added to new basis per each column
                        counter += 1 
    # breakpoint()
    return(change_of_basis_matrix,primitive_hamiltonian)

def depr_H_tilde_maker(hamiltonian):
    # This H_tilde_maker is deprecated due to the change of basis  
    # The hamiltonian can be written in 4 blocks 
    
    # Constants  
    physical_hilbert_dim = np.shape(hamiltonian)[0]

    ## Define  H_tilde_1 by transforming the hamiltonian to diagonal basis 
    
    # Create Uniform state vector 1st diagonal basis vector 
    u_vec = (np.ones(physical_hilbert_dim)*physical_hilbert_dim)**-0.5

    # Create set of orthogonal vectors from U to define diagonal basis vectors 
    # This is the primitive basis   
    primitive_vecs = []
    for n in range(physical_hilbert_dim):
        primitive_vec = -(1/np.sqrt(physical_hilbert_dim))*np.copy(u_vec)
        primitive_vec[n] +=  1
        primitive_vecs.append(primitive_vec)  

    primitive_vecs = np.array(primitive_vecs)

    # The primitive basis is over complete we need to use a lowdin procedure 
    overlap_matrix = primitive_vecs.T@primitive_vecs
    eig_vals_lowdin,eig_vecs_lowdin = np.linalg.eigh(overlap_matrix)
    
    # Check for eigenvalues that are zero they are linear dependent and can be removed 
    # this hardcoded because the there should only be 1 excess basis vector and all other eigenvalues will be 1 
    linearly_independent_eigvals = eig_vals_lowdin[1:]
    print(linearly_independent_eigvals)

    # Remove linear dependent vector from set of eigenvectors  
    # Columns of eigh output are the eigenvectors 
    linearly_independent_vecs = eig_vecs_lowdin[:,1:]

    # Find the reduced basis set 
    # Note: columns are basis vectors  
    # Reduced basis written C_{m\lambda}
    reduced_basis = primitive_vecs@linearly_independent_vecs
    
    # Create diagonal state basis including
    # Diagonal basis as C_{m\lambda} 
    diagonal_basis = np.zeros((physical_hilbert_dim,physical_hilbert_dim)) 
    diagonal_basis[:,0] = u_vec
    diagonal_basis[:,1:] = reduced_basis
    
    # Place hamiltonian in basis primitive basis 
    # Its diagonal in primitive basis 
    primitive_hamiltonian = np.diag(np.diag(hamiltonian))

    # Write hamiltonian as in primitive tensor product basis
    # diagonal_basis.T as C_{\lambda,m}
    H_Tilde_1 = diagonal_basis.T@primitive_hamiltonian@diagonal_basis
    

    ######################## H tilde 2 and 3  
    H_Tilde_2 = np.zeros((physical_hilbert_dim,physical_hilbert_dim*(physical_hilbert_dim)))

    for i in range(physical_hilbert_dim):
        for j in range(physical_hilbert_dim):
            for k in range(physical_hilbert_dim):
                if j == k:     
                    H_Tilde_2[i,k + physical_hilbert_dim*j] = 0 
                else: 
                    H_Tilde_2[i,k + physical_hilbert_dim*j] = diagonal_basis[j,i]*hamiltonian[j,k] 

    indices_to_keep_H2 = np.ix_([i for i in range(physical_hilbert_dim*physical_hilbert_dim) if (i // physical_hilbert_dim) != (i % physical_hilbert_dim)])[0]
    H_Tilde_2 = H_Tilde_2[:,indices_to_keep_H2]
    H_Tilde_3 = H_Tilde_2.T
    
    
    ######################## Htilde 4     
    d_tilde = np.eye((physical_hilbert_dim))

    h_4 = np.kron(d_tilde,hamiltonian) # The element only exist if the hamiltonian is diagonal in tilde basis  

    # Generate indices to keep (n \neq l_tilde)
    indices_to_keep_H4 = [i for i in range(physical_hilbert_dim*physical_hilbert_dim) if (i // physical_hilbert_dim) != (i % physical_hilbert_dim)]

    # Slice the matrix
    H_tilde_4 = h_4[np.ix_(indices_to_keep_H4, indices_to_keep_H4)]


    # Build H Tilde 
    H_tilde = np.zeros((physical_hilbert_dim**2,physical_hilbert_dim**2))
    H_tilde[:physical_hilbert_dim,:physical_hilbert_dim] = H_Tilde_1
    H_tilde[:physical_hilbert_dim, physical_hilbert_dim:] = H_Tilde_2 
    H_tilde[physical_hilbert_dim:,:physical_hilbert_dim] = H_Tilde_3
    H_tilde[physical_hilbert_dim:,physical_hilbert_dim:] = H_tilde_4
    return(H_tilde)

def H_tilde_maker(hamiltonian):
    change_of_basis_mat, primitive_hamiltonian = thermofield_change_of_basis(hamiltonian)
    H_tilde = change_of_basis_mat.T@primitive_hamiltonian@change_of_basis_mat
    return(H_tilde)

def H_tilde_partition(H_tilde):
    # check that partitions is correct
    H_tilde_dict = { 
        'h_ia': H_tilde[0:1,1:],
        'h_ai': H_tilde[1:,0:1],
        'h_ij': H_tilde[:1,:1],
        'h_ab': H_tilde[1:,1:],
    }
    return(H_tilde_dict)

def T_inits(H_tilde_dict):
    
    T_0 = 0 
    T_ai = np.zeros((H_tilde_dict['h_ai'].shape))
    return(T_0,T_ai)

def boltzmann_thermofield_prop(dT_ai,H_dict): 
    
    dT_H = np.zeros(np.shape(dT_ai),dtype=complex)
    dT_H += H_dict['h_ai']
    dT_H += np.einsum('ac,ci->ai', H_dict['h_ab'], dT_ai)
    dT_H -= np.einsum('ak,ki->ai', dT_ai, H_dict['h_ij'])
    dT_H -= np.einsum('ak,kc,ci->ai', dT_ai,H_dict['h_ia'],dT_ai)
      
    dT_ai = dT_H  
    return (dT_ai)

def euler_solver(T_initial,T_final,number_of_steps,H):
 
    # initialize the temperature values for graphing
    kb = 1
    beta_final = 1/(kb*T_final)
    dtau = beta_final/number_of_steps 
    beta_values = np.linspace(dtau, beta_final, number_of_steps) 
    
    # initial partition func 
    t_0 = T_initial[0] 
    T_ai = T_initial[1]

    real_temp_values = 1. / (kb * beta_values)
    
    partition_results = []
    internal_energy_results = []
    
    for i in range(number_of_steps):
        # integration kernel
        dT_ai = boltzmann_thermofield_prop(T_ai,H)
        t_0 -= dtau*((np.trace(H['h_ij']) +  np.einsum('ia,ai->',H['h_ia'],T_ai)))
        T_ai -= dtau*dT_ai 
    
        # properties 
        U_t = (np.trace(H['h_ij']) +  (np.einsum('ia,ai->',H['h_ia'],T_ai)))
        
        # Append results
        partition_results.append(np.exp(t_0))
        internal_energy_results.append(U_t)
        
    return(real_temp_values,internal_energy_results,partition_results)

def derivative_func(t,y,H_dict):
    # print(f"Integrating at t={t}")
    # unpack and reshape arrays for computation 
    t_0 = y[0]
    T_ai = y[1:].reshape((H_dict['h_ai'].shape))
    
    # calculate the derivatives 
    dT_ai = -boltzmann_thermofield_prop(T_ai,H_dict)
    dt_0 = -((np.trace(H_dict['h_ij']) +  np.einsum('ia,ai->',H_dict['h_ia'],T_ai))) 
    
    # flatten and concat derivative arrays for propagation
    y_dt = np.concatenate((np.array([dt_0]),dT_ai.flatten()))
    
    return(y_dt)

def time_derivative_func(t,y,H_dict):
    # print(f"Integrating at t={t}")
    # unpack and reshape arrays for computation 
    t_0 = y[0]
    T_ai = y[1:].reshape((H_dict['h_ai'].shape))
    
    # calculate the derivatives 
    dT_ai = boltzmann_thermofield_prop(T_ai,H_dict)
    dt_0 = ((np.trace(H_dict['h_ij']) +  np.einsum('ia,ai->',H_dict['h_ia'],T_ai))) 
    
    # flatten and concat derivative arrays for propagation
    y_dt = -1j*np.concatenate((np.array([dt_0]),dT_ai.flatten()))
    # breakpoint()
    return(y_dt)

def de_time_solver(T_initial,final_time,stepsize,H):
   
    # Initial t-amps 
    t_0 = T_initial[0] 
    T_ai = T_initial[1]

    # Flattened init amps 
    init_amps = np.concatenate((np.array([t_0]),T_ai.flatten()),dtype=complex)

    # times 
    init_time = 0
    hbar = .6582119569
    time_range = np.arange(init_time,final_time+stepsize,stepsize)/hbar
        
    # Forward integration 
    y_sol = scp.integrate.solve_ivp(time_derivative_func,(init_time, (time_range[-1])), init_amps, 
                                t_eval=(time_range), 
                                args=(H,),method='DOP853',rtol=1e-12,atol=1e-14)
    # breakpoint()
    # Solutions 
    t_0_values = np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))])
    t_ai_values = np.array([y_sol.y.T[i][1:].reshape((H['h_ai'].shape)) for i in range(len(y_sol.t))])
    
    return(time_range,t_0_values,t_ai_values)

def ft_t_ai_amplitude_calculator(eigenvalue:float,
                              time: np.array,
                              T_0_amplitudes:np.array,
                              T_ai_amplitudes:np.array,
                              L_ia_amplitudes = None,
                              ) -> Tuple[float,np.array]:
    """ Calculates integral amplitudes for both the autocorrelation function and T_ai amplitudes for a given eigenvalue 

    Parameters
    ----------
    Hamiltonian_dict : np.array
        Orbital hamiltonian 
    eigenvalue : float
        Eigenvalue that you would like probed 
    time : np.array
        Equidistant points of the time interval which will be integrated  
    T_0_amplitudes : np.array
        T_0 values from finding the autocorrelation function in peak detection integrating 
    T_ai_amplitudes : np.array
        T_0 values from finding the autocorrelation function in peak detection integrating 
    interaction_picture : bool, optional
        Transforms the hamiltonian to interaction picture, by default False
    n_occ : bool, optional
        number of electrons for in system used in the interaction picture only, by default False
    thermofield : bool, optional
        Transforms hamiltonian into thermofield Hamiltonian, by default False

    Returns
    -------
    Tuple[float,np.array]
        returns the integrated e^{s_0} and C^a_i matrix 
    """
    window = np.hanning(2*len(time)-1)[len(time)-1:] 
    integrand_T_0 = np.exp(1j*eigenvalue*time) * np.exp(T_0_amplitudes)*window
    integrand_T_ai = (integrand_T_0[:,np.newaxis,np.newaxis]*T_ai_amplitudes)
     
    ft_T_0 = (np.trapezoid(integrand_T_0,time) + np.trapezoid(np.conj(integrand_T_0),time))
    ft_T_ai = (np.trapezoid(integrand_T_ai,time,axis=0) + np.trapezoid(np.conj(integrand_T_ai),time,axis=0))
    
    T_ai = ft_T_ai/ft_T_0 

    
    if L_ia_amplitudes is not None:
        L_0_contraction = 1-np.einsum('tia,tai->t',L_ia_amplitudes,T_ai_amplitudes)
        integrand_L_0 = np.exp(1j*eigenvalue*time)*np.exp(-T_0_amplitudes)*L_0_contraction
        integrand_L_ia = (np.exp(1j*eigenvalue*time)*np.exp(-T_0_amplitudes))[:,np.newaxis,np.newaxis]*L_ia_amplitudes
        
        ft_L_0 = np.trapezoid(integrand_L_0,time) + np.trapezoid(np.conj(integrand_L_0),time)
        ft_L_ia = np.trapezoid(integrand_L_ia,time,axis=0) + np.trapezoid(np.conj(integrand_L_ia),time,axis=0)
        
        L_ia = ft_L_ia/ft_L_0 
        
        return(T_ai,L_ia)
    # breakpoint()
    return(T_ai,ft_T_0)

# TNOE 

# TNOE 
def tnoe_quantities(hamiltonian):
    dim_hilbert_space = hamiltonian.shape[0] 
    ref_density = np.eye(dim_hilbert_space)/dim_hilbert_space
    normal_ordered_hamiltonian = {}
    normal_ordered_hamiltonian[0] = np.einsum('pq,qp->',hamiltonian,ref_density)
    normal_ordered_hamiltonian[1] = hamiltonian - normal_ordered_hamiltonian[0]*np.eye(dim_hilbert_space) 
    normal_ordered_hamiltonian['d0'] = ref_density
    return normal_ordered_hamiltonian

def tnoe_thermal_derivative_func(t,y,H_dict):
    t_0 = y[0]
    T_ai = y[1:].reshape((H_dict[1].shape))
    
    E_t = H_dict[0] + np.einsum('pr,rs,sp->',H_dict[1],T_ai,H_dict['d0']) 
    R = H_dict[1] + np.einsum('pr,rq->pq',H_dict[1],T_ai) - np.einsum('pr,rs,sp->',H_dict[1],T_ai,H_dict['d0'])*T_ai
    r_0 = np.einsum('pq,qp->',R,H_dict['d0'])
    R_tilde =  R - r_0*np.eye(H_dict[1].shape[0])
    
    dt_0 = E_t
    dT_ai = R_tilde
    y_dt = -np.concatenate((np.array([dt_0]),dT_ai.flatten()))
    return(y_dt) 

def tnoe_time_derivative_func(t,y,H_dict):
    t_0 = y[0]
    T_ai = y[1:].reshape((H_dict[1].shape))
    
    E_t = H_dict[0] + np.einsum('pr,rs,sp->',H_dict[1],T_ai,H_dict['d0']) 
    R = H_dict[1] + np.einsum('pr,rq->pq',H_dict[1],T_ai) - np.einsum('pr,rs,sp->',H_dict[1],T_ai,H_dict['d0'])*T_ai
    r_0 = np.einsum('pq,qp->',R,H_dict['d0'])
    R_tilde =  R - r_0*np.eye(H_dict[1].shape[0])
    
    dt_0 = E_t
    dT_ai = R_tilde
    y_dt = -1j*np.concatenate((np.array([dt_0]),dT_ai.flatten()))
    return(y_dt) 

def tnoe_time_solver(T_initial,final_time,stepsize,H):
   
    # Flattened init amps 
    init_amps = np.concatenate((np.array([0]),np.zeros_like(H[1].flatten())),dtype=complex)

    # times 
    init_time = 0
    hbar = .6582119569
    time_range = np.arange(init_time,final_time+stepsize,stepsize)/hbar
        
    # Forward integration 
    y_sol = scp.integrate.solve_ivp(tnoe_time_derivative_func,(init_time, (time_range[-1])), init_amps, 
                                t_eval=(time_range), 
                                args=(H,),method='DOP853',rtol=1e-12,atol=1e-14)

    # Solutions 
    t_0_values = np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))])
    t_ai_values = np.array([y_sol.y.T[i][1:].reshape((H[1].shape)) for i in range(len(y_sol.t))])
    
    return(time_range,t_0_values,t_ai_values)



def de_solver(T_initial,beta,H):

    # Initial partition func 
    t_0 = T_initial[0] 
    T_ai = T_initial[1]

    beta_initial = beta[0]
    beta_final = beta[-1] 
    # Flattened init amps 
    init_amps = np.concatenate((np.array([t_0]),T_ai.flatten()))
    
    
    
    # Backwards integration 
    y_sol = scp.integrate.solve_ivp(derivative_func,(beta_initial, beta_final), init_amps, 
                                t_eval=(beta), 
                                args=(H,),method='DOP853',rtol=1e-12,atol=1e-14)
    # breakpoint()
    # Solutions 
    # flip the axis of solutions to match temperature range
    t_0_values = np.exp(np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))]))
    # pick the 0 axis to flip  
    t_ai_values = np.array([y_sol.y.T[i][1:].reshape((H['h_ai'].shape)) for i in range(len(y_sol.t))])
    
    return(beta,t_0_values,t_ai_values)


def tnoe_thermal_solver(T_initial,beta,H):
    
    # Flattened init amps 
    init_amps = np.concatenate((np.array([0]),np.zeros_like(H[1].flatten())))
    
    beta_initial = beta[0]
    beta_final = beta[-1] 
        
    # Backwards integration 
    y_sol = scp.integrate.solve_ivp(tnoe_thermal_derivative_func,(beta_initial, beta_final), init_amps, 
                                t_eval=(beta), 
                                args=(H,),method='DOP853',rtol=1e-12,atol=1e-14)
    
    # Solutions 
    # flip the axis of solutions to match temperature range
    t_0_values = np.exp(np.array([y_sol.y.T[i][:1] for i in range(len(y_sol.t))]))
    # pick the 0 axis to flip  
    t_ai_values = np.array([y_sol.y.T[i][1:].reshape((H[1].shape)) for i in range(len(y_sol.t))])
    
    return(beta,t_0_values,t_ai_values)


def analytic_results_boltzmann(beta,Hamiltonian):

    # 1 site state energies 
    state_energies = np.linalg.eigvalsh(Hamiltonian)
    occupation_results = []
    Z_results = []
    internal_energy_results = []
    
    
    for t in (beta):
        
        partial_occupations, Z, internal_energy = analytic_calculations_boltzmann(state_energies,t)
        occupation_results.append(partial_occupations)
        Z_results.append(Z)
        internal_energy_results.append(internal_energy)
    # breakpoint()
    return(beta,internal_energy_results,occupation_results,Z_results)

def random_symmetric_non_degenerate(n, seed=None):
    '''Generate a random real symmetric matrix of size n x n with non-degenerate eigenvalues.'''
    import numpy as np
    rng = np.random.default_rng(seed)
    while True:
        A = rng.normal(size=(n, n))
        S = (A + A.T) / 2
        eigs = np.linalg.eigvalsh(S)
        # Check for non-degeneracy (all eigenvalues are distinct)
        if np.all(np.abs(np.diff(np.sort(eigs))) > 1e-10):
            return S

def random_symmetric_non_degenerate_int(n, int_min=-10, int_max=10, seed=None):
    '''
    Generate a random symmetric integer matrix of size n x n with non-degenerate eigenvalues.
    Entries are sampled uniformly from [int_min, int_max].
    '''
    import numpy as np
    rng = np.random.default_rng(seed)
    while True:
        # Sample random integers for upper triangle including diagonal
        A = rng.integers(int_min, int_max + 1, size=(n, n))
        # Force symmetry
        S = np.triu(A)
        S = S + S.T - np.diag(np.diag(S))
        eigs = np.linalg.eigvalsh(S)
        # Check for non-degeneracy (all eigenvalues are distinct)
        if np.all(np.abs(np.diff(np.sort(eigs))) > 1e-10):
            return S
        

def greedy_pair(a, b, tol=None):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    cost = np.abs(a[:, None] - b[None, :])

    # all (i, j) candidates sorted by distance (stable, so ties keep index order)
    flat = np.argsort(cost, axis=None, kind="stable")
    ii, jj = np.unravel_index(flat, cost.shape)

    used_a = np.zeros(len(a), bool)
    used_b = np.zeros(len(b), bool)
    pairs = []                                  # (idx_a, idx_b, distance)

    for i, j in zip(ii, jj):
        if tol is not None and cost[i, j] > tol:
            break                               # sorted, so all later ones are worse
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = used_b[j] = True
        pairs.append((int(i), int(j), float(cost[i, j])))
        if len(pairs) == min(len(a), len(b)):
            break

    left_a = np.flatnonzero(~used_a)            # original indices of leftovers
    left_b = np.flatnonzero(~used_b)
    return pairs, left_a, left_b # pairs are organized (a_element,b_element)

def energy_eqaution(T_ai,hamiltonian_dict):
    energy = np.trace(hamiltonian_dict['h_ij'])+  np.einsum('ia,ai->',hamiltonian_dict['h_ia'],T_ai)
    return(energy)

def retrieve_physical_density_matrix(hamiltonian,t_ai):
    hilbert_space_dim =  hamiltonian.shape[0]
    C, H_product_basis = thermofield_change_of_basis(hamiltonian)
    
    density_mat = np.zeros((hilbert_space_dim**2,hilbert_space_dim**2))
    density_mat[0,0] = 1    
    density_mat[1:, 0] = t_ai.reshape(hilbert_space_dim**2 - 1)
    density_mat = C@density_mat@C.T
    physical_density_mat = density_mat[:,0].reshape(hilbert_space_dim,hilbert_space_dim)
    
    return(physical_density_mat)

def tnoe_density_matrix(eigenvalue:float,
                            time: np.array,
                            T_0_amplitudes:np.array,
                            T_ai_amplitudes:np.array,
                            tnoe_dict):
    
    window = np.hanning(2*len(time)-1)[len(time)-1:]
    integrand_T_0 = np.exp(1j*eigenvalue*time) * np.exp(T_0_amplitudes.flatten())*window
    integrand_T_ai = (integrand_T_0[:,np.newaxis,np.newaxis]*(np.einsum('tpr,rq->tpq',T_ai_amplitudes,tnoe_dict['d0']) + tnoe_dict['d0']))
    density_mat = np.trapezoid(integrand_T_ai,time,axis=0) + np.trapezoid(integrand_T_ai.conj(),time,axis=0)
    norm_coeff = np.trapezoid(integrand_T_0,time) + np.trapezoid(integrand_T_0.conj(),time)
    density_mat /= norm_coeff
    
    return(density_mat)