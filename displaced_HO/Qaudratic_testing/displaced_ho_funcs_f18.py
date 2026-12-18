import numpy as np
import scipy as sci
from typing import Callable 

def tdcc_differential_eqn_func(hamiltonian:dict,t_amps:dict):
    
    h_0 = hamiltonian[(0,0)]
    h_0_i = hamiltonian[(0,1)]
    h_i_0 = hamiltonian[(1,0)]
    h_i_j = hamiltonian[(1,1)]
    h_ij_0 = hamiltonian[(2,0)]
    h_0_ij = hamiltonian[(0,2)]
    
    t_0 = t_amps[0]
    t_i = t_amps[1]
    t_ij = t_amps[2]

    dT_dict ={}
    
    # hirata
    # dT_dict[0]  = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) 
    #         + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)
    #         + 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))

    # dT_dict[1] = (hamiltonian[(1,0)] + np.einsum('ui,i->u',hamiltonian[(1,1)],t_i) 
    #     + np.einsum('i,iu->u',hamiltonian[(0,1)],t_ij) 
    #     + np.einsum('ij,i,ju->u',hamiltonian[(0,2)],t_i,t_ij))
    
    # dT_dict[2] = (hamiltonian[(2,0)]+ 
    #     + np.einsum('vi,iu->uv',hamiltonian[(1,1)],t_ij) 
    #     + np.einsum('ui,iv->uv',hamiltonian[(1,1)],t_ij) 
    #     + 0.5*np.einsum('ij,iu,jv->uv',hamiltonian[(0,2)],t_ij,t_ij) 
    #     + 0.5*np.einsum('ij,iv,ju->uv',hamiltonian[(0,2)],t_ij,t_ij))
    
    
    # Mine for comparsion
    # a = (h_0
    #                     + np.einsum('i,i->',h_0_i,t_i)
    #                     + 0.5*np.einsum('ij,i,j->',h_0_ij,t_i,t_i)
    #                     + 0.5*np.einsum('ij,ij->',h_0_ij,t_ij))
    # b= (h_i_0 
    #                     + np.einsum('ij,j->i',h_i_j,t_i)
    #                     + np.einsum('j,ij->i',h_0_i,t_ij) 
    #                     + np.einsum('jk,j,ik->i',h_0_ij,t_i,t_ij))
    # c = (h_ij_0
    #                     + np.einsum('ik,jk->ij',h_i_j,t_ij) 
    #                     + np.einsum('jk,ik->ij',h_i_j,t_ij) 
    #                     + 0.5*np.einsum('kl,kj,il->ij',h_0_ij,t_ij,t_ij)
    #                     + 0.5*np.einsum('kl,ki,jl->ij',h_0_ij,t_ij,t_ij))
    # Test to check if hiratas and mine are the same
    # if (np.abs(b-dT_dict[1])>= 1E-14).any() or (np.abs(c-dT_dict[2])>= 1E-14).any():
    #     breakpoint()
    
    
    # my original indicies
    dT_dict[0] = (h_0
                        + np.einsum('i,i->',h_0_i,t_i)
                        + 0.5*np.einsum('ij,i,j->',h_0_ij,t_i,t_i)
                        + 0.5*np.einsum('ij,ij->',h_0_ij,t_ij))
    dT_dict[1] = (h_i_0 
                        + np.einsum('ij,j->i',h_i_j,t_i)
                        + np.einsum('j,ij->i',h_0_i,t_ij) 
                        + np.einsum('jk,j,ik->i',h_0_ij,t_i,t_ij))
    dT_dict[2] = (h_ij_0
                        + np.einsum('ik,jk->ij',h_i_j,t_ij) 
                        + np.einsum('jk,ik->ij',h_i_j,t_ij) 
                        + 0.5*np.einsum('kl,kj,il->ij',h_0_ij,t_ij,t_ij)
                        + 0.5*np.einsum('kl,ki,jl->ij',h_0_ij,t_ij,t_ij))
    # breakpoint()
    
    return(dT_dict)


def thermofield_integrand(t,y:np.array,hamiltonian:dict,d_e:Callable):
    t_amps = {}
    t_amps[0],t_amps[1],t_amps[2] = (y[0],  
                            y[1:hamiltonian[(1,0)].shape[0]+1],
                            y[1+hamiltonian[(1,0)].shape[0]:])
    #reshape
    t_amps[1] = t_amps[1].reshape(hamiltonian[(1,0)].shape)
    t_amps[2] = t_amps[2].reshape(hamiltonian[(1,1)].shape)
    
    # call differential eqn
    dT_dict = d_e(hamiltonian,t_amps)

    # return flattened t-amps
    # breakpoint()
    dT_flat = -1*np.concatenate(
        (np.array([dT_dict[0]],dtype=complex),
        dT_dict[1].flatten(),
        dT_dict[2].flatten()),dtype=complex)
    # dT_flat = -1*np.concatenate((dT_dict[0],dT_dict[1].flatten(),dT_dict[2].flatten()),dtype=complex)
    # breakpoint()
    return(dT_flat)

def integrand(t,y:np.array,hamiltonian:dict,d_e:Callable):
    # breakpoint()
    t_amps = {}
    # extract t_amps
    # scipy specific function reshapes t-amps from flat 
    t_amps[0],t_amps[1],t_amps[2] = (y[0],  
                            y[1:hamiltonian[(1,0)].shape[0]+1],
                            y[1+hamiltonian[(1,0)].shape[0]:])
    #reshape
    t_amps[1] = t_amps[1].reshape(hamiltonian[(1,0)].shape)
    t_amps[2] = t_amps[2].reshape(hamiltonian[(0,2)].shape)
    
    # call differential eqn
    dT_dict = d_e(hamiltonian,t_amps)
    # breakpoint()
    # return flattened t-amps
    # breakpoint()
    # dT_flat = -1j*np.concatenate(
    #     (np.array([dT_dict[0]],dtype=complex),
    #     dT_dict[1].flatten(),
    #     dT_dict[2].flatten()),dtype=complex)
    # breakpoint()
    dT_flat = -1j*np.concatenate((dT_dict[0],dT_dict[1].flatten(),dT_dict[2].flatten()),dtype=complex)
    return(dT_flat)

def solver_hot(hamiltonian_dict:dict,final_time:float,step_size:float
           ,thermofield_prop=False,thermofield=False,temp_range=None,
           init_temp=None,init_density=None,time_prop=False,ref_temp=None):
    
    ode_func = tdcc_differential_eqn_func
    propagation = integrand
    init_amps = np.concatenate([np.array([0],dtype=complex),
                 np.zeros((hamiltonian_dict[(1,0)].shape),dtype=complex).flatten(),
                 np.zeros((hamiltonian_dict[(1,1)].shape),dtype=complex).flatten()])
    
    final_time = final_time+step_size
    evaluated_range = np.arange(0, final_time + step_size, step_size)
    init_time = 0 
    
    if thermofield == True:
        hilbert_dim = hamiltonian_dict[(1,1)].shape[0]
        thermofield_hamiltonian_dict,coeffs,factor = thermofield_transform(hamiltonian_dict,ref_temp=ref_temp)
    
    if thermofield_prop == True: 
        propagation = thermofield_integrand

        evaluated_range = temp_range
        init_temp = temp_range[0]
        init_amps = initial_tamplitudes_hot(hamiltonian_dict,coeffs,init_temp,temp_var=init_density)
        init_time = init_temp
        final_time = evaluated_range[-1] 
        hamiltonian_dict = thermofield_hamiltonian_dict.copy()
        breakpoint()
    
    if time_prop == True and thermofield == True:
        init_amps = initial_tamplitudes(hamiltonian_dict,coeffs,init_temp=0.5,temp_var= init_density)
        hamiltonian_dict = thermofield_hamiltonian_dict
        # init_amps = init_amps = np.concatenate([np.array([0],dtype=complex),
        #          np.zeros((hamiltonian_dict[(1,0)].shape),dtype=complex).flatten(),
        #          np.zeros((hamiltonian_dict[(1,1)].shape),dtype=complex).flatten()]) 
        init_amps = init_amps.astype(complex) 
        breakpoint()
    arguments = (hamiltonian_dict,ode_func) 
    solv = sci.integrate.solve_ivp(propagation,(init_time, final_time), init_amps, 
                                t_eval=evaluated_range, 
                                args=(arguments),method='DOP853',rtol=1e-10,atol=1e-12)
    
    # retrieve elements in correct shape
    t_0_t = np.array([(solv.y.T)[i][0] for i in range(len(solv.t))])
    
    t_i_t = np.array([solv.y.T[i][1:np.prod(hamiltonian_dict[(1,0)].shape)+1].reshape((hamiltonian_dict[(1,0)].shape)) for i in range(len(solv.t))])
    
    t_ij_t = np.array([solv.y.T[i][1+np.prod(hamiltonian_dict[(1,0)].shape):].reshape((hamiltonian_dict[(1,1)].shape))
                     for i in range(len(solv.t))])
    breakpoint()
    
    n_occ = []
    d_ij = []
    internal_energy = []
    extra = [t_i_t,t_ij_t]
    if thermofield == True:
        arr_outline = int(len(t_i_t[0])/2)
        sinh = coeffs[0]
        cosh = coeffs[1]
        sinh2 = np.diag(np.diag(np.outer(sinh,sinh))) 
        sinhcosh = np.outer(sinh,cosh)        
        
        for i in range(len(solv.t)):
            U = (hamiltonian_dict[0,0]
                        + np.einsum('i,i->',hamiltonian_dict[0,1],t_i_t[i])
                        + 0.5*np.einsum('ij,i,j->',hamiltonian_dict[0,2],t_i_t[i],t_i_t[i])
                        + 0.5*np.einsum('ij,ij->',hamiltonian_dict[0,2],t_ij_t[i]))
            # breakpoint()
            t_bi_aj_t =np.outer(t_i_t[i][arr_outline:],t_i_t[i][:arr_outline])
            t_biaj_t = t_ij_t[i][arr_outline:,:arr_outline]
            d_ij_t = sinhcosh*(t_biaj_t)+sinh2 + sinhcosh*((t_bi_aj_t))
            if np.prod(d_ij_t.shape) <= 1:
                occ_numbers=d_ij_t.flatten() 
            else:
                occ_numbers = np.linalg.eigvalsh(d_ij_t)
            d_ij.append(d_ij_t)
            n_occ.append(occ_numbers)
            internal_energy.append(U)
        d_ij = np.array(d_ij)
        extra = [t_i_t,t_ij_t,hamiltonian_dict,coeffs,factor,internal_energy]
    
    return(solv.t,t_0_t,n_occ,internal_energy,d_ij,extra)

def solver(hamiltonian_dict:dict,final_time:float,step_size:float
           ,thermofield_prop=False,thermofield=False,temp_range=None,
           init_temp=None,init_density=None,time_prop=False,ref_temp=None):
    
    ode_func = tdcc_differential_eqn_func
    propagation = integrand
    init_amps = np.concatenate([np.array([0],dtype=complex),
                 np.zeros((hamiltonian_dict[(1,0)].shape),dtype=complex).flatten(),
                 np.zeros((hamiltonian_dict[(1,1)].shape),dtype=complex).flatten()])
    
    final_time = final_time+step_size
    evaluated_range = np.arange(0, final_time + step_size, step_size)
    init_time = 0 
    
    if thermofield == True:
        hilbert_dim = hamiltonian_dict[(1,1)].shape[0]
        thermofield_hamiltonian_dict,coeffs,factor = thermofield_transform(hamiltonian_dict,ref_temp=ref_temp)
    
    if thermofield_prop == True: 
        propagation = thermofield_integrand

        evaluated_range = temp_range
        init_temp = temp_range[0]
        init_amps = initial_tamplitudes(hamiltonian_dict,coeffs,init_temp,temp_var=init_density)
        init_time = init_temp
        final_time = evaluated_range[-1] 
        hamiltonian_dict = thermofield_hamiltonian_dict.copy()
        breakpoint()
    
    if time_prop == True and thermofield == True:
        init_amps = initial_tamplitudes(hamiltonian_dict,coeffs,init_temp=0.5,temp_var= init_density)
        hamiltonian_dict = thermofield_hamiltonian_dict
        # init_amps = init_amps = np.concatenate([np.array([0],dtype=complex),
        #          np.zeros((hamiltonian_dict[(1,0)].shape),dtype=complex).flatten(),
        #          np.zeros((hamiltonian_dict[(1,1)].shape),dtype=complex).flatten()]) 
        init_amps = init_amps.astype(complex) 
        breakpoint()
    arguments = (hamiltonian_dict,ode_func) 
    solv = sci.integrate.solve_ivp(propagation,(init_time, final_time), init_amps, 
                                t_eval=evaluated_range, 
                                args=(arguments),method='DOP853',rtol=1e-10,atol=1e-12)
    
    # retrieve elements in correct shape
    t_0_t = np.array([(solv.y.T)[i][0] for i in range(len(solv.t))])
    
    t_i_t = np.array([solv.y.T[i][1:np.prod(hamiltonian_dict[(1,0)].shape)+1].reshape((hamiltonian_dict[(1,0)].shape)) for i in range(len(solv.t))])
    
    t_ij_t = np.array([solv.y.T[i][1+np.prod(hamiltonian_dict[(1,0)].shape):].reshape((hamiltonian_dict[(1,1)].shape))
                     for i in range(len(solv.t))])
    breakpoint()
    
    n_occ = []
    d_ij = []
    internal_energy = []
    extra = [t_i_t,t_ij_t]
    if thermofield == True:
        arr_outline = int(len(t_i_t[0])/2)
        sinh = coeffs[0]
        cosh = coeffs[1]
        sinh2 = np.diag(np.diag(np.outer(sinh,sinh))) 
        sinhcosh = np.outer(sinh,cosh)        
        
        for i in range(len(solv.t)):
            U = (hamiltonian_dict[0,0]
                        + np.einsum('i,i->',hamiltonian_dict[0,1],t_i_t[i])
                        + 0.5*np.einsum('ij,i,j->',hamiltonian_dict[0,2],t_i_t[i],t_i_t[i])
                        + 0.5*np.einsum('ij,ij->',hamiltonian_dict[0,2],t_ij_t[i]))
            # breakpoint()
            t_bi_aj_t =np.outer(t_i_t[i][arr_outline:],t_i_t[i][:arr_outline])
            t_biaj_t = t_ij_t[i][arr_outline:,:arr_outline]
            d_ij_t = sinhcosh*(t_biaj_t)+sinh2 + sinhcosh*((t_bi_aj_t))
            if np.prod(d_ij_t.shape) <= 1:
                occ_numbers=d_ij_t.flatten() 
            else:
                occ_numbers = np.linalg.eigvalsh(d_ij_t)
            d_ij.append(d_ij_t)
            n_occ.append(occ_numbers)
            internal_energy.append(U)
        d_ij = np.array(d_ij)
        extra = [t_i_t,t_ij_t,hamiltonian_dict,coeffs,factor,internal_energy]
    
    return(solv.t,t_0_t,n_occ,internal_energy,d_ij,extra)


def get_auto_correlation_func():
    # strips desired t_0 element for each step in time
    return()


def thermo_differential_eqn_func(hamiltonian:dict,t_amps:dict):
    # attempt imaginary time prop rather than tau prop 
    
    return(t_amps)

def thermofield_transform(hamiltonian:dict,ref_temp):
    # bogoliubov transforms hamiltonian 
    # bogolibov constants 
    hbar = 1
    
    freqs = np.diag(hamiltonian[(1,1)])
    if np.sum(hamiltonian[(1,1)].shape) <= 1:
        freqs = hamiltonian[(1,1)]
    
    cosh = (1-np.exp(-ref_temp*freqs))**-0.5
    sinh = np.exp(-ref_temp*freqs*0.5)*((1-np.exp(-ref_temp*freqs))**-0.5)
    # breakpoint()
    # breakpoint()
    # initialize transformed hamiltonian 
    hilbert_dim = hamiltonian[(2,0)].shape[0]
    thermofield_dim = 2*hilbert_dim # change shape to be correct 
    
    H_bar_dict = {}
        
    if np.sum(hamiltonian[(1,1)].shape) <= 1: 
        H_bar_dict[(0,0)] = hamiltonian[(0,0)] + np.einsum('i,i,i->',sinh,sinh,hamiltonian[(1,1)]) # scalar entry 
    else:
        H_bar_dict[(0,0)] = hamiltonian[(0,0)] + np.einsum('i,i,ii->',sinh,sinh,hamiltonian[(1,1)]) # scalar entry
    
    H_bar_dict[(1,0)] = np.zeros(thermofield_dim,dtype=complex)
    H_bar_dict[(0,1)] = np.zeros(thermofield_dim,dtype=complex)
    H_bar_dict[(1,1)] = np.zeros((thermofield_dim,thermofield_dim),dtype=complex)
    H_bar_dict[(2,0)] = np.zeros((thermofield_dim,thermofield_dim),dtype=complex)
    H_bar_dict[(0,2)] = np.zeros((thermofield_dim,thermofield_dim),dtype=complex)
    
    # initialize hamiltonian ordering 
    cosh_i_sinh_j = np.einsum('i,j ->ij',cosh,sinh)
    sinh_i_cosh_j = np.einsum('i,j ->ij',sinh,cosh)
    sinh_i_sinh_j = np.einsum('i,j ->ij',sinh,sinh)
    cosh_i_cosh_j = np.einsum('i,j ->ij',cosh,cosh)
    
    # a and then b
    H_bar_dict[(1,0)][:hilbert_dim] = cosh*hamiltonian[(1,0)]
    H_bar_dict[(1,0)][hilbert_dim:] = sinh*hamiltonian[(0,1)]
    H_bar_dict[(0,1)][:hilbert_dim] = cosh*hamiltonian[(0,1)]
    H_bar_dict[(0,1)][hilbert_dim:] = sinh*hamiltonian[(1,0)]
    
    H_bar_dict[(1,1)][:hilbert_dim,:hilbert_dim] = cosh_i_cosh_j*hamiltonian[(1,1)]  # top left
    # This term bottom left my need to einsumed since its since sinh_i sinh_j h^j_i
    H_bar_dict[(1,1)][hilbert_dim:,hilbert_dim:] = sinh_i_sinh_j*hamiltonian[(1,1)]  # bottom right
    H_bar_dict[(1,1)][:hilbert_dim,hilbert_dim:] = cosh_i_sinh_j*hamiltonian[(2,0)]  # top right
    H_bar_dict[(1,1)][hilbert_dim:,:hilbert_dim] = sinh_i_cosh_j*hamiltonian[(0,2)]  # bottom left

    H_bar_dict[(2,0)][:hilbert_dim,:hilbert_dim] = cosh_i_cosh_j*hamiltonian[(2,0)]  # top left
    H_bar_dict[(2,0)][hilbert_dim:,hilbert_dim:] = sinh_i_sinh_j*hamiltonian[(0,2)]  # bottom right
    H_bar_dict[(2,0)][:hilbert_dim,hilbert_dim:] = cosh_i_sinh_j*hamiltonian[(1,1)]  # top right
    H_bar_dict[(2,0)][hilbert_dim:,:hilbert_dim] = sinh_i_cosh_j*hamiltonian[(1,1)]  # bottom left 
    
    H_bar_dict[(0,2)][:hilbert_dim,:hilbert_dim] = cosh_i_cosh_j*hamiltonian[(2,0)]  # top left
    H_bar_dict[(0,2)][hilbert_dim:,hilbert_dim:] = sinh_i_sinh_j*hamiltonian[(0,2)]  # bottom right
    H_bar_dict[(0,2)][:hilbert_dim,hilbert_dim:] = cosh_i_sinh_j*hamiltonian[(1,1)]  # top right
    H_bar_dict[(0,2)][hilbert_dim:,:hilbert_dim] = sinh_i_cosh_j*hamiltonian[(1,1)]  # bottom left
    
    bogoliubov_coeffs = [sinh,cosh]
    factor = 1
    breakpoint()
    if thermo_factor := False:
        factor = np.max(cosh)
        for key in H_bar_dict.keys():
            H_bar_dict[key] *= 1/factor
    breakpoint()

    return(H_bar_dict,bogoliubov_coeffs,factor)

def exact_hamiltonian(hamiltonian,not_DHO=False):
    
    exact_hamiltonian = {}
     
    int_disp_1 = hamiltonian[(1,1)] + hamiltonian[(0,2)]
    int_disp_2 = hamiltonian[(1,1)] + hamiltonian[(2,0)]
    
    linear_term_1 = hamiltonian[(0,1)].copy()
    linear_term_2 = hamiltonian[(1,0)].copy()
     
    n_1 = np.linalg.solve(int_disp_1,-linear_term_1)
    n_2 = np.linalg.solve(int_disp_2,-linear_term_2)
    n_ij = np.outer(n_1,n_1)
    temp_mat = np.einsum('ij->',n_ij*hamiltonian[1,1]) + np.einsum('ij->',n_ij*0.5*hamiltonian[2,0]) + np.einsum('ij->',n_ij*0.5*hamiltonian[0,2])
    temp_mat += np.einsum('i->',n_1*hamiltonian[(1,0)]) + np.einsum('i->',n_1*hamiltonian[(0,1)])
    
    # this stuff is correct using the normal ordered hamiltonian  
    exact_hamiltonian[(1,0)] = hamiltonian[1,0]*0
    exact_hamiltonian[(0,1)] = hamiltonian[1,0]*0
    exact_hamiltonian[(0,0)] = hamiltonian[0,0]+temp_mat.copy()
     
    # debug this 
    # zero_energy = 0.5*np.sum(freqs)
    exact_hamiltonian[(2,0)] = hamiltonian[(2,0)].copy() 
    exact_hamiltonian[(0,2)] = hamiltonian[(0,2)].copy()
    exact_hamiltonian[(1,1)] = hamiltonian[(1,1)].copy()

    if not_DHO:
        # This needs to be fixed such that the vacuum state when theres and extrinsic electric field
        # its included  H[(0,0)] currently H_0 is only the original oscillator contribution from second quantizing 
        # the hamiltonian which is why when you delinearize and then diagonalize the quadratic hamiltonian 
        # the new h_0 is just the contribution of the vaccum from delinearizing and then new freq contribution 
    
        freqs,S = bogoliubov_diagonalize(hamiltonian[(1,1)],hamiltonian[(0,2)])
        exact_hamiltonian[(2,0)] *= 0
        exact_hamiltonian[(0,2)] *= 0
        exact_hamiltonian[(1,1)] = np.diag(freqs)
        exact_hamiltonian[(0,0)] = temp_mat.copy() + 0.5*np.sum(freqs) + hamiltonian[0,0]
    
    exact_hamiltonian[(0,0,0)] = hamiltonian[(0,0)]
    exact_hamiltonian[(1,1,0)] = hamiltonian[(1,0)].copy() 
    exact_hamiltonian[(1,0,1)] = hamiltonian[(0,1)].copy()
     
    exact_hamiltonian[(1,2,0)] = hamiltonian[(2,0)].copy() 
    exact_hamiltonian[(1,0,2)] = hamiltonian[(0,2)].copy()
    exact_hamiltonian[(1,1,1)] = hamiltonian[(1,1)].copy()
    # breakpoint()

    return(exact_hamiltonian)

def initial_tamplitudes_hot(hamiltonian,thermofield,init_temp,temp_var= None):
    
    sinh_i = thermofield[0]
    cosh_i = thermofield[1]
    
    # # high temp limit
    # init_temp = 0.01
    freq = np.diag(hamiltonian[1,1])
    if np.sum(freq.shape) <= 1:
        freq = hamiltonian[1,1]
        
    linear_disp = hamiltonian[1,0]     
    t_0 = np.log(partition_function(hamiltonian,init_temp,thermofield=True))
    
    linear_correction = -(linear_disp/freq)
     
    t_1_a = linear_correction/cosh_i
    t_1_b = linear_correction/sinh_i
    n_i = (np.exp(init_temp*freq)-1)**-1
    
    t_2_ab = np.diag((n_i-sinh_i**2)/(sinh_i*cosh_i)) 
    if np.sum(freq.shape) <= 1:
        t_2_ab = (n_i-cosh_i**2+1)/(sinh_i*cosh_i) 
    
    t_2_ba = t_2_ab.T.copy()
    t_2_aa = -np.outer(t_1_a,t_1_a)*0
    t_2_bb = -np.outer(t_1_b,t_1_b)*0
    
    # sinh_i = thermofield[0]
    # cosh_i = thermofield[1]
    
    # if testing := True:
    #     t_0 = np.log(temp_var[(0,0)])
    #     sinh_i_cosh_j = np.outer(sinh_i,cosh_i)
    #     sinh_i_sinh_j = np.outer(sinh_i,sinh_i)
    #     cosh_i_cosh_j = np.outer(cosh_i,cosh_i)
    #     sinh_i_sinh_i = np.diag(np.diag(sinh_i_sinh_j))
        
    #     t_1_a = temp_var[(0,1)]/cosh_i
    #     t_1_b = temp_var[(1,0)]/sinh_i 
    #     t_1_ba = np.outer(t_1_b,t_1_a)
    #     t_1_aa = np.outer(t_1_a,t_1_a)
    #     t_1_bb = np.outer(t_1_b,t_1_b)
    #     t_2_ba = (temp_var[1,1] 
    #               - t_1_ba*sinh_i_cosh_j 
    #               - sinh_i_sinh_i)/sinh_i_cosh_j 
    #     t_2_ab = t_2_ba.T 
    #     t_2_bb = (temp_var[(2,0)] - sinh_i_sinh_j*t_1_bb)/sinh_i_sinh_j
    #     t_2_aa = (temp_var[(0,2)] - cosh_i_cosh_j*t_1_aa)/cosh_i_cosh_j
    #     # breakpoint()
        
    T_1 = np.block([t_1_a,t_1_b])
    T_2 = np.block([[t_2_aa,t_2_ab],[t_2_ba,t_2_bb]])
    
    init_tamps = np.concatenate((t_0.flatten(),T_1.flatten(),T_2.flatten())) 
    breakpoint()
    
    return(init_tamps)

def initial_tamplitudes(hamiltonian,thermofield,init_temp,temp_var= None):
    
    # # high temp limit
    # sinh_i = thermofield[0]
    # cosh_i = thermofield[1]
    # init_temp = 0.01
    # freq = np.diag(hamiltonian[1,1])
    # if np.sum(freq.shape) <= 1:
    #     freq = hamiltonian[1,1]
        
    # linear_disp = hamiltonian[1,0]     
    # t_0 = np.log(partition_function(hamiltonian,init_temp,thermofield=True))
    
    # linear_correction = -(linear_disp/freq)
     
    # t_1_a = linear_correction/cosh_i
    # t_1_b = linear_correction/sinh_i
    # n_i = (np.exp(init_temp*freq)-1)**-1
    
    # t_2_ab = np.diag((n_i-sinh_i**2)/(sinh_i*cosh_i)) 
    # if np.sum(freq.shape) <= 1:
    #     t_2_ab = (n_i-cosh_i**2+1)/(sinh_i*cosh_i) 
    
    # t_2_ba = t_2_ab.T.copy()
    # t_2_aa = -np.outer(t_1_a,t_1_a)*0
    # t_2_bb = -np.outer(t_1_b,t_1_b)*0
    
    sinh_i = thermofield[0]
    cosh_i = thermofield[1]
    
    if testing := True:
        t_0 = np.log(temp_var[(0,0)])
        sinh_i_cosh_j = np.outer(sinh_i,cosh_i)
        sinh_i_sinh_j = np.outer(sinh_i,sinh_i)
        cosh_i_cosh_j = np.outer(cosh_i,cosh_i)
        sinh_i_sinh_i = np.diag(np.diag(sinh_i_sinh_j))
        
        t_1_a = temp_var[(0,1)]/cosh_i
        t_1_b = temp_var[(1,0)]/sinh_i 
        t_1_ba = np.outer(t_1_b,t_1_a)
        t_1_aa = np.outer(t_1_a,t_1_a)
        t_1_bb = np.outer(t_1_b,t_1_b)
        t_2_ba = (temp_var[1,1] 
                  - t_1_ba*sinh_i_cosh_j 
                  - sinh_i_sinh_i)/sinh_i_cosh_j 
        t_2_ab = t_2_ba.T 
        t_2_bb = (temp_var[(2,0)] - sinh_i_sinh_j*t_1_bb)/sinh_i_sinh_j
        t_2_aa = (temp_var[(0,2)] - cosh_i_cosh_j*t_1_aa)/cosh_i_cosh_j
        # breakpoint()
        
    T_1 = np.block([t_1_a,t_1_b])
    T_2 = np.block([[t_2_aa,t_2_ab],[t_2_ba,t_2_bb]])
    
    init_tamps = np.concatenate((t_0.flatten(),T_1.flatten(),T_2.flatten())) 
    breakpoint()
    
    return(init_tamps)


def bogoliubov_diagonalize(A, B):
    from scipy.linalg import eig
    """
    Diagonalise quadratic bosonic Hamiltonian:
        H = Σ_{pq}[ A_pq a†_p a_q + B_pq a_p a_q + B*_pq a†_p a†_q ].
    Returns ω (frequencies) and S (2M×2M symplectic matrix).
    """
    M = A.shape[0]

    # doubled-space Hamiltonian
    # breakpoint()
    H = np.block([[A, B], [B.conj().T, A.conj().T]])
    # symplectic form
    sigma = np.block([[np.zeros((M, M)),  np.eye(M).T],
                      [-np.eye(M).T,         np.zeros((M, M))]])

    # eigenproblem  σH ψ = iω ψ
    vals, vecs = eig(sigma @ H)
    keep = np.where(np.imag(vals) > 1e-12)[0]      # +iω branch
    # breakpoint()
    omega = np.imag(vals[keep])
    V = vecs[:, keep]

    # symplectic normalisation
    for k in range(V.shape[1]):
        norm = V[:, k].conj().T @ sigma @ V[:, k]
        V[:, k] /= np.sqrt(np.abs(norm))

    S = np.hstack([V, V.conj()])                   # 2M×2M

    return omega, S

def partition_function_numerical(Eigenvalues,Nbasis,beta_temp):
    
    Z_beta =  np.sum(np.exp(-((Eigenvalues)*beta_temp)))
    n_beta = 0
    
    for idx, val in enumerate(Eigenvalues):
        n_beta += (idx+1)*np.exp(-val*beta_temp)
    
    n_beta *= 1/Z_beta
     
    return(Z_beta,n_beta)

def partition_function(Hamiltonian,beta,thermofield=False):
    
    freqs = Hamiltonian[(1,1)]
    # breakpoint()
    if np.sum(freqs.shape) > 1:
          freqs = np.diag(freqs)
          
    vacuum = Hamiltonian[(0,0)]
    
    offset = np.exp(-(vacuum)*beta)

    if thermofield == True:
        linear_correction_vacuum = -(np.sum((Hamiltonian[1,0]**2)/freqs)) + vacuum
        offset = np.exp(-(linear_correction_vacuum)*beta)
    breakpoint()
    # breakpoint()
    harmonic = np.exp(-freqs*beta)
    # breakpoint()
    # breakpoint()
    Z_beta = offset/np.prod(1-harmonic)
    
    return(Z_beta) 

def debug_exact_properties(Hamiltonian,Eigenvalues,temps,extra=None):
    # Get eigenvalues 
    beta_temps = 1/temps 
    partition_funcs_exact = []
    partition_funcs_numer = []
    one_bod_reduced_density_matrix = []
    one_bod_reduced_density_matrix_numer = []
    
    for beta in beta_temps:
        partition_funcs_exact.append(partition_function(Hamiltonian,beta))
        Z_numer,n_i_numer = partition_function_numerical(Eigenvalues,None,beta)
        partition_funcs_numer.append(Z_numer)     
    
    partition_funcs_exact = np.array(partition_funcs_exact)
    partition_funcs_numer = np.array(partition_funcs_numer) 
    
    return(beta_temps,partition_funcs_exact,partition_funcs_numer)


def get_physical_properties(Hamiltonian,temps,extra=None):
    # Get eigenvalues 
    beta_temps = temps #np.linspace(1/temps[-1],1/temps[0],len(temps))
    # breakpoint()
    partition_funcs_exact = []
    partition_funcs_numer = []
    occupation_numbers = []    
    internal_energy = []
    d_ij = []

    for beta in beta_temps:
        partition_funcs_exact.append(partition_function(Hamiltonian,beta))
         
        freqs = np.diag(Hamiltonian[1,1])
        
        if np.sum(Hamiltonian[1,1].shape) <= 1:
            freqs = Hamiltonian[1,1]

        disp_vec = Hamiltonian[1,1,0]/freqs

        density_mat = np.diag((np.exp(beta*freqs)-1)**-1) + np.outer(disp_vec,disp_vec)
        n_i = np.linalg.eigvalsh(density_mat)
        # breakpoint()
        U = np.sum(freqs*((np.exp(beta*freqs)-1)**-1)) + Hamiltonian[0,0]
        internal_energy.append(U)
        occupation_numbers.append(n_i)
        d_ij.append(density_mat)
        
    
    partition_funcs_exact = np.array(partition_funcs_exact)
    
    return(beta_temps,partition_funcs_exact,occupation_numbers,internal_energy,d_ij)