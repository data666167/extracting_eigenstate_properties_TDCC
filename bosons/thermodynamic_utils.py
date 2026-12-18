import numpy as np
from typing import Callable 
import scipy as sci

def dho_solutions(hamiltonian,beta):
    
    freqs = np.diag(hamiltonian[(1,1)])
    vacuum_correction_linear_disp = -(np.sum((hamiltonian[(1,0)]**2)/freqs)) + hamiltonian[(0,0)]
    
    partition_function = []
    internal_energy = []
    di_t = []
    dij_t = []
    d_i_j_t = []
    
    
    for i in beta:
        z =  np.exp(-vacuum_correction_linear_disp*i)/np.prod(1-np.exp(-freqs*i))
        u = np.sum(freqs*((np.exp(i*freqs)-1)**-1)) + vacuum_correction_linear_disp
        
        di =  -hamiltonian[(1,0)]/freqs
        dij = np.outer(di,di) 
        d_i_j = np.diag((np.exp(i*freqs)-1)**-1) + dij
        
        partition_function.append(z)
        internal_energy.append(u)
        di_t.append(di)
        dij_t.append(dij)
        d_i_j_t.append(d_i_j)

                 
    return(beta,np.array(partition_function),np.array(internal_energy),np.array(di_t),np.array(dij_t),np.array(d_i_j_t))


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
    # breakpoint()
    if thermo_factor := False:
        factor = np.max(cosh)
        for key in H_bar_dict.keys():
            H_bar_dict[key] *= 1/factor
    # breakpoint()

    return(H_bar_dict,bogoliubov_coeffs,factor)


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

def tnoe_diffrential_equation(t_amps,hamiltonian,tnoe_values):
    f = tnoe_values['f']
    fbar = tnoe_values['fbar']
    # breakpoint()
    h_0 = hamiltonian[(0,0)]
    h_0_i = hamiltonian[(0,1)]
    h_i_0 = hamiltonian[(1,0)]
    h_i_j = hamiltonian[(1,1)]
    h_ij_0 = hamiltonian[(2,0)]
    h_0_ij = hamiltonian[(0,2)]
    
    t_0 = t_amps[0]
    t_i_0 = t_amps[1] 
    t_0_i = t_amps[2]
    t_i_j = t_amps[3]
    t_ij_0 = t_amps[4]
    t_0_ij = t_amps[5]

    dt_0 = (h_0 + np.einsum('lk,kl->',h_i_j,t_i_j) + np.einsum('lk,k,l->',h_i_j,t_i_0,t_0_i) 
            + np.einsum('k,k->',h_0_i,t_i_0) + np.einsum('k,k->',h_i_0,t_0_i)
            + 0.5*(np.einsum('kl,kl->',h_0_ij,t_ij_0) + np.einsum('kl,k,l->',h_0_ij,t_i_0,t_i_0) 
            + np.einsum('kl,kl->',h_ij_0,t_0_ij) + np.einsum('kl,k,l->',h_ij_0,t_0_i,t_0_i))) 
       
    dt_i_0 = (fbar*h_i_0 + np.einsum('k,ik->i',h_i_0,t_i_j) + fbar*np.einsum('ik,k->i',h_i_j,t_i_0)
              + np.einsum('kl,ik,l->i',h_i_j,t_i_j,t_i_0) + np.einsum('kl,k,li->i',h_i_j,t_0_i,t_ij_0)
              + np.einsum('kl,k,il->i',h_ij_0,t_0_i,t_i_j) + np.einsum('kl,k,li->i',h_0_ij,t_i_0,t_ij_0)
              + np.einsum('k,ki->i',h_0_i,t_ij_0) + fbar*np.einsum('ik,k->i',h_ij_0,t_0_i)) 
    dt_0_i = (f*h_0_i + np.einsum('k,ki->i',h_0_i,t_i_j) + f*np.einsum('ki,k->i',h_i_j,t_0_i)
              + np.einsum('lk,ki,l->i',h_i_j,t_i_j,t_0_i) + np.einsum('lk,k,li->i',h_i_j,t_i_0,t_0_ij)
              + np.einsum('kl,k,li->i',h_ij_0,t_0_i,t_0_ij) + np.einsum('kl,l,ki->i',h_0_ij,t_i_0,t_i_j)
              + np.einsum('k,ki->i',h_i_0,t_0_ij) + f*np.einsum('ki,k->i',h_0_ij,t_i_0))
    
    dt_i_j = (f*fbar*h_i_j + f*np.einsum('kj,ik->ij',h_i_j,t_i_j) + fbar*np.einsum('ik,kj->ij',h_i_j,t_i_j) 
              + np.einsum('kl,ik,lj->ij',h_i_j,t_i_j,t_i_j) + np.einsum('kl,kj,li->ij',h_i_j,t_0_ij,t_ij_0)
              + fbar*np.einsum('ki,kj->ij',h_ij_0,t_0_ij) + np.einsum('kl,lj,ik->ij',h_ij_0,t_0_ij,t_i_j)
              + f*np.einsum('kj,ik->ij',h_0_ij,t_ij_0) + np.einsum('kl,ki,lj->ij',h_0_ij,t_ij_0,t_i_j)) 
    dt_ij_0 = (np.einsum('kl,ik,jl->ij',h_ij_0,t_i_j,t_i_j) + np.einsum('kl,ki,lj->ij',h_0_ij,t_ij_0,t_ij_0)
               + np.einsum('kl,li,jk->ij',h_i_j,t_ij_0,t_i_j) + np.einsum('kl,lj,ik->ij',h_i_j,t_ij_0,t_i_j)
               + fbar*(np.einsum('jk,ki->ij',h_i_j,t_ij_0) + np.einsum('ik,kj->ij',h_i_j,t_ij_0)
                    + np.einsum('kj,ik->ij',h_ij_0,t_i_j) + np.einsum('ki,jk->ij',h_ij_0,t_i_j)
                    + fbar*h_ij_0))
    dt_0_ij = (np.einsum('kl,li,kj->ij',h_i_j,t_i_j,t_0_ij) + np.einsum('kl,lj,ki->ij',h_i_j,t_i_j,t_0_ij)
               + np.einsum('kl,li,kj->ij',h_ij_0,t_0_ij,t_0_ij) + np.einsum('kl,ki,lj->ij',h_0_ij,t_i_j,t_i_j)
               + f*(np.einsum('ki,kj->ij',h_i_j,t_0_ij) + np.einsum('kj,ki->ij',h_i_j,t_0_ij)
                    + np.einsum('ki,kj->ij',h_0_ij,t_i_j) + np.einsum('kj,ki->ij',h_0_ij,t_i_j)
                    + f*h_0_ij))

    dT_dict = {0:dt_0,
               1:dt_i_0, 
               2:dt_0_i,
               3:dt_i_j,
               4:dt_ij_0,
               5:dt_0_ij}
    return(dT_dict)

def tnoe_qauntities(hamiltonian,init_d):
   
    # define tnoe coefficents
    # its arbitrary
    f = 1.2
    fbar = 1 + f 

    #tnoe modification of the hamiltonian
    from copy import deepcopy
    tnoe_hamiltonian = deepcopy(hamiltonian)
    
    tnoe_hamiltonian[(0,0)] = hamiltonian[(0,0)] + f*np.trace(hamiltonian[(1,1)])
    
    # hamiltonian[(0,0)] += f*np.trace(hamiltonian[(1,1)])
    
    # initial t-amps
    d_pq = f*np.eye(init_d[(0,1)].shape[0])
    init_t_amps_dict = {}
    init_t_amps_dict[(0,0)] = np.log(init_d[(0,0)])
    init_t_amps_dict[(0,1)] = init_d[(0,1)]
    init_t_amps_dict[(1,0)] = init_d[(1,0)] 
    init_t_amps_dict[(1,1)] = -1*(-init_d[(1,1)] + np.outer(init_t_amps_dict[(1,0)],init_t_amps_dict[(0,1)]) + d_pq)   
    init_t_amps_dict[(2,0)] = -1*(-init_d[(2,0)] + np.outer(init_t_amps_dict[(1,0)],init_t_amps_dict[(1,0)]))
    init_t_amps_dict[(0,2)] = -1*(-init_d[(0,2)] + np.outer(init_t_amps_dict[(0,1)],init_t_amps_dict[(0,1)]))

    init_t_amps = np.concatenate((init_t_amps_dict[(0,0)].flatten(),
                    init_t_amps_dict[(1,0)].flatten(),
                    init_t_amps_dict[(0,1)].flatten(),
                    init_t_amps_dict[(1,1)].flatten(),
                    init_t_amps_dict[(2,0)].flatten(),
                    init_t_amps_dict[(0,2)].flatten(),))
    # breakpoint()
    tnoe_vals = {'d_pq':d_pq,'f':f,'fbar':fbar}
    
    return(tnoe_hamiltonian,init_t_amps,tnoe_vals)

def tnoe_integrand(t,y,hamiltonian,tnoe_values,d_e):
    idx_0 = 0
    idx_1 = 1+hamiltonian[(1,0)].shape[0]
    idx_2 = idx_1 + hamiltonian[(1,0)].shape[0]
    idx_3 = idx_2 + np.prod(hamiltonian[(2,0)].shape)
    idx_4 = idx_3 + np.prod(hamiltonian[(2,0)].shape)
    idx_5 = idx_4 + np.prod(hamiltonian[(2,0)].shape)
    t_amps = {}
    t_amps[0],t_amps[1],t_amps[2],t_amps[3],t_amps[4],t_amps[5] = (y[0],  
                                                                   y[1:idx_1],
                                                                   y[idx_1:idx_2],
                                                                   y[idx_2:idx_3],
                                                                   y[idx_3:idx_4],
                                                                   y[idx_4:])
    #reshape
    t_amps[1] = t_amps[1].reshape(hamiltonian[(1,0)].shape)
    t_amps[2] = t_amps[2].reshape(hamiltonian[(1,0)].shape)
    t_amps[3] = t_amps[3].reshape(hamiltonian[(1,1)].shape)
    t_amps[4] = t_amps[4].reshape(hamiltonian[(1,1)].shape)
    t_amps[5] = t_amps[5].reshape(hamiltonian[(1,1)].shape)
    
    # call differential eqn
    dT_dict = d_e(t_amps,hamiltonian,tnoe_values)
    
    # return flattened t-amps
    # breakpoint()
    dT_flat = -1*np.concatenate((np.array([dT_dict[0]],dtype=complex),
        dT_dict[1].flatten(),
        dT_dict[2].flatten(),
        dT_dict[3].flatten(),
        dT_dict[4].flatten(),
        dT_dict[5].flatten()),dtype=complex)
    return(dT_flat)

def thermal_solver_TNOE_non_DHO(hamiltonian_dict:dict,time_range=None,ref_temp=None,init_d=None):
    
    init_time = time_range[0]
    final_time = time_range[-1]

    tnoe_hamiltonian,init_t_amps,tnoe_values = tnoe_qauntities(hamiltonian_dict,init_d)
    arguments = (tnoe_hamiltonian,tnoe_values, tnoe_diffrential_equation)
    # breakpoint()
    solv = sci.integrate.solve_ivp(tnoe_integrand,(init_time, final_time), init_t_amps, 
                                    t_eval=time_range, 
                                    args=(arguments),method='DOP853',rtol=1e-12,atol=1e-14)

    idx_0 = 0
    idx_1 = 1+hamiltonian_dict[(1,0)].shape[0]
    idx_2 = idx_1 + hamiltonian_dict[(1,0)].shape[0]
    idx_3 = idx_2 + np.prod(hamiltonian_dict[(2,0)].shape)
    idx_4 = idx_3 + np.prod(hamiltonian_dict[(2,0)].shape)

    t_0 = np.array([(solv.y.T)[i][0] for i in range(len(solv.t))])
    t_i_0 = np.array([solv.y.T[i][1:idx_1].reshape((hamiltonian_dict[(1,0)].shape)) for i in range(len(solv.t))])
    t_0_i = np.array([solv.y.T[i][idx_1:idx_2].reshape((hamiltonian_dict[(1,0)].shape)) for i in range(len(solv.t))])
    t_i_j = np.array([solv.y.T[i][idx_2:idx_3].reshape((hamiltonian_dict[(1,1)].shape)) for i in range(len(solv.t))])
    t_ij_0 = np.array([solv.y.T[i][idx_3:idx_4].reshape((hamiltonian_dict[(2,0)].shape)) for i in range(len(solv.t))])
    t_0_ij = np.array([solv.y.T[i][idx_4:].reshape((hamiltonian_dict[(2,0)].shape)) for i in range(len(solv.t))])
    partition = np.exp(t_0)
    # breakpoint()
    h_0 = tnoe_hamiltonian[(0,0)]
    h_0_i = tnoe_hamiltonian[(0,1)]
    h_i_0 = tnoe_hamiltonian[(1,0)]
    h_i_j = tnoe_hamiltonian[(1,1)]
    h_ij_0 = tnoe_hamiltonian[(2,0)]
    h_0_ij = tnoe_hamiltonian[(0,2)]
        
    internal_energy = []
    tnoe_d_i_0 = []
    tnoe_d_0_i = []
    tnoe_d_i_j = []
    tnoe_d_ij_0 = []
    tnoe_d_0_ij = []
    
    for idx in range(len(solv.t)):
        U = (h_0 + np.einsum('lk,kl->',h_i_j,t_i_j[idx]) + np.einsum('lk,k,l->',h_i_j,t_i_0[idx],t_0_i[idx]) 
        + np.einsum('k,k->',h_0_i,t_i_0[idx]) + np.einsum('k,k->',h_i_0,t_0_i[idx])
        + 0.5*(np.einsum('kl,kl->',h_0_ij,t_ij_0[idx]) + np.einsum('kl,k,l->',h_0_ij,t_i_0[idx],t_i_0[idx]) 
        + np.einsum('kl,kl->',h_ij_0,t_0_ij[idx]) + np.einsum('kl,k,l->',h_ij_0,t_0_i[idx],t_0_i[idx])))
        internal_energy.append(U)

        d_i_0 = t_0_i[idx]  
        d_0_i = t_i_0[idx]
        d_i_j = t_i_j[idx].T + np.outer(t_i_0[idx],t_0_i[idx]).T + tnoe_values['d_pq']
        # d_i_j = t_i_j[idx].T + np.outer(t_i_0[idx],t_i_0[idx]).T + tnoe_values['d_pq']
        d_ij_0 = t_0_ij[idx] + np.outer(t_0_i[idx],t_0_i[idx])
        d_0_ij = t_ij_0[idx] + np.outer(t_i_0[idx],t_i_0[idx])

        tnoe_d_i_0.append(d_i_0)
        tnoe_d_0_i.append(d_0_i)
        tnoe_d_i_j.append(d_i_j)
        tnoe_d_ij_0.append(d_ij_0)
        tnoe_d_0_ij.append(d_0_ij)
    
    diag_di_j = [np.diag(i) for i in tnoe_d_i_j] 
    density_dict = {} 
    density_dict[(0,0)] = partition
    density_dict[(1,0)] = np.array(tnoe_d_i_0)
    density_dict[(0,1)] = np.array(tnoe_d_0_i)
    density_dict[(1,1)] = np.array(tnoe_d_i_j)
    density_dict[(2,0)] = np.array(tnoe_d_ij_0)
    density_dict[(0,2)] = np.array(tnoe_d_0_ij)

    return(solv.t,internal_energy,partition,diag_di_j,density_dict)
    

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


def initial_tamplitudes_dho(hamiltonian,thermofield,init_temp,temp_var= None):
    
    sinh_i = thermofield[0]
    cosh_i = thermofield[1]
    
    # # high temp limit
    # init_temp = 0.01
    freq = np.diag(hamiltonian[1,1])
    if np.sum(freq.shape) <= 1:
        freq = hamiltonian[1,1]
        
    linear_disp = hamiltonian[1,0]  
    
    freqs = np.diag(hamiltonian[(1,1)])
    vacuum_correction_linear_disp = -(np.sum((hamiltonian[(1,0)]**2)/freqs)) + hamiltonian[(0,0)]
    Z = np.exp(-vacuum_correction_linear_disp*init_temp)/np.prod(1-np.exp(-freqs*init_temp))   
    
    t_0 = np.log(Z)
    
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
           
    T_1 = np.block([t_1_a,t_1_b])
    T_2 = np.block([[t_2_aa,t_2_ab],[t_2_ba,t_2_bb]])
    
    init_tamps = np.concatenate((t_0.flatten(),T_1.flatten(),T_2.flatten())) 
    # breakpoint()

    return(init_tamps)





def thermal_solver(hamiltonian_dict:dict,time_range=None,ref_temp=None):
    
    init_time = time_range[0]
    final_time = time_range[-1]
    
    thermofield_hamiltonian_dict,coeffs,factor = thermofield_transform(hamiltonian_dict,ref_temp=ref_temp)
    init_amps = initial_tamplitudes_dho(hamiltonian_dict,coeffs,init_temp=init_time)
    
    arguments = (thermofield_hamiltonian_dict,tdcc_differential_eqn_func) 
    solv = sci.integrate.solve_ivp(thermofield_integrand,(init_time, final_time), init_amps, 
                                t_eval=time_range, 
                                args=(arguments),method='DOP853',rtol=1e-10,atol=1e-12)
    
    t_0_t = np.array([(solv.y.T)[i][0] for i in range(len(solv.t))])
    
    t_i_t = np.array([solv.y.T[i][1:np.prod(thermofield_hamiltonian_dict[(1,0)].shape)+1].reshape((thermofield_hamiltonian_dict[(1,0)].shape)) for i in range(len(solv.t))])
    
    t_ij_t = np.array([solv.y.T[i][1+np.prod(thermofield_hamiltonian_dict[(1,0)].shape):].reshape((thermofield_hamiltonian_dict[(1,1)].shape))
                     for i in range(len(solv.t))])
    
    internal_energy = []
    for i in range(len(solv.t)):
        U = (thermofield_hamiltonian_dict[0,0]
                            + np.einsum('i,i->',thermofield_hamiltonian_dict[0,1],t_i_t[i])
                            + 0.5*np.einsum('ij,i,j->',thermofield_hamiltonian_dict[0,2],t_i_t[i],t_i_t[i])
                            + 0.5*np.einsum('ij,ij->',thermofield_hamiltonian_dict[0,2],t_ij_t[i]))
        internal_energy.append(U)
    
    return(solv.t,internal_energy,t_0_t,t_i_t,t_ij_t,coeffs)
        
        

def thermal_solver_non_DHO(hamiltonian_dict:dict,time_range=None,ref_temp=None,init_d=None):
    
    init_time = time_range[0]
    final_time = time_range[-1]
    
    thermofield_hamiltonian_dict,coeffs,factor = thermofield_transform(hamiltonian_dict,ref_temp=ref_temp)
    init_amps = initial_tamplitudes(hamiltonian_dict,coeffs,init_temp=init_time,temp_var=init_d)
    
    arguments = (thermofield_hamiltonian_dict,tdcc_differential_eqn_func) 
    solv = sci.integrate.solve_ivp(thermofield_integrand,(init_time, final_time), init_amps, 
                                t_eval=time_range, 
                                args=(arguments),method='DOP853',rtol=1e-12,atol=1e-14)
    
    t_0_t = np.array([(solv.y.T)[i][0] for i in range(len(solv.t))])
    
    t_i_t = np.array([solv.y.T[i][1:np.prod(thermofield_hamiltonian_dict[(1,0)].shape)+1].reshape((thermofield_hamiltonian_dict[(1,0)].shape)) for i in range(len(solv.t))])
    
    t_ij_t = np.array([solv.y.T[i][1+np.prod(thermofield_hamiltonian_dict[(1,0)].shape):].reshape((thermofield_hamiltonian_dict[(1,1)].shape))
                     for i in range(len(solv.t))])
    
    internal_energy = []
    for i in range(len(solv.t)):
        U = (thermofield_hamiltonian_dict[0,0]
                            + np.einsum('i,i->',thermofield_hamiltonian_dict[0,1],t_i_t[i])
                            + 0.5*np.einsum('ij,i,j->',thermofield_hamiltonian_dict[0,2],t_i_t[i],t_i_t[i])
                            + 0.5*np.einsum('ij,ij->',thermofield_hamiltonian_dict[0,2],t_ij_t[i]))
        internal_energy.append(U)
    
    return(solv.t,internal_energy,t_0_t,t_i_t,t_ij_t,coeffs)
        
    
def initial_tamplitudes(hamiltonian,thermofield,init_temp,temp_var= None):
    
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
    # breakpoint()
    
    return(init_tamps)

def DHO_density_matrix(hamiltonian,beta):
    freqs = np.diag(hamiltonian[(1,1)])
    linear_displacements = -(hamiltonian[(1,0)]/freqs)
    E_vac = hamiltonian[(0,0)] + np.sum(freqs*(linear_displacements**2)) + 2*np.sum(hamiltonian[(0,1)]*linear_displacements)
    n_i = (np.exp(freqs*beta)-1)**-1
    
    density_matrix = {}
    density_matrix[(0,0)] = np.exp(-E_vac*beta)/np.prod(1-np.exp(-freqs*beta))
    density_matrix[(1,0)] = linear_displacements
    density_matrix[(0,1)] = linear_displacements
    density_matrix[(1,1)] = np.diag(n_i) + np.outer(linear_displacements,linear_displacements)
    density_matrix[(2,0)] = np.outer(linear_displacements,linear_displacements) 
    density_matrix[(0,2)] = np.outer(linear_displacements,linear_displacements)    
 
    return(density_matrix)

def general_solution(hamiltonian,beta):
    # The hamiltonian used here needs to be the hamiltonian used for ED so the H(0,2) components need to be halved 

    # linear disp 
    M = hamiltonian[(1,1)] + hamiltonian[(2,0)]+ hamiltonian[(2,0)] 
    alpha = -np.linalg.solve(M, hamiltonian[(1,0)])  
    cprime = alpha@hamiltonian[(1,0)] + alpha@hamiltonian[(1,0)] + alpha@hamiltonian[(1,1)]@alpha + (alpha@hamiltonian[(0,2)]@alpha) + (alpha@hamiltonian[(2,0)]@alpha)

    # bg part
    H_BG = np.block([[hamiltonian[(1,1)],2*hamiltonian[(0,2)]],[2*hamiltonian[(0,2)],hamiltonian[(1,1)]]])

    sigma_vector = np.ones(2*hamiltonian[(1,0)].shape[0])
    sigma_vector[hamiltonian[(1,0)].shape[0]:] *= -1
    sigma= np.diag(sigma_vector)

    bg_mat = sigma@H_BG
    vals,vecs= np.linalg.eig(bg_mat)

    N = hamiltonian[(1,0)].shape[0]
    sigma = np.diag(np.r_[np.ones(N), -np.ones(N)])

    eps = vals.real
    pos = eps > 0
    eps_pos = eps[pos]
    vecs_pos = vecs[:, pos].copy()   # shape (2N, N)

    # σ-normalize each eigenvector
    for k in range(vecs_pos.shape[1]):
        phi = vecs_pos[:, k]
        norm = phi.conj().T @ (sigma @ phi)
        vecs_pos[:, k] /= np.sqrt(norm)

    U = vecs_pos[:N, :]      # (N, N)
    V = vecs_pos[N:, :]      # (N, N)

    E0 = cprime + hamiltonian[(0,0)] -0.5*(np.trace(hamiltonian[(1,1)]).real - np.sum(eps_pos))

    Z = []
    dmat = []
    d2mat = []
    U_alt = []
    aa = np.outer(alpha,alpha)
    for i in beta:
        Z.append(np.exp(-E0*i)/np.prod(1-np.exp(-eps_pos*i)))     
        n_i = np.diag((np.exp(eps_pos*i)-1)**-1)
        U_alt.append(np.sum(eps_pos*((np.exp(i*eps_pos)-1)**-1)) + E0)
        dmat.append(U@n_i@U.T + V@(np.eye(N)+n_i)@V.T + aa)
        d2mat.append(U@(np.eye(N)+n_i)@V.T + V@n_i@U.T + aa)

    Z = np.array(Z)
    dmat = np.array(dmat)
    d2mat = np.array(d2mat)
    return(Z,U_alt,alpha,dmat,d2mat)

def density_mat_comp(t0,t1,t2,thermofield_coeff):
    # converts thermofield shit back into shit

    sinh = thermofield_coeff[0]
    cosh = thermofield_coeff[1]
    N = len(sinh)

    coshcosh = np.outer(cosh,cosh)
    sinhsinh = np.outer(sinh,sinh)
    sinhcosh = np.outer(sinh,cosh)
    sinhsinh_dij =  np.diag(np.diag(sinhsinh))

    tf_z = np.exp(t0)
    tf_d1 = []
    tf_d_1 = []
    tf_d1_1 = []
    tf_d2 = []
    tf_d_2 = []

    for idx,t_t in enumerate(t0):
        t_i_a = t1[idx][:N]
        t_i_b = t1[idx][N:]
    
        t_i_ba = np.outer(t_i_b,t_i_a)
        t_i_aa = np.outer(t_i_a,t_i_a)
        t_i_bb = np.outer(t_i_b,t_i_b)
        
        t_ij_aa = t2[idx][:N,:N]
        t_ij_bb = t2[idx][N:,N:]
        t_ij_ab = t2[idx][:N,N:]
        t_ij_ba = t2[idx][N:,:N]
        
        tf_d1.append(t_i_b*sinh)
        tf_d_1.append(t_i_a*cosh)
        tf_d1_1.append(sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij)
        tf_d2.append(sinhsinh*(t_ij_bb+t_i_bb))
        tf_d_2.append(coshcosh*(t_ij_aa+t_i_aa))
        
    tf_d1 = np.array(tf_d1)
    tf_d_1 = np.array(tf_d_1)
    tf_d1_1 = np.array(tf_d1_1)
    tf_d2 = np.array(tf_d2)
    tf_d_2 = np.array(tf_d_2)
    
    density_dict = {}
    density_dict[(0,0)] = tf_z
    density_dict[(1,0)] = tf_d1
    density_dict[(0,1)] = tf_d_1
    density_dict[(1,1)] = tf_d1_1
    density_dict[(2,0)] = tf_d2
    density_dict[(0,2)] = tf_d_2
    return(density_dict)