from typing import Tuple, List, Dict, Union, Callable 
import numpy as np 
from scipy.sparse.linalg import LinearOperator, gmres
import scipy as scp
import itertools as itool 
import matplotlib.pyplot as plt


def fermi_dirac_stats(hamiltonian:np.array, reference_temp:float, number_electrons:int) -> tuple[float,np.array] :
    """For use to define thermofield hamiltonian, uses newtons method to find the chemical potential and partial occupation using the 
    fermi dirac equation for a given reference temperature 

    Parameters
    ----------
    hamiltonian : np.array
        1 electron hamiltonian 
    reference_temp : float
        temperature for the reference state  
    number_electrons : int
        number of electrons

    Returns
    -------
    mu, partial_occupation : tuple[float,np.array]
        mu is the chemical potential that is calculated from the fermi dirac equation 
        partial occupation is the partial occupation of the orbitals          
    """
    orbital_eigen_energies = np.sort(np.diag(hamiltonian))
    chem_pot = reference_temp*(orbital_eigen_energies[number_electrons]+orbital_eigen_energies[number_electrons-1])/2
      
    kb = 1                                                                    
    partial_occupation = 1/(1+np.exp(reference_temp*orbital_eigen_energies-chem_pot)) # partial orbital occupation
    
    convergence = 1E-14 
    while np.abs(np.sum(partial_occupation)-number_electrons)> convergence: 
        # newtons method
        partial_occupation = 1. / (1. + np.exp(reference_temp*orbital_eigen_energies - chem_pot))
        n = np.sum(partial_occupation) - number_electrons
        dn = np.sum((partial_occupation**2)*(np.exp(reference_temp*orbital_eigen_energies-chem_pot))) # the bracket might be in the way for reference temp*orbital  n_p = 1. / (1. + np.exp(beta * E - chem_pot))
        chem_pot -= n/dn 
    
    return(chem_pot,partial_occupation)

def tnoe_refernce_fermi_dirac_stats(hamiltonian:np.array, reference_temp:float, number_electrons:int) -> tuple[float,np.array] :
    """For use to define thermofield hamiltonian, uses newtons method to find the chemical potential and partial occupation using the 
    fermi dirac equation for a given reference temperature 

    Parameters
    ----------
    hamiltonian : np.array
        1 electron hamiltonian 
    reference_temp : float
        temperature for the reference state  
    number_electrons : int
        number of electrons

    Returns
    -------
    mu, partial_occupation : tuple[float,np.array]
        mu is the chemical potential that is calculated from the fermi dirac equation 
        partial occupation is the partial occupation of the orbitals          
    """
    chem_pot = 0
    # orbital_eigen_energies, _ =  np.linalg.eigh(hamiltonian) # choice or orbital energies arbitrary and only affect the amplitude  
    orbital_eigen_energies = np.diag(hamiltonian)
    kb = 1                                                                    
    # reference_temp = 1/(kb*reference_temp)
    
    partial_occupation = 1/(1+np.exp(reference_temp*orbital_eigen_energies-chem_pot)) # partial orbital occupation
    
    convergence = 1E-14 
    while np.abs(np.sum(partial_occupation)-number_electrons)> convergence: 
        # newtons method
        partial_occupation = 1. / (1. + np.exp(reference_temp*orbital_eigen_energies - chem_pot))
        n = np.sum(partial_occupation) - number_electrons
        dn = np.sum((partial_occupation**2)*(np.exp(reference_temp*orbital_eigen_energies-chem_pot))) # the bracket might be in the way for reference temp*orbital  n_p = 1. / (1. + np.exp(beta * E - chem_pot))
        chem_pot -= n/dn 

    return(chem_pot,partial_occupation)

def thermo_hamiltonian_dict(hamiltonian:np.array,partial_occupation:np.array) -> np.array:
    """For use to define thermofield hamiltonian, creates bogoliubov transformed hamiltonian using the partial occupation of orbitals calculated from fermi dirac 

    Parameters
    ----------
    hamiltonian : np.array
        1 electron hamiltonian
    partial_occupation : np.array
        1d array of the partial occupation of all orbitals given the 1d hamiltonian and given fermi dirac distribution  

    Returns
    -------
    np.array
        the thermofield transformed 1 electron hamiltonian 
    """
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)
    
    h_tilde_dict = {'h_vrt_occ' : np.einsum('i,j ->ij',cos,sin)*hamiltonian, #h_vrt_occ
    'h_occ_vrt' : np.einsum('i,j ->ij',sin,cos)*hamiltonian, #h_occ_vrt
    'h_vrt_vrt' :  np.einsum('i,j ->ij',cos,cos)*hamiltonian, #h_occ_occ
    'h_occ_occ' :  np.einsum('i,j ->ij',sin,sin)*hamiltonian} #h_vrt_vrt}

    
    hamiltonian_dim = hamiltonian.shape[0]
    h_tilde_mat = np.zeros((2*hamiltonian_dim,2*hamiltonian_dim))
    # h_tilde_dict
    h_tilde_mat[:hamiltonian_dim,:hamiltonian_dim]  = h_tilde_dict['h_occ_occ'] 
    h_tilde_mat[hamiltonian_dim:, hamiltonian_dim:] = h_tilde_dict['h_vrt_vrt']
    h_tilde_mat[hamiltonian_dim:, :hamiltonian_dim] = h_tilde_dict['h_vrt_occ']
    h_tilde_mat[:hamiltonian_dim, hamiltonian_dim:] = h_tilde_dict['h_occ_vrt']
    # breakpoint()

    return(h_tilde_dict,h_tilde_mat)


def thermofield_opt(H,init_tamp,partial_occupation,damping_coeff=1):
    """ The derivative of the T_1 amplitudes  

    Parameters
    ----------
    dT_ai : np.array
        Some value of time   
    H : np.array
        1 electron hamiltonian 
    reference_state : int
        Number of electron to create the reference configuration used to the initial value problem of the coupled TDCC odes
        ex. reference_state = 2, has corresponding occupation number vector (1,1,0,0)
    thermofield : bool, optional
        Parameter for whether the hamiltonian used is the thermofield hamiltonian such that the correct partition of the hamiltonian 
        is used, by default False

    Returns
    -------
    np.array
        the flattened array containing the derivative of the T_ai and T_0 for a given time step, the 2 derivatives are concatenated 
        to make a 1d array  
    """  
    
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)
    
    N = {'n_ai' : np.einsum('i,j ->ij',cos,sin)*np.eye(len(partial_occupation)), #n_vrt_occ
    'n_ia' : np.einsum('i,j ->ij',sin,cos)*np.eye(len(partial_occupation)), #n_occ_vrt
    'n_ab' :  np.einsum('i,j ->ij',cos,cos)*np.eye(len(partial_occupation)), #n_occ_occ
    'n_ij' :  np.einsum('i,j ->ij',sin,sin)*np.eye(len(partial_occupation))}
    
    T_ai = init_tamp.T.real.copy()
    # breakpoint()
    dT_N = np.zeros(np.shape(T_ai))    
    dT_N += N['n_ai']
    dT_N += np.einsum('ac,ci->ai', N['n_ab'], T_ai)
    dT_N -= np.einsum('ki,ak->ai', N['n_ij'], T_ai)
    dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], T_ai, T_ai)            
    
    dT_H = np.zeros(np.shape(T_ai))
    dT_H += H['h_vrt_occ']
    dT_H += np.einsum('ac,ci->ai', H['h_vrt_vrt'], T_ai)
    dT_H -= np.einsum('ki,ak->ai', H['h_occ_occ'], T_ai)
    dT_H -= np.einsum('kc,ak,ci->ai', H['h_occ_vrt'], T_ai,T_ai)

    mu =  np.einsum('p,p,pp->', cos, sin, dT_H)
    mu /= np.einsum('p,p,pp->', cos, sin, dT_N)
    
    R_ai = (dT_H - mu*dT_N) 
    # Energy correction 
    D_ai =   -np.diag(H['h_occ_occ'])[None, :] + np.diag(H['h_vrt_vrt'])[:, None]
    
    # breakpoint()
    
    counter = 0 
    while (np.abs(R_ai) >= 1E-10).any():
        
        delta_T_ai = damping_coeff*R_ai/D_ai  
        T_ai = T_ai-delta_T_ai 
 
        dT_N = np.zeros(np.shape(T_ai))    
        dT_N += N['n_ai']
        dT_N += np.einsum('ac,ci->ai', N['n_ab'], T_ai)
        dT_N -= np.einsum('ki,ak->ai', N['n_ij'], T_ai)
        dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], T_ai, T_ai)            

        dT_H = np.zeros(np.shape(T_ai))
        dT_H += H['h_vrt_occ']
        dT_H += np.einsum('ac,ci->ai', H['h_vrt_vrt'], T_ai)
        dT_H -= np.einsum('ki,ak->ai', H['h_occ_occ'], T_ai)
        dT_H -= np.einsum('kc,ak,ci->ai', H['h_occ_vrt'], T_ai,T_ai)

        mu = np.einsum('p,p,pp->', cos, sin, dT_H)
        mu /=np.einsum('p,p,pp->', cos, sin, dT_N)        
        
        R_ai = (dT_H - mu*dT_N) 
        # breakpoint()
        counter += 1
        if counter >= 1000:
            print('Iterative procedure for T_amplitudes exceeded 1000 iterations')
            print('initial T_amp',init_tamp)
            print('Final T_amp',T_ai)
            print('Residual at failure:',R_ai)
            print('Returning T_amp')
            return(T_ai)

    print(f'completed iterative procedure after {counter} steps')
    print('init_tamp',init_tamp)
    
    dT_N = np.zeros(np.shape(init_tamp.real))    
    dT_N += N['n_ai']
    dT_N += np.einsum('ac,ci->ai', N['n_ab'], init_tamp.real)
    dT_N -= np.einsum('ki,ak->ai', N['n_ij'], init_tamp.real)
    dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], init_tamp.real, init_tamp.real)            

    dT_H = np.zeros(np.shape(init_tamp.real))
    dT_H += H['h_vrt_occ']
    dT_H += np.einsum('ac,ci->ai', H['h_vrt_vrt'], init_tamp.real)
    dT_H -= np.einsum('ki,ak->ai', H['h_occ_occ'], init_tamp.real)
    dT_H -= np.einsum('kc,ak,ci->ai', H['h_occ_vrt'], init_tamp.real,init_tamp.real)

    mu = np.einsum('p,p,pp->', cos, sin, dT_H)
    mu /=np.einsum('p,p,pp->', cos, sin, dT_N)
    
    residual_init = (dT_H - mu*dT_N)
    
    print('residual for init',residual_init)
    print('opt t-amp', T_ai)
    
    dT_N = np.zeros(np.shape(T_ai))    
    dT_N += N['n_ai']
    dT_N += np.einsum('ac,ci->ai', N['n_ab'], T_ai)
    dT_N -= np.einsum('ki,ak->ai', N['n_ij'], T_ai)
    dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], T_ai, T_ai)            

    dT_H = np.zeros(np.shape(T_ai))
    dT_H += H['h_vrt_occ']
    dT_H += np.einsum('ac,ci->ai', H['h_vrt_vrt'], T_ai)
    dT_H -= np.einsum('ki,ak->ai', H['h_occ_occ'], T_ai)
    dT_H -= np.einsum('kc,ak,ci->ai', H['h_occ_vrt'], T_ai,T_ai)

    mu = np.einsum('p,p,pp->', cos, sin, dT_H)
    mu /=np.einsum('p,p,pp->', cos, sin, dT_N)
    
    residual_opt_T_ai = (dT_H - mu*dT_N)
    print('residual for opt',residual_opt_T_ai)

    if np.any((np.abs(T_ai.real) >= 1e2) | np.isnan(T_ai) | np.isinf(T_ai)):
        print('Unstable optimization returning init t-amps')
        return(init_tamp)
    
    return (T_ai)

# Defining hamiltonian dictionary  utils 
def get_hamiltonian_dict(hamiltonian:np.array, n_occ:int) -> dict:
    """Partitions the 1 electron hamiltonian into virtual, occupied, and mixed blocks, can also use thermofield transformed hamiltonian  

    Parameters
    ----------
    H : np.array
        1 electron hamiltonian 
    n_occ : int
        number of occupied electrons

    Returns
    -------
    H_dict: dict
        Dictionary of the truncated hamiltonian 
    """   

    h_occ_occ = hamiltonian[:n_occ,:n_occ]  
    h_vrt_vrt = hamiltonian[n_occ:, n_occ:]
    h_vrt_occ = hamiltonian[n_occ:, :n_occ]
    h_occ_vrt = hamiltonian[:n_occ, n_occ:]

    h_dict ={'h_occ_occ':h_occ_occ, 'h_vrt_vrt':h_vrt_vrt, 'h_vrt_occ':h_vrt_occ, 'h_occ_vrt':h_occ_vrt}

    return(h_dict)

def get_thermo_hamiltonian_dict(hamiltonian, reference_temp, number_electrons,init_density=None,high_temp_limit=False):
    
    chem_pot, partial_occupation = fermi_dirac_stats(hamiltonian,reference_temp,number_electrons)
    
    if high_temp_limit == True:
        partial_occupation *= 0
        partial_occupation += 1 
        partial_occupation *= number_electrons/len(partial_occupation)
    
    h_dict, h_tilde_mat = thermo_hamiltonian_dict(hamiltonian,partial_occupation)
    
    # high temperature density matrix
    num_orbs = len(partial_occupation) 
    initial_density_matrix = (number_electrons/num_orbs)*np.eye(num_orbs)
    
    if init_density is not None:
        initial_density_matrix = init_density
    
    t_ai = initialize_tamplitude(initial_density_matrix,partial_occupation)
    h_dict['t_init'] = t_ai    
    # breakpoint()
    return(h_dict,partial_occupation,h_tilde_mat)

def initialize_tamplitude(init_den,partial_occupation):
    
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)
    
    # comes from density matrix equation
    T_matrix_initial = init_den.copy()
    T_matrix_initial -= np.einsum('p,q,pq->pq', sin, sin, np.eye(len(partial_occupation))) # The np.eye allows for the dirac delta condition to be enforced from eqaution 106
    T_matrix_initial /= np.einsum('p,q->pq', cos, sin)
    # breakpoint()
    return(T_matrix_initial)

# Differential equations

def tdcc_differential_equation(t:float,T_ai_T_0_flat:np.array,hamiltonian_dict:np.array) -> np.array:
    """Set of coupled odes for a given time step numerically for the 1 electron hamiltonian_dict for the T_ai and T_0 equation for use
    in the scipy ode solver  

    Parameters
    ----------
    t : float
        Some value of time 
    T_ai_T_0_flat : np.array
        Flattened T_ai matrix concatenated with the T_0 value to be used in their respective ODE  
    H : np.array
        1 electron hamiltonian_dict 
    reference_state : int
        Number of electron to create the reference configuration used to the initial value problem of the coupled TDCC odes
        ex. reference_state = 2, has corresponding occupation number vector (1,1,0,0)
    thermofield : bool, optional
        Parameter for whether the hamiltonian_dict used is the thermofield hamiltonian_dict such that the correct partition of the hamiltonian_dict 
        is used, by default False

    Returns
    -------
    np.array
        the flattened array containing the derivative of the T_ai and T_0 for a given time step, the 2 derivatives are concatenated 
        to make a 1d array  
    """  
    # H = partition_Hamiltonian_dict_mod(H,reference_state)

    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']

    n, m = np.shape(h_v_o)
    T_ai_flat, T_0 = T_ai_T_0_flat[:n*m],T_ai_T_0_flat[n*m] 
    T_ai = (T_ai_flat.reshape(np.shape(h_v_o)))

    dTaidt = (-1j*(h_v_o 
                    -np.einsum('ji,aj->ai',h_o_o,T_ai) 
                    +np.einsum('ab,bi->ai',h_v_v,T_ai)
                    -np.einsum('kb,bi,ak-> ai',h_o_v,T_ai,T_ai)))
    
    dT_0dt = [-1j*(np.trace(h_o_o)+  np.einsum('ia,ai->',h_o_v,T_ai))]
    
    
    dTaidt = dTaidt.flatten()
    dT_aiT_0_flat = np.concatenate([dTaidt,dT_0dt])
    

    return (dT_aiT_0_flat)

def tnoe_qauntities(Hamiltonian,n_el):
    num_orbs = np.shape(Hamiltonian)[0]
    d1 = np.eye(num_orbs)
    f = n_el/num_orbs
    fbar = 1-f 

    # zeroth order qauntities 
    h0 = f*np.trace(Hamiltonian)
    d0 = f*np.trace(d1)
    
    tnoe_dict = {'h0':h0,'h1':Hamiltonian,'h_vrt_occ':Hamiltonian,'h_occ_vrt':Hamiltonian,'d0':d0,'d1':d1,'f':f,'fbar':fbar}
    return (tnoe_dict)


def tnoe_reference_qauntities(Hamiltonian,n_el,beta,init_density=None):
    _, n_p = fermi_dirac_stats(Hamiltonian,beta,n_el)
    num_orbs = len(n_p)
    f = n_p
    fbar = 1 - n_p
    d1 = np.eye(num_orbs) 

    # zeroth order qauntities 
    h0 = np.trace(np.diag(f)@Hamiltonian)
    d0 = np.trace(np.diag(f)@d1)
    
    # high temperature density matrix
    high_tempreture_density = (n_el/num_orbs)*np.eye(num_orbs)
    initial_density_matrix = high_tempreture_density.copy()
    if init_density is not None:
        initial_density_matrix = init_density.copy()
    
    t_ai = initial_density_matrix - np.diag(f)
        
    tnoe_dict = {'h0':h0,'h1':Hamiltonian,'h_vrt_occ':Hamiltonian,'h_occ_vrt':Hamiltonian,'d0':d0,'d1':d1,'f':f,'fbar':fbar,'t_init':t_ai}
    
    return (tnoe_dict)

def tnoe_reference_prop(t,y,static_qauntities):

    f = static_qauntities['f']
    fbar = static_qauntities['fbar'] 
    n_el = static_qauntities['d0']
    n_orbs = static_qauntities['h1'].shape[0]
    # breakpoint()
    t_0 = y[n_orbs**2] 
    T_ai = y[:n_orbs**2].reshape((static_qauntities['h1'].shape))
    
    dT_H = np.zeros_like(T_ai,dtype=complex)  
    # dT_H += fbar*f*static_qauntities['h1']
    dT_H += np.einsum('i,a,ai->ai',f,fbar,static_qauntities['h1'])
    # dT_H += fbar*np.einsum('ac,ci->ai', static_qauntities['h1'], T_ai)
    dT_H += np.einsum('a,ac,ci->ai', fbar,static_qauntities['h1'], T_ai)
    # dT_H -= f*np.einsum('ak,ki->ai', T_ai, static_qauntities['h1'])
    dT_H -= np.einsum('i,ak,ki->ai', f,T_ai, static_qauntities['h1'])
    dT_H -= np.einsum('ak,kc,ci->ai',  T_ai,static_qauntities['h1'],T_ai)

    dT_D1 = np.zeros_like(T_ai,dtype=complex)
    dT_D1 += fbar*f*static_qauntities['d1']
    dT_D1 += fbar*T_ai
    dT_D1 -= f*T_ai
    dT_D1 -= np.einsum('ak,kc,ci->ai',  T_ai,static_qauntities['d1'],T_ai)

    alpha = (np.trace(dT_H)/np.trace(dT_D1))

    dt_0 = -1j*(static_qauntities['h0'] +  np.einsum('ia,ai->',static_qauntities['h1'],T_ai))
    dT_ai = -1j*(dT_H)

    if chemical_pot := False:
        dt_0 = -1j*(static_qauntities['h0'] +  np.einsum('ia,ai->',static_qauntities['h1'],T_ai)-(alpha * n_el))
        dT_ai = -1j*(dT_H - alpha*dT_D1)
    
    y_dt = np.concatenate((dT_ai.flatten(),np.array([dt_0])))

    if logs := False:
        # breakpoint()
        if np.any(np.abs(T_ai.real - T_ai.T.real) > 1e-6):
            breakpoint()
        # print('time:',t,'alpha:',alpha,'matrix diff',np.abs(dT_H - alpha*dT_D1))
        # breakpoint()
        n_current = n_el + np.trace(T_ai)
        n_error = n_current - n_el
        with np.printoptions(
            threshold=np.iinfo(np.int64).max,
            linewidth=100_000,
            formatter={
                "complex_kind": lambda z: f"{z.real: .8e}{z.imag:+.8e}j",
                "float_kind": lambda x: f"{x: .8e}",
            },
        ):
            print("\n" + "=" * 80)
            print(f"time  = {t:.12e}")
            print(f'n_el_curr = {n_current.real:.12e}{n_current.imag:.12e}')
            print(f"alpha = {alpha.real:.12e}{alpha.imag:+.12e}j")
            print("-" * 80)

            print("T_ai:")
            print(T_ai)

            print("\ndT_ai:")
            print(dT_ai)

            print("\ndT_H:")
            print(dT_H)

            print("\ndT_D1:")
            print(dT_D1)

            print("=" * 80)

    return (y_dt)

def tnoe_prop(t,y,static_qauntities):

    f = static_qauntities['f']
    fbar = static_qauntities['fbar'] 
    n_el = static_qauntities['d0']
    n_orbs = static_qauntities['h1'].shape[0]
    # breakpoint()
    t_0 = y[n_orbs**2] 
    T_ai = y[:n_orbs**2].reshape((static_qauntities['h1'].shape))
    
    dT_H = np.zeros_like(T_ai,dtype=complex)  
    dT_H += fbar*f*static_qauntities['h1']
    dT_H += fbar*np.einsum('ac,ci->ai', static_qauntities['h1'], T_ai)
    dT_H -= f*np.einsum('ak,ki->ai', T_ai, static_qauntities['h1'])
    dT_H -= np.einsum('ak,kc,ci->ai',  T_ai,static_qauntities['h1'],T_ai)

    dT_D1 = np.zeros_like(T_ai,dtype=complex)
    dT_D1 += fbar*f*static_qauntities['d1']
    dT_D1 += fbar*T_ai
    dT_D1 -= f*T_ai
    dT_D1 -= np.einsum('ak,kc,ci->ai',  T_ai,static_qauntities['d1'],T_ai)

    alpha = (np.trace(dT_H)/np.trace(dT_D1))

    dt_0 = -1j*(static_qauntities['h0'] +  np.einsum('ia,ai->',static_qauntities['h1'],T_ai))
    dT_ai = -1j*(dT_H)

    if chemical_pot := False:
        dt_0 = -1j*(static_qauntities['h0'] +  np.einsum('ia,ai->',static_qauntities['h1'],T_ai)-(alpha * n_el))
        dT_ai = -1j*(dT_H - alpha*dT_D1)
    
    y_dt = np.concatenate((dT_ai.flatten(),np.array([dt_0])))

    if logs := False:
        # breakpoint()
        if np.any(np.abs(T_ai.real - T_ai.T.real) > 1e-6):
            breakpoint()
        # print('time:',t,'alpha:',alpha,'matrix diff',np.abs(dT_H - alpha*dT_D1))
        # breakpoint()
        n_current = n_el + np.trace(T_ai)
        n_error = n_current - n_el
        with np.printoptions(
            threshold=np.iinfo(np.int64).max,
            linewidth=100_000,
            formatter={
                "complex_kind": lambda z: f"{z.real: .8e}{z.imag:+.8e}j",
                "float_kind": lambda x: f"{x: .8e}",
            },
        ):
            print("\n" + "=" * 80)
            print(f"time  = {t:.12e}")
            print(f'n_el_curr = {n_current.real:.12e}{n_current.imag:.12e}')
            print(f"alpha = {alpha.real:.12e}{alpha.imag:+.12e}j")
            print("-" * 80)

            print("T_ai:")
            print(T_ai)

            print("\ndT_ai:")
            print(dT_ai)

            print("\ndT_H:")
            print(dT_H)

            print("\ndT_D1:")
            print(dT_D1)

            print("=" * 80)

    return (y_dt)

def tnoe_density_matrix(eigenvalue:float,
                            time: np.array,
                            T_0_amplitudes:np.array,
                            T_ai_amplitudes:np.array,
                            tnoe_dict):
    
    window = np.hanning(2*len(time)-1)[len(time)-1:]
    integrand_T_0 = np.exp(1j*eigenvalue*time) * np.exp(T_0_amplitudes)*window
    
    integrand_T_ai = (integrand_T_0[:,np.newaxis,np.newaxis]*(T_ai_amplitudes + tnoe_dict['d1']*tnoe_dict['f']))
    density_mat = np.trapezoid(integrand_T_ai,time,axis=0) + np.trapezoid(integrand_T_ai.conj(),time,axis=0)
    norm_coeff = np.trapezoid(integrand_T_0,time) + np.trapezoid(integrand_T_0.conj(),time)
    density_mat /= norm_coeff
    
    return(density_mat)

def tnoe_reference_density_matrix(eigenvalue:float,
                            time: np.array,
                            T_0_amplitudes:np.array,
                            T_ai_amplitudes:np.array,
                            tnoe_dict):
    
    window = np.hanning(2*len(time)-1)[len(time)-1:]
    integrand_T_0 = np.exp(1j*eigenvalue*time) * np.exp(T_0_amplitudes)*window
    
    integrand_T_ai = (integrand_T_0[:,np.newaxis,np.newaxis]*(T_ai_amplitudes + np.einsum('p,pq->pq',tnoe_dict['f'],tnoe_dict['d1'])))
    density_mat = np.trapezoid(integrand_T_ai,time,axis=0) + np.trapezoid(integrand_T_ai.conj(),time,axis=0)
    norm_coeff = np.trapezoid(integrand_T_0,time) + np.trapezoid(integrand_T_0.conj(),time)
    density_mat /= norm_coeff
    
    return(density_mat)

def energy_eqaution(T_ai,hamiltonian_dict):
    energy = np.trace(hamiltonian_dict['h_occ_occ'])+  np.einsum('ia,ai->',hamiltonian_dict['h_occ_vrt'],T_ai)
    return(energy)

def response_differential_equation(t:float,T_ai_T_0_L_ia_flat:np.array,hamiltonian_dict:np.array) -> np.array:
    """Set of coupled odes for a given time step numerically for the 1 electron hamiltonian_dict for the T_ai and T_0 equation for use
    in the scipy ode solver  

    Parameters
    ----------
    t : float
        Some value of time 
    T_ai_T_0_L_ia_flat : np.array
        Flattened T_ai matrix concatenated with the T_0 value to be used in their respective ODE  
    H : np.array
        1 electron hamiltonian 
    reference_state : int
        Number of electron to create the reference configuration used to the initial value problem of the coupled TDCC odes
        ex. reference_state = 2, has corresponding occupation number vector (1,1,0,0)
    thermofield : bool, optional
        Parameter for whether the hamiltonian used is the thermofield hamiltonian such that the correct partition of the hamiltonian 
        is used, by default False

    Returns
    -------
    np.array
        the flattened array containing the derivative of the T_ai and T_0 for a given time step, the 2 derivatives are concatenated 
        to make a 1d array  
    """  
    # H = partition_Hamiltonian_mod(H,reference_state)

    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']

    n, m = np.shape(h_v_o)

    T_ai_flat, T_0, L_ia_flat = T_ai_T_0_L_ia_flat[:n*m],T_ai_T_0_L_ia_flat[n*m],T_ai_T_0_L_ia_flat[(n*m)+1:] 
    T_ai = (T_ai_flat.reshape(np.shape(h_v_o)))
    L_ia = (L_ia_flat.reshape(np.shape(h_o_v)))

    dTaidt = (-1j*(h_v_o 
                    -np.einsum('ji,aj->ai',h_o_o,T_ai) # this index was incorrect
                    +np.einsum('ab,bi->ai',h_v_v,T_ai)
                    -np.einsum('kb,bi,ak-> ai',h_o_v,T_ai,T_ai)))
    
    dT_0dt = [-1j*(np.trace(h_o_o)+  np.einsum('ia,ai->',h_o_v,T_ai))]
    
    dLiadt = (1j*(h_o_v 
                   - np.einsum('id,li->ld',L_ia,h_o_o)
                   + np.einsum('la,ad->ld',L_ia,h_v_v)
                   - np.einsum('la,kd,ak->ld',L_ia,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',L_ia,h_o_v,T_ai)))
    
    dTaidt = dTaidt.flatten()
    dLiadt = dLiadt.flatten()
    
    dT_ai_T_0_L_ia_flat = np.concatenate([dTaidt,dT_0dt,dLiadt])
    
    return(dT_ai_T_0_L_ia_flat)



def l_residual(hamiltonian_dict,T_ai,L_ia):
    
    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']
    term = ( h_o_v - np.einsum('id,li->ld',L_ia,h_o_o)
                   + np.einsum('la,ad->ld',L_ia,h_v_v)
                   - np.einsum('la,kd,ak->ld',L_ia,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',L_ia,h_o_v,T_ai))
    
    return(term)

def make_lambda_operator(hamiltonian_dict, T_ai):
    
    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']


    L, D = h_o_v.shape
    N = L * D
    
    def matvec(x):
        lam = x.reshape(L, D)
        term = (   - np.einsum('id,li->ld',lam,h_o_o)
                   + np.einsum('la,ad->ld',lam,h_v_v)
                   - np.einsum('la,kd,ak->ld',lam,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',lam,h_o_v,T_ai))
        return term.reshape(-1)

    return LinearOperator((N, N), matvec=matvec, dtype=hamiltonian_dict['h_occ_vrt'].dtype) 

def l_amp_linear_soln(hamiltonian_dict,T_ai):
    A = make_lambda_operator(hamiltonian_dict,T_ai)
    b = -hamiltonian_dict['h_occ_vrt'].reshape(-1)
    x_sol, info = gmres(A, b)
    L_ia = x_sol.reshape(hamiltonian_dict['h_occ_vrt'].shape)
    
    return(L_ia)


# propagation 
def solve_ivp_wrapper_T_0(
    ode_func: str ,
    hamiltonian_dict: np.array,
    final_time: float,
    step_size: float,
    method_of_integration: str,
    ) -> Union[Tuple[np.ndarray,np.ndarray,np.ndarray],Tuple[Tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]]]:
    """Wrapper for the scipy ode solver for a 1 electron hamiltonian_dict system  

    Parameters
    ----------
    ode_func : Callable[None]
        The numerical ODE functions which are the Equations of motion from TDCC, ex.'interaction_picture_differential_equation',
        'schrodinger_picture_differential_equation'  
    hamiltonian_dict : np.array
        1 Electron hamiltonian_dict 
    reference_state : int
        Number of electron to create the reference configuration used to the initial value problem of the coupled TDCC odes
        ex. reference_state = 2, has corresponding occupation number vector (1,1,0,0)
    final_time : float
        Final time to solve the ODE until 
    step_size : float
        Step size of integration 
    method_of_integration : str
        The different Integrators that can be used in scipys ivp solver, Valid integrators are, 
        'RK23','RK45','DOP853','BDF' cannot use LSODA or stiff integrators  
    interaction_picture : bool, optional
        Parameter indicates whether the ode is the interaction picture and modifies the input hamiltonian_dict accordingly ,by default False
    thermofield : bool, optional
        Parameter indicates whether the input hamiltonian_dict is the thermofield hamiltonian_dict accordingly and modifies the 
        ivp solve,by default False

    Returns
    -------
    Union[Tuple[np.ndarray,np.ndarray,np.ndarray],Tuple[Tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]]]
        0 index element of Tuple: returns a tuple 3 arrays if interaction picture is False
            Array of time the ODEs are evaluated over [0,final_time], 
            Array of T_0 evaluated over the range of time [0, final time],
            Array of T_ai evaluated over the range of the time [0, final time]
        1 index element of Tuple: returns a tuple 4 arrays if interaction picture is True
            Array of time the ODEs are evaluated over [0,final_time], 
            Array of T_0 evaluated over the range of time [0, final time],
            Array of T_ai evaluated over the range of the time [0, final time],
            Array of correction factor to multiply T_0 by for the correct autocorrelation function e^{T_0} 
    """

    if ode_func is response_differential_equation:
        response = True

    else:
        response = False
        
    h_v_o_shape = hamiltonian_dict['h_vrt_occ'].shape
    h_o_v_shape = hamiltonian_dict['h_occ_vrt'].shape
    
    t_0 = complex(0)
    t_ai = np.zeros(h_v_o_shape,dtype=complex)
    if 't_init' in hamiltonian_dict:
        t_ai = hamiltonian_dict['t_init'] 
    init_amps = np.concatenate((t_ai.flatten(), np.array([t_0])))
        
    if response == True:
        l_ia = np.zeros(h_o_v_shape,dtype=complex)
        init_amps = np.concatenate((init_amps,l_ia.flatten())) 
    
    arguments = hamiltonian_dict
    hbar = .6582119569
    sol = scp.integrate.solve_ivp(ode_func,(0, (final_time+step_size)/hbar), init_amps, 
                                t_eval=np.arange(0, final_time + step_size, step_size)/hbar, 
                                args=(arguments,),method=method_of_integration,rtol=1e-12,atol=1e-14)
    
    time_values = sol.t
    y_solutions = sol.y.T
    
    num_elems = np.prod(h_v_o_shape)
    t_0_values = np.array([y_solutions[i][num_elems] for i in range(len(time_values))])
    t_ai_matrix_values = np.array([(sol.y.T[i][:num_elems]).reshape(h_v_o_shape) 
                          for i in range(len(time_values))])
    
    if response == True:
        
        l_ia_matrix_values = np.array([(sol.y.T[i][num_elems + 1 :]).reshape(h_o_v_shape)
                               for i in range(len(time_values))])
        
        return(time_values,t_0_values,t_ai_matrix_values,l_ia_matrix_values)
        
    return(time_values,t_0_values,t_ai_matrix_values)

# Properties 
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
        integrand_L_0 = np.exp(-1j*eigenvalue*time)*np.exp(-T_0_amplitudes)*L_0_contraction
        integrand_L_ia = (np.exp(-1j*eigenvalue*time)*np.exp(-T_0_amplitudes))[:,np.newaxis,np.newaxis]*L_ia_amplitudes
        ft_L_0 = np.trapezoid(integrand_L_0,time) + np.trapezoid(np.conj(integrand_L_0),time)
        ft_L_ia = np.trapezoid(integrand_L_ia,time,axis=0) + np.trapezoid(np.conj(integrand_L_ia),time,axis=0)
        # breakpoint()
        
        L_ia = ft_L_ia/ft_L_0 
        
        return(T_ai,L_ia)
    # breakpoint()
    return(T_ai,ft_T_0) 

def t_amp_optimization(hamiltonian_dict,init_tamp,damping_coeff=1):
    
    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']
    
    T_ai = init_tamp.copy()
    
    # d_ai = np.zeros((len(np.diag(h_v_v)),len(np.diag(h_o_o))))
    # D_ai = -(d_ai+np.diag(h_o_o))
    # D_ai += ((d_ai.T+np.diag(h_v_v))).T
    
    D_ai = - np.diag(h_o_o)[None, :] + np.diag(h_v_v)[:, None]
    # breakpoint()
    R_ai = (h_v_o 
                    -np.einsum('ji,aj->ai',h_o_o,T_ai) 
                    +np.einsum('ab,bi->ai',h_v_v,T_ai)
                    -np.einsum('kb,bi,ak-> ai',h_o_v,T_ai,T_ai))

    counter = 0 
    while np.max(np.abs(R_ai)) >= 1E-10:
        
        delta_T_ai = -damping_coeff*R_ai/D_ai  
        T_ai += delta_T_ai 
 
        R_ai = (h_v_o 
                        -np.einsum('ji,aj->ai',h_o_o,T_ai) 
                        +np.einsum('ab,bi->ai',h_v_v,T_ai)
                        -np.einsum('kb,bi,ak-> ai',h_o_v,T_ai,T_ai))    
        counter +=1  
        if counter >= 10000:
            print('Iterative procedure for T_amplitudes exceeded 1000 iterations')
            print('initial T_amp',init_tamp)
            print('Final T_amp',T_ai)
            print('Residual at failure:',R_ai)
            print('Returning T_amp')
            return(T_ai)
    # breakpoint()
    print(f'completed iterative procedure after {counter} steps')
    print('init_tamp',init_tamp)
    print('residual for init',(h_v_o 
                        -np.einsum('ji,aj->ai',h_o_o,init_tamp) 
                        +np.einsum('ab,bi->ai',h_v_v,init_tamp)
                        -np.einsum('kb,bi,ak-> ai',h_o_v,init_tamp,init_tamp)))
    print('opt t-amp', T_ai)
    print('residual for opt',(h_v_o 
                        -np.einsum('ji,aj->ai',h_o_o,T_ai) 
                        +np.einsum('ab,bi->ai',h_v_v,T_ai)
                        -np.einsum('kb,bi,ak-> ai',h_o_v,T_ai,T_ai)))
    
    if np.any((np.abs(T_ai.real) >= 1e2) | np.isnan(T_ai) | np.isinf(T_ai)):
        print('Unstable optimization returning init t-amps')
        return(init_tamp)
    
    return(T_ai)

def l_amp_optimization(hamiltonian_dict,t_amp,init_l_amp,damping_coeff=1):
    
    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']
    
    T_ai = t_amp.copy()
    L_ia  = init_l_amp.copy()
    
    d_ai = np.zeros((len(np.diag(h_v_v)),len(np.diag(h_o_o))))
    D_ai = -(d_ai+np.diag(h_o_o))
    D_ai += ((d_ai.T+np.diag(h_v_v))).T
    D_ia = D_ai.T

    Q_ia = (h_o_v 
                   - np.einsum('id,li->ld',L_ia,h_o_o)
                   + np.einsum('la,ad->ld',L_ia,h_v_v)
                   - np.einsum('la,kd,ak->ld',L_ia,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',L_ia,h_o_v,T_ai))

    counter = 0
    
    while (np.abs(Q_ia) >= 1E-10).all():
        
        delta_L_ia = -damping_coeff*Q_ia/D_ia  
        L_ia += delta_L_ia 
 
        Q_ia = (h_o_v 
                   - np.einsum('id,li->ld',L_ia,h_o_o)
                   + np.einsum('la,ad->ld',L_ia,h_v_v)
                   - np.einsum('la,kd,ak->ld',L_ia,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',L_ia,h_o_v,T_ai))
        counter += 1     
        if counter >= 1000:
            print('Iterative procedure for L_amplitudes exceeded 1000 iterations')
            print('initial L_amp',init_l_amp)
            print('Final L_amp',L_ia)
            print('Residual at failure:',Q_ia)
            print('Returning L_amp')
            return(L_ia)
    
    print(f'completed iterative procedure after {counter} steps')
    print('init_l_amp',init_l_amp)
    print('residual for init',(h_o_v 
                   - np.einsum('id,li->ld',init_l_amp,h_o_o)
                   + np.einsum('la,ad->ld',init_l_amp,h_v_v)
                   - np.einsum('la,kd,ak->ld',init_l_amp,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',init_l_amp,h_o_v,T_ai)))
    print('opt l-amp', L_ia)
    print('residual for opt',(h_o_v 
                   - np.einsum('id,li->ld',L_ia,h_o_o)
                   + np.einsum('la,ad->ld',L_ia,h_v_v)
                   - np.einsum('la,kd,ak->ld',L_ia,h_o_v,T_ai)
                   - np.einsum('id,lb,bi->ld',L_ia,h_o_v,T_ai)))
    
 
    if np.any((np.abs(L_ia.real) >= 1e2) | np.isnan(L_ia) | np.isinf(L_ia)):
        print('Unstable optimization returning init t-amps')
        return(init_l_amp)

    return(L_ia)

def t_density_matrix(T_ai:np.array)-> np.array:
    """
    Calculates the density matrix given an correctly scaled time integrated T_ai matrix

    Parameters
    ----------
    T_ai : np.array
        Correctly scaled time integrated T_ai matrix
    n_occ : int
        number of electrons in system
    thermofield : bool, optional
        Conditional input to use thermofield hamiltonian, by default False

    Returns
    -------
    np.array
        Density Matrix 
    """    
    n_vrt,n_occ = T_ai.shape
 
    orbital_matrix = np.zeros(((n_vrt+n_occ),n_occ),dtype=np.complex128) 

    orbital_matrix[:n_occ,:n_occ] = np.eye(n_occ,n_occ)
    orbital_matrix[n_occ:,] = T_ai
    
    # doing the transpose 
    orbital_matrix_transpose = np.conjugate(orbital_matrix).T

    # overlap matrix 
    overlap_matrix = orbital_matrix_transpose @ orbital_matrix

    # now we diagonalize the overlap matrix S
    overlap_matrix_eigenvalue, overlap_matrix_eigenvectors  = np.linalg.eig(overlap_matrix)
    eigenvalue_matrix_sqrt_inv = np.diag(overlap_matrix_eigenvalue**(-0.5))

    #overlap_matrix_sqrt_inv  = overlap_matrix_eigenvecs @ eigenvalue_matrix_sqrt_inv @ overlap_matrix_eigenvecs.T
    overlap_matrix_sqrt_inv  = overlap_matrix_eigenvectors @ eigenvalue_matrix_sqrt_inv @ np.linalg.inv(overlap_matrix_eigenvectors) #this is better accuracy than trans

    #orthogonalized orbitals 
    orthogonalized_orbital_matrix = (orbital_matrix @ overlap_matrix_sqrt_inv ) 
    orthogonalized_orbital_matrix_transpose =  overlap_matrix_sqrt_inv @ orbital_matrix.T 

    # check the overlap is orthogonal 
    # print(orthogonalized_orbital_matrix_transpose @ orthogonalized_orbital_matrix)
    density_matrix = orthogonalized_orbital_matrix @ orthogonalized_orbital_matrix_transpose
    
    return(density_matrix)

def response_density_matrix(T_ai,L_ia):
    
    n_vrt,n_occ = np.shape(T_ai)
    full_dim = n_vrt+n_occ 
      
    d_vrt_occ = T_ai - np.einsum('ia,di,al->dl',L_ia,T_ai,T_ai)
    
    d_occ_vrt = L_ia
    d_vrt_vrt = np.einsum('id,ei->ed',L_ia,T_ai)
    
    d_occ_occ = -np.einsum('ma,al->ml',L_ia,T_ai)
    d_occ_occ += np.eye(np.shape(d_occ_occ)[0])
    
    density_matrix = np.zeros((full_dim,full_dim),dtype=complex)
    
    density_matrix[:n_occ, :n_occ] = d_occ_occ  
    density_matrix[n_occ:, n_occ:] = d_vrt_vrt
    density_matrix[n_occ:, :n_occ] = d_vrt_occ
    density_matrix[:n_occ, n_occ:] = d_occ_vrt
    
    # breakpoint()
    # density_matrix = 0.5*(density_matrix+density_matrix.T)
    
    return(density_matrix)

def thermofield_density_matrix(T_ai,partial_occupation):
    # breakpoint()
    sin_theta = np.sqrt(partial_occupation)
    cos_theta = np.sqrt(1-partial_occupation)
    density_matrix = (np.einsum('p,q,pq->pq', sin_theta, sin_theta, np.eye(len(sin_theta))) + np.einsum('p,q,pq->pq', cos_theta, sin_theta, T_ai))
    # breakpoint()
    
    # density_matrix += density_matrix.T
    # density_matrix *= 0.5
    return(density_matrix)

def get_physical_density_matrix(thermofield_density_matrix,parital_occupation) -> np.array:
    """
    Transforms the thermofield density matrix in to a physical Density matrix using bogoliubov transformation
    Parameters
    ----------
    thermofield_denisty_matrix : np.array
        _description_
    Hamiltonian : np.array
        _description_
    electron_occupation : int
        _description_
    reference_temperature : float
        _description_

    Returns
    -------
    np.array
        _description_
    """
    
    sin = np.sqrt(parital_occupation)
    cos = np.sqrt(1-parital_occupation)
    number_orbitals = len(parital_occupation)
    
    # calculate the bogoliubov block matricies  
    b_ai = np.einsum('i,j ->ij',cos,sin)
    b_ia = np.einsum('i,j ->ij',sin,cos) #h_occ_vrt
    b_ab =  np.einsum('i,j ->ij',cos,cos) #h_occ_occ
    b_ij =  np.einsum('i,j ->ij',sin,sin) #h_vrt_vrt

    
    thermofield_density_matrix_ij = thermofield_density_matrix[:number_orbitals,:number_orbitals]  
    thermofield_density_matrix_ab = thermofield_density_matrix[number_orbitals:,number_orbitals:]
    thermofield_density_matrix_ai = thermofield_density_matrix[number_orbitals:,:number_orbitals] #= hia #vrt occ FLIPPED NOW 
    thermofield_density_matrix_ia = thermofield_density_matrix[:number_orbitals,number_orbitals:] 

    # convert the blocks by hadamard product with respective block 
    thermofield_density_matrix_ij = thermofield_density_matrix_ij*b_ij
    thermofield_density_matrix_ab = thermofield_density_matrix_ab*b_ab
    thermofield_density_matrix_ia = thermofield_density_matrix_ia*b_ia
    thermofield_density_matrix_ai = thermofield_density_matrix_ai*b_ai
    # physical density matrix 
    physical_density_matrix = (thermofield_density_matrix_ij
                               +thermofield_density_matrix_ab
                               +thermofield_density_matrix_ia
                               +thermofield_density_matrix_ai)
    
    
    physical_density_matrix = (thermofield_density_matrix_ij+thermofield_density_matrix_ab+thermofield_density_matrix_ia+thermofield_density_matrix_ai)
    # breakpoint()

    return(physical_density_matrix)

# Debugging 

def exact_solution(Hamiltonian,n_el,state_of_interest,thermofield = False):
    # should eat the hamiltonian produce density matrix and energy of exact scheme
    eig_vals,eig_vecs = np.linalg.eigh(Hamiltonian)

    if thermofield == True: 
        energy_combos = list(
            itool.chain.from_iterable(
                itool.combinations(eig_vals, r) 
                for r in range(1, len(eig_vals) + 1)
            )
        )

        # For index-based combinations (recommended for numerical stability):
        indices_list = list(
            itool.chain.from_iterable(
                itool.combinations(range(len(eig_vals)), r) 
                for r in range(1, len(eig_vals) + 1)
            )
        )
    # determine configuration energies there are n_el eigenvalues which sum to be the config energies 
    # you cannot have the same eigenvalue more than once
    else:
        energy_combos = itool.combinations(eig_vals,n_el)
        indices_list = list(itool.combinations(range(len(eig_vals)), n_el))
    
    # determine all configuration energies 
    energy_vals = np.array([sum(item) for item in energy_combos])

    # determination of combination of energies which are closest to state of interest
    energy_overlap = np.abs(energy_vals-state_of_interest)
    max_overlap = np.argmin(energy_overlap)
    exact_energy_indices =indices_list[max_overlap]
    
    exact_energy = 0 
    exact_density_matrix = 0
    
    canonical_orbitals = []
    for i in exact_energy_indices:
        exact_energy += eig_vals[i]
        exact_density_matrix += np.einsum('p,q->pq',eig_vecs[:,i],eig_vecs[:,i])
        canonical_orbitals.append(eig_vecs[:,i])
    canonical_orbitals = np.array(canonical_orbitals).T
    
    if thermofield== True:
        n_el_eff = len(exact_energy_indices)
        return(exact_energy,exact_density_matrix,canonical_orbitals,n_el_eff)
    
    # breakpoint()
    return(exact_energy,exact_density_matrix,canonical_orbitals) 

def build_Hbar(hamiltonian_dict,T_ai,n_el,state_of_interest):
    h_bar_vrt_occ = (hamiltonian_dict['h_vrt_occ'] - np.einsum('ki,ak->ai',hamiltonian_dict['h_occ_occ'],T_ai) 
                    + np.einsum('ab,bi->ai',hamiltonian_dict['h_vrt_vrt'],T_ai) 
                    - np.einsum('kb,ak,bi->ai',hamiltonian_dict['h_occ_vrt'],T_ai,T_ai))
    h_bar_occ_vrt = hamiltonian_dict['h_occ_vrt']
    h_bar_vrt_vrt = hamiltonian_dict['h_vrt_vrt'] - np.einsum('ib,ai->ab',hamiltonian_dict['h_occ_vrt'],T_ai)
    h_bar_occ_occ = hamiltonian_dict['h_occ_occ'] + np.einsum('ib,bj->ij',hamiltonian_dict['h_occ_vrt'],T_ai)
    
    T_ai_shape = T_ai.shape
    L_ia_shape = T_ai.T.shape
    dim = np.sum(T_ai_shape)
    h_bar = np.zeros((dim,dim),dtype=complex)

    h_bar[:n_el,:n_el]  = h_bar_occ_occ
    h_bar[n_el:, n_el:] = h_bar_vrt_vrt
    h_bar[n_el:, :n_el] = h_bar_vrt_occ
    h_bar[:n_el, n_el:] = h_bar_occ_vrt
    
    # only works for 1 electron systems 
    if n_el == 1:
        # Left eigenvector check
        left_eigenvalues,left_eigenvectors = np.linalg.eig(h_bar.T)

        # Determine eigenvector which corresponds to eigenstate 
        # intermediate normalization fo first component is 1 
        
        energy_overlap = np.abs(left_eigenvalues-state_of_interest)
        max_overlap = np.argmin(energy_overlap)
        # exact_energy_indices =left_eigenvalues[max_overlap]
        # breakpoint()
        left_eigenstate = left_eigenvectors[:,max_overlap]
        left_eigenstate= left_eigenstate/left_eigenstate[0]
        
        # Check that lambda and T satisfy stationary
        lambda_bar = left_eigenstate[1:].reshape(L_ia_shape)
        
        return(h_bar,lambda_bar)
        
    return(h_bar)

def energy_finder(T_0,time):
    # return location of peak with highest intensity 
    freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(time),time[1]))
    spectra = np.fft.fftshift(np.fft.fft(np.exp(np.array(T_0))))

    peak_locations, peak_properties = scp.signal.find_peaks(np.abs(spectra),height=0)
    max_peak_index = np.argmax(peak_properties['peak_heights'])
    
    energy_of_interest = freq_range[peak_locations[max_peak_index]]

    plt.title('Fourier spectra of autocorrelation function')
    plt.plot(freq_range,np.abs(spectra))
    plt.xlim(-30,30)
    plt.xlabel('Frequency')
    plt.ylabel('Amplitude')
    plt.show()
    # breakpoint()
    peaks = freq_range[peak_locations]
    
    return(energy_of_interest,peaks,freq_range)

def L_stationary_cond(hamiltonian_dict,T_ai,L_ia):
    residual =(hamiltonian_dict['h_occ_vrt'] 
                   - np.einsum('id,li->ld',L_ia,hamiltonian_dict['h_occ_occ'])
                   + np.einsum('la,ad->ld',L_ia,hamiltonian_dict['h_vrt_vrt'])
                   - np.einsum('la,kd,ak->ld',L_ia,hamiltonian_dict['h_occ_vrt'],T_ai)
                   - np.einsum('id,lb,bi->ld',L_ia,hamiltonian_dict['h_occ_vrt'],T_ai))
    return(residual)

def coupled_cluster_energy(hamiltonian_dict,T_ai):
    E_cc = np.trace(hamiltonian_dict['h_occ_occ'])+  np.einsum('ia,ai->',hamiltonian_dict['h_occ_vrt'],T_ai)
    return(E_cc)


def exact_t_amplitudes(canonical_orbitals,number_electrons):
    orbital_coefficient_matrix = canonical_orbitals@np.linalg.inv(canonical_orbitals[:number_electrons,:number_electrons])
    t_amps = orbital_coefficient_matrix[number_electrons:]
    return(t_amps)

def T_residual(hamiltonian_dict,T_ai):
    h_o_o = hamiltonian_dict['h_occ_occ']
    h_v_v = hamiltonian_dict['h_vrt_vrt']
    h_v_o = hamiltonian_dict['h_vrt_occ']
    h_o_v = hamiltonian_dict['h_occ_vrt']
    residual = (h_v_o 
                    -np.einsum('ji,aj->ai',h_o_o,T_ai) # this index was incorrect
                    +np.einsum('ab,bi->ai',h_v_v,T_ai)
                    -np.einsum('kb,bi,ak-> ai',h_o_v,T_ai,T_ai))
    return(residual)