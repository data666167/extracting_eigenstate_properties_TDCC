import numpy as np
import scipy as scp
from typing import Union,Tuple


def fermi_dirac_mu(Hamiltonian:np.array, reference_temp:float, number_electrons:int) -> tuple[float,np.array] :
    """For use to define thermofield hamiltonian, uses newtons method to find the chemical potential and partial occupation using the 
    fermi dirac equation for a given reference temperature 

    Parameters
    ----------
    Hamiltonian : np.array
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
    mu = 0
    orbital_eigen_energies, _ =  np.linalg.eigh(Hamiltonian) # choice or orbital energies arbitrary and only affect the amplitude  
    kb = 1                                                                    
    reference_temp = 1/(kb*reference_temp)
    
    partial_occupation = 1/(1+np.exp(reference_temp*orbital_eigen_energies-mu)) # partial orbital occupation
    
    convergence = 1E-14 
    while np.abs(np.sum(partial_occupation)-number_electrons)> convergence: 
        # newtons method
        partial_occupation = 1. / (1. + np.exp(reference_temp*orbital_eigen_energies - mu))
        n = np.sum(partial_occupation) - number_electrons
        dn = np.sum((partial_occupation**2)*(np.exp(reference_temp*orbital_eigen_energies-mu))) # the bracket might be in the way for reference temp*orbital  n_p = 1. / (1. + np.exp(beta * E - mu))
        mu -= n/dn 

    return(mu,partial_occupation)

def h_tilde(Hamiltonian:np.array,partial_occupation:np.array) -> np.array:
    """For use to define thermofield hamiltonian, creates bogoliubov transformed hamiltonian using the partial occupation of orbitals calculated from fermi dirac 

    Parameters
    ----------
    Hamiltonian : np.array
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
    
    h_tilde_dict = {'h_ai' : np.einsum('i,j ->ij',cos,sin)*Hamiltonian, #h_vrt_occ
    'h_ia' : np.einsum('i,j ->ij',sin,cos)*Hamiltonian, #h_occ_vrt
    'h_ab' :  np.einsum('i,j ->ij',cos,cos)*Hamiltonian, #h_occ_occ
    'h_ij' :  np.einsum('i,j ->ij',sin,sin)*Hamiltonian} #h_vrt_vrt}


    return(h_tilde_dict)

def n_tilde(partial_occupation:np.array) -> np.array:
    """For use to define thermofield hamiltonian, creates bogoliubov transformed hamiltonian using the partial occupation of orbitals calculated from fermi dirac 

    Parameters
    ----------
    partial_occupation : np.array
        1d array of the partial occupation of all orbitals given the 1d hamiltonian and given fermi dirac distribution  

    Returns
    -------
    np.array
        the thermofield transformed number operator 
    """
    
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)

    n_tilde_dict = {'n_ai' : np.einsum('i,j ->ij',cos,sin)*np.eye(len(partial_occupation)), #n_vrt_occ
    'n_ia' : np.einsum('i,j ->ij',sin,cos)*np.eye(len(partial_occupation)), #n_occ_vrt
    'n_ab' :  np.einsum('i,j ->ij',cos,cos)*np.eye(len(partial_occupation)), #n_occ_occ
    'n_ij' :  np.einsum('i,j ->ij',sin,sin)*np.eye(len(partial_occupation))} #n_vrt_vrt}

    return(n_tilde_dict)

def initialize_tamplitude(init_den,partial_occupation):
    
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)
    
    # comes from density matrix equation
    T_matrix_initial = init_den.copy()
    T_matrix_initial -= np.einsum('p,q,pq->pq', sin, sin, np.eye(len(partial_occupation))) # The np.eye allows for the dirac delta condition to be enforced from eqaution 106
    T_matrix_initial /= np.einsum('p,q->pq', cos, sin)
    # breakpoint()
    return(T_matrix_initial)

def thermofield_opt(dT_ai:np.array,H:np.array,N:np.array,partial_occupation:np.array) ->  Tuple[np.array, float]:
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
    
    eigenstate_occupation = []
    
    sin = np.sqrt(partial_occupation)
    cos = np.sqrt(1-partial_occupation)
    
    eigenstate_number_op  = {'n_ai' : np.einsum('i,j ->ij',cos,sin)*np.eye(len(partial_occupation)), #n_vrt_occ
    'n_ia' : np.einsum('i,j ->ij',sin,cos)*np.eye(len(partial_occupation)), #n_occ_vrt
    'n_ab' :  np.einsum('i,j ->ij',cos,cos)*np.eye(len(partial_occupation)), #n_occ_occ
    'n_ij' :  np.einsum('i,j ->ij',sin,sin)*np.eye(len(partial_occupation))}
    
    dT_N = np.zeros(np.shape(dT_ai))    
    dT_N += eigenstate_number_op['n_ai']
    dT_N += np.einsum('ac,ci->ai', eigenstate_number_op['n_ab'], dT_ai)
    dT_N -= np.einsum('ki,ak->ai', eigenstate_number_op['n_ij'], dT_ai)
    dT_N -= np.einsum('kc,ak,ci->ai', eigenstate_number_op['n_ia'], dT_ai, dT_ai)            
    
    dT_H = np.zeros(np.shape(dT_ai))
    dT_H += H['h_ai']
    dT_H += np.einsum('ac,ci->ai', H['h_ab'], dT_ai)
    dT_H -= np.einsum('ki,ak->ai', H['h_ij'], dT_ai)
    dT_H -= np.einsum('kc,ak,ci->ai', H['h_ia'], dT_ai,dT_ai)
      
    mu = np.einsum('p,p,pp->', cos, sin, dT_H)
    mu /=np.einsum('p,p,pp->', cos, sin, dT_N)
    
    dT_ai = (dT_H - mu*dT_N) 
    return (dT_ai,mu)

def fermi_thermofield_prop(dT_ai:np.array,H:np.array,N:np.array,partial_occupation:np.array) ->  Tuple[np.array, float]:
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
    
    dT_N = np.zeros(np.shape(dT_ai))    
    dT_N += N['n_ai']
    dT_N += np.einsum('ac,ci->ai', N['n_ab'], dT_ai)
    dT_N -= np.einsum('ki,ak->ai', N['n_ij'], dT_ai)
    dT_N -= np.einsum('kc,ak,ci->ai', N['n_ia'], dT_ai, dT_ai)            
    
    dT_H = np.zeros(np.shape(dT_ai))
    dT_H += H['h_ai']
    dT_H += np.einsum('ac,ci->ai', H['h_ab'], dT_ai)
    dT_H -= np.einsum('ki,ak->ai', H['h_ij'], dT_ai)
    dT_H -= np.einsum('kc,ak,ci->ai', H['h_ia'], dT_ai,dT_ai)
      
    mu = np.einsum('p,p,pp->', cos, sin, dT_H)
    mu /=np.einsum('p,p,pp->', cos, sin, dT_N)
    # mu = 0
    # breakpoint()
    dT_ai = (dT_H - mu*dT_N) 
    # breakpoint()
    return (dT_ai,mu)

def analytic_fermi_dirac(Energy_eigenvalues,beta,number_electrons):
    """For use to define thermofield hamiltonian, uses newtons method to find the chemical potential and partial occupation using the 
    fermi dirac equation for a given reference temperature 

    Parameters
    ----------
    Hamiltonian : np.array
        1 electron hamiltonian 
    reference_temp : float
        Beta temperature for the reference state  
    number_electrons : int
        number of electrons in to 

    Returns
    -------
    mu, partial_occupation : tuple[float,np.array]
        mu is the chemical potential that is calculated from the fermi dirac equation 
        partial occupation is the partial occupation of the orbitals          
    """
    mu = beta*(Energy_eigenvalues[number_electrons]+Energy_eigenvalues[number_electrons-1])/2
    # breakpoint()
    # if beta >= 1.6:
    #     mu = 2.3393*beta
     
    partial_occupation = 1/(1+np.exp(beta*Energy_eigenvalues-mu)) # partial orbital occupation
    
    
    # breakpoint()
    convergence = 1E-14 
    while np.abs(np.sum(partial_occupation)-number_electrons)> convergence: 
        partial_occupation = 1. / (1. + np.exp(beta*Energy_eigenvalues - mu))
        n = np.sum(partial_occupation) - number_electrons
        dn = np.sum((partial_occupation**2)*(np.exp(beta*Energy_eigenvalues-mu))) # the bracket might be in the way for reference temp*orbital  n_p = 1. / (1. + np.exp(beta * E - mu))
        # dn = np.sum(partial_occupation * (1.0 - partial_occupation))
        mu -= n/dn
    # breakpoint()
    return(mu,partial_occupation)

def analytic_calculations(Energy_eigenvalues,beta,number_electrons,orbital_coeffs):
        # Calculate Fermi-Dirac partition function
        mu,partial_occupation = analytic_fermi_dirac(Energy_eigenvalues,beta,number_electrons)
        
        # Partition function is a prod of inverse fermi dirac funcs 
        Z = 1
        # change to for i in 
        for E in (Energy_eigenvalues):
            #Z *= (1. + np.exp(-beta * E))
            Z *= (1. + np.exp(-beta * E + mu))
            # print(beta*E<mu)
        # print(Z)
        density_mat = np.zeros((orbital_coeffs.shape))
        for idx, E in enumerate(np.flip(Energy_eigenvalues)):
            density_mat += np.exp(-beta*E)*np.outer(orbital_coeffs.T[:,idx],orbital_coeffs.T[:,idx]) 
        density_mat *= 1/Z 
        # breakpoint()
        

        # calculate thermal internal Energy
        internal_energy = sum(Energy_eigenvalues * partial_occupation)

        return partial_occupation, Z, mu, internal_energy,density_mat


def analytic_results(temp_init,temp_final,Hamiltonian,number_electrons):

    orbital_energy,orbital_coeffs = np.linalg.eigh(Hamiltonian)
     
    occupation_results = []
    mu_results = []
    Z_results = []
    internal_energy_results = []
    density_matrix_results = []
    beta_range = np.flip(np.linspace(1/temp_init,0,1000))
    # beta_range = []
    # breakpoint()
    for beta in (beta_range):
        # beta = 1. / (temp)
        partial_occupation, Z, mu, internal_energy,density_matrix = analytic_calculations(orbital_energy,beta,number_electrons,orbital_coeffs)
        occupation_results.append(partial_occupation)
        mu_results.append(mu)
        Z_results.append(Z)
        internal_energy_results.append(internal_energy)
        density_matrix_results.append(density_matrix)
        # beta_range.append(beta)
        # print(beta)  
        
    return(beta_range,internal_energy_results,occupation_results,np.array(Z_results),mu_results,density_matrix)



