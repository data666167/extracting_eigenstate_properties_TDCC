import numpy as np
import diagonalization as diag
import pandas as pd

hamiltonian = {}
    
hamiltonian[(0,0)] = 1
hamiltonian[(1,0)] = np.array([.8,.2])  
hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

single_mode_basis_size = 50
eigvals,vecs = diag.exact_diagonalization_2_mode(hamiltonian,single_mode_basis_size)
# for storage
table_of_eigvecs = np.vstack([eigvals,vecs])
np.savez(f'./results/stored_eig_info_single_basis_{single_mode_basis_size}',table_of_eigvecs)

eigenvalue_idx = 2
config_element_idx = {}
config_element_idx[(0, 0)] = 0 + 1 
config_element_idx[(0, 1)] = 1 + 1 
config_element_idx[(0, 2)] = 2 + 1 
config_element_idx[(1, 0)] = (single_mode_basis_size) + 1 
config_element_idx[(1, 1)] = single_mode_basis_size + 2 
config_element_idx[(2, 0)] = 2*(single_mode_basis_size) + 1 

config_element = {}
config_element[(0, 0)] = table_of_eigvecs[config_element_idx[(0, 0)],eigenvalue_idx]
config_element[(1, 0)] = table_of_eigvecs[config_element_idx[(1, 0)],eigenvalue_idx]
config_element[(0, 1)] = table_of_eigvecs[config_element_idx[(0, 1)],eigenvalue_idx]
config_element[(1, 1)] = table_of_eigvecs[config_element_idx[(1, 1)],eigenvalue_idx]
config_element[(0, 2)] = table_of_eigvecs[config_element_idx[(0, 2)],eigenvalue_idx]
config_element[(2, 0)] = table_of_eigvecs[config_element_idx[(2, 0)],eigenvalue_idx]
breakpoint()
config_element[(0, 1)] /= config_element[(0, 0)]
config_element[(0, 2)] /= config_element[(0, 0)]
config_element[(1, 0)] /= config_element[(0, 0)]
config_element[(1, 1)] /= config_element[(0, 0)]
config_element[(2, 0)] /= config_element[(0, 0)]

exact_t_1_amplitude = np.array([config_element[(1,0)],config_element[(0,1)]]) 
exact_t_2_amplitude = np.array([[np.sqrt(2)*(config_element[(2,0)]),config_element[(1,1)]],
                                [config_element[(1,1)],np.sqrt(2)*(config_element[(0,2)])]])
exact_t_2_amplitude -= np.outer(exact_t_1_amplitude,exact_t_1_amplitude) 


np.array([[np.sqrt(2)*(C_dict_0[(2,0)]),C_dict_0[(1,1)]],[C_dict_0[(1,1)],np.sqrt(2)*(C_dict_0[(0,2)])]]) - np.outer(t_1_exact_0,t_1_exact_0)

C_dict_0[(0, 0)]:0
C_dict_0[(0, 1)]:1
C_dict_0[(0, 2)]:2
C_dict_0[(1, 0)]:50
C_dict_0[(2, 0)]:100
C_dict_0[(1, 1)]:51


table_of_eigvecs[0:]

# eigvals,vecs 


breakpoint()
# matches the file 0.36083144591929367
# check exact extracted values 
C_dict_0 = {}
# evalgs = 0.36083223631807404 # idx 0 
C_dict_0[(0, 0)] = 0.7335703687708123 
C_dict_0[(1, 0)] = -0.5781814916100689/C_dict_0[(0, 0)] 
C_dict_0[(0, 1)] = -0.03855188493427708/C_dict_0[(0, 0)] 
C_dict_0[(1, 1)] = -0.004836429155275198/C_dict_0[(0,0)] 
C_dict_0[(0, 2)] = -0.018424659663826677/C_dict_0[(0,0)] 
C_dict_0[(2, 0)] = 0.31815303274256157/C_dict_0[(0,0)]
t_1_exact_0 =np.array([C_dict_0[(1,0)],C_dict_0[(0,1)]])
t_2_exact_0 = np.array([[np.sqrt(2)*(C_dict_0[(2,0)]),C_dict_0[(1,1)]],[C_dict_0[(1,1)],np.sqrt(2)*(C_dict_0[(0,2)])]]) - np.outer(t_1_exact_0,t_1_exact_0)
# energy_check_0 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_0) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_0,t_1_exact_0)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_0))

C_dict_0[(0, 0)]:0
C_dict_0[(0, 1)]:1
C_dict_0[(0, 2)]:2
C_dict_0[(1, 0)]:50
C_dict_0[(2, 0)]:100
C_dict_0[(1, 1)]:51

C_dict_1 = {}
# 1.3516629050135012 # idx 1 
C_dict_1[(0, 0)] = -0.5718573613019313
C_dict_1[(1, 0)] = -0.28162747723299836/C_dict_1[(0, 0)] 
C_dict_1[(0, 1)] = 0.05432998624166496/C_dict_1[(0, 0)]
C_dict_1[(1, 1)] = 0.023123752614380155/C_dict_1[(0, 0)] 
C_dict_1[(0, 2)] = 0.012558707207194764/C_dict_1[(0, 0)] 
C_dict_1[(2, 0)] = 0.5682955057426333/C_dict_1[(0, 0)]
t_1_exact_1 =np.array([C_dict_1[(1,0)],C_dict_1[(0,1)]])
t_2_exact_1 = np.array([[((2/np.sqrt(2))*C_dict_1[(2,0)]),C_dict_1[(1,1)]],[C_dict_1[(1,1)],((2/np.sqrt(2))*C_dict_1[(0,2)])]]) - np.outer(t_1_exact_1,t_1_exact_1)
# energy_check_1 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_1) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_1,t_1_exact_1)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_1))

C_dict_2 ={}
# 2.342493915514934  # idx 2
C_dict_2[(0, 0)]= 0.3177254791009629
C_dict_2[(1, 0)]= 0.5569608835689838 /C_dict_2[(0, 0)]
C_dict_2[(0, 1)]= -0.04346167502378134/C_dict_2[(0, 0)]
C_dict_2[(1, 1)]= -0.05770653206112978 /C_dict_2[(0, 0)]
C_dict_2[(0, 2)]= -0.005187552364013682 /C_dict_2[(0, 0)]
C_dict_2[(2, 0)]= -0.031015751984568178/C_dict_2[(0, 0)]
t_1_exact_2 =np.array([C_dict_2[(1,0)],C_dict_2[(0,1)]])
t_2_exact_2 = np.array([[((2/np.sqrt(2))*C_dict_2[(2,0)]),C_dict_2[(1,1)]],[C_dict_2[(1,1)],((2/np.sqrt(2))*C_dict_2[(0,2)])]]) - np.outer(t_1_exact_2,t_1_exact_2)
# energy_check_2 = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_1_exact_2) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_1_exact_2,t_1_exact_2)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_2_exact_2))

C_dict_4 = {}
# 3.333326330864198 # idx 4
C_dict_4[(0, 0)] = 0.14525254760982326
C_dict_4[(1, 0)] = 0.4349174741410483 /C_dict_4[(0, 0)]
C_dict_4[(0, 1)] = -0.025845711454162257 /C_dict_4[(0, 0)]
C_dict_4[(1, 1)] = -0.061755990961566955 /C_dict_4[(0, 0)]
C_dict_4[(0, 2)] = -0.001209867616689047 /C_dict_4[(0, 0)]
C_dict_4[(2, 0)] = 0.4378031612095525/C_dict_4[(0, 0)]
t_1_exact_4 =np.array([C_dict_4[(1,0)],C_dict_4[(0,1)]])
