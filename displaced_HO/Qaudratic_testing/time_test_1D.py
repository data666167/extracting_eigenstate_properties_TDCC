import numpy as np
import dense_ops_1D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18 as dof
import matplotlib.pyplot as plt

h_ED = {}
h_ED[(0,0)] = np.array([0]) 
h_ED[(1,0)] = np.array([2])
h_ED[(1,1)] = np.array([[2]]) 
h_ED[(2,0)] = np.array([[0]]) 
h_ED[(0,1)] = np.copy(h_ED[(1,0)]) 
h_ED[(0,2)] = np.copy(h_ED[(2,0)])

basis_size_per_mode = 200
vals,vecs  = diag.exact_diagonalization_1_mode(h_ED,basis_size_per_mode)

vecs[:,0][:5]
breakpoint()