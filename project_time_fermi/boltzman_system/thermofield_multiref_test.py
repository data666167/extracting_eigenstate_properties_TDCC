import os
import sys
parent_dir = os.path.abspath(os.path.join(os.path.dirname('/home/oz_computron/Desktop/Research_idea/project_time_fermi/one_electron_system/tdcc_utils.py'), '..'))
sys.path.append(parent_dir)

import numpy as np
import thermofield_boltz_funcs as bz
import one_electron_system.tdcc_utils as tdcc
import scipy as scp
import matplotlib.pyplot as plt


# Define hamiltonian in physical basis 
# number of orbitals
n = 10
# number of active orbitals
m = 3
# virtual orbitals 
a = n-m

np.random.seed(42) 

rng = np.random.default_rng(seed=42)

h_mm = rng.random((m,m)) 
h_mm = 0.5*(h_mm + h_mm.T)
h_ma = 0.01*rng.random((m,a))
h_am = h_ma.T

diag = np.diag(rng.integers(1, 9, size=(a))*0.5 + 0.1)
sparse = (np.tri(a,a,-a+1) +  (np.tri(a,a,-a+4) -np.tri(a,a,-a+3)))
h_aa = rng.random((a,a))*sparse
h_aa += h_aa.T
h_aa += diag

hamiltonian = np.zeros((n,n))
hamiltonian[:m,:m] = h_mm 
hamiltonian[m:,m:] = h_aa
hamiltonian[m:,:m] = h_am
hamiltonian[:m,m:] = h_ma

# Write hamiltonian in primitive (tensored) basis 
# consts 
d_tilde = np.eye((m))
hamiltonian_primitive = np.kron(hamiltonian,d_tilde) # The element only exist if the hamiltonian is diagonal in tilde basis

# show that this is the correct way to build hamiltonian
hamiltonian_primitive_test = np.zeros((n*m,n*m))
for p in range(n):
    for q in range(m):
        bra_idx = p*m + q
        for r in range(n):
            for s in range(m):
                ket_idx = r*m + s
                if q == s:
                    hamiltonian_primitive_test[bra_idx,ket_idx] = hamiltonian[p,r]
                else:    
                    hamiltonian_primitive_test[bra_idx,ket_idx] = 0

# Test
# print(hamiltonian_primitive == hamiltonian_primitive_test) 
                

# Kronecker prod works like this 
# Row major order 
# For illustration of the index flattening 
occupation_vector_kron = []
for p in range(n):
    for q in range(m):
        flattened_index_kron = p*m + q
        occupation_vector_kron.append((p,q))
        
        

# We would like to conduct a basis transformation  
diagonal_linear_comb = np.zeros(n*m) # this is in the kronecker basis 
for p in range(n):
    for q in range(m):
        flattened_index_kron = p*m + q
        if p == q and p < m: # determining the occupied diagonal components
            diagonal_linear_comb[flattened_index_kron] = 1 
        
occupied_evals, occupied_evecs  = np.linalg.eigh(h_mm)

# Write the eigenvectors of occupied block as linear combination of diagonal states in primitive basis 
prim_basis_occ_evecs = [] 
for i in range(len(occupied_evals)):
    
    # get eigenvector in og basis 
    og_basis_occ_evec = occupied_evecs[:,i]
    
    # get eigenvector in prim basis
    prim_basis_occ_evec = np.copy(diagonal_linear_comb)
    
    occ_og_basis_index = 0
    for jdx, j in enumerate(diagonal_linear_comb):
    
        if j == 1:
            prim_basis_occ_evec[jdx] = og_basis_occ_evec[occ_og_basis_index]  
            occ_og_basis_index += 1
    prim_basis_occ_evecs.append(prim_basis_occ_evec)


# create the rest of the basis
# primitive basis
other_basis_vecs = []
primitive_vec = np.zeros(n*m) 
for p in range(n):
    for q in range(m):
        
        vec = np.copy(primitive_vec) 
        flattened_index_kron = p*m + q
        counter = 0

        if p == q and p < m:
            counter += 1

        else:
            vec[flattened_index_kron] = 1 
            other_basis_vecs.append(vec)

# Create arrays change of basis to primative basis    [Check that orientations mentioned are correct]
prim_basis_occ_evecs = np.array(prim_basis_occ_evecs) # row vectors 
other_basis_vecs = np.array(other_basis_vecs) # row vectors 
full_basis = np.concatenate((prim_basis_occ_evecs,other_basis_vecs)).T # columns 
h_tilde = full_basis.T@hamiltonian_primitive@full_basis


## Confirmation of Similarity Transform of hamiltonian 
# print(np.linalg.eigvalsh(h_tilde))
# print(np.linalg.eigvalsh(hamiltonian))

# Collect eigenvectors with lowest eigenvalues in basis 
eigvals, eigvecs = np.linalg.eigh(h_tilde) 
lowest_eigenvectors = eigvecs[:,:m]

########
# project onto 0 vector for every lowest eigenvalue eigenvector 
eigenvector_mats = []

# in new basis not old basis 
zero_vector = prim_basis_occ_evecs[0,:]  #Not sure what the zero vector 
# zero_vector = prim_basis_occ_evecs[0,:]

vectors_new_basis = full_basis.T @ full_basis
zero_vector_new = vectors_new_basis[:,0]
 
psi = 0  
for p in range(m):
    mat = np.outer(lowest_eigenvectors[:,p],lowest_eigenvectors[:,p])
    psi += mat@zero_vector_new
    
    eigenvector_mats.append(mat)

# Intermediate normalization 
norm = np.inner(zero_vector_new,psi) # not really sure what to expect here for intermediate norming this is wrong tho 
T_1 = psi/norm


T_1 = T_1[1:]
T_1 = T_1.reshape((T_1.shape[0],1))

# set print options
np.set_printoptions(formatter={'float': lambda x: "{0:0.3f}".format(x)}) 
print('Hamiltonian:')
print(hamiltonian)

# compare to exact non thermofield
original_H_dict = bz.H_tilde_partition(hamiltonian) 
exact_energy,exact_density_matrix,canonical_orbitals = tdcc.exact_solution(hamiltonian,1,np.min(eigvals)) 
t_amp_multiref_canon = tdcc.exact_t_amplitudes(canonical_orbitals,1)
t_amp_multiref_vecs = (((np.linalg.eigh(hamiltonian)[1])[:,0])/((np.linalg.eigh(hamiltonian)[1])[:,0])[0])[1:].reshape((hamiltonian.shape[0]-1,1))  
print('Original T_amplitudes: \n',t_amp_multiref_vecs)
print('Original Largest value in  residual:')
print(np.max(bz.boltzmann_thermofield_prop(t_amp_multiref_canon,original_H_dict)))

# Residual for our exact T_1
H_dict = bz.H_tilde_partition(h_tilde)
residual = bz.boltzmann_thermofield_prop(T_1,H_dict)
print('Thermofield T_amplitudes: \n',T_1) 
print('Thermofield Largest value in residual:')
print(np.max(residual))
