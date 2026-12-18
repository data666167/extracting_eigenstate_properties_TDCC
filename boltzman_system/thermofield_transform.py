import numpy as np
import thermofield_boltz_funcs as bz
import matplotlib.pyplot as plt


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
    
    return(change_of_basis_matrix,primitive_hamiltonian)

def new_thermofield_change_of_basis(hamiltonian):
    """
    Constructs a change of basis matrix for thermofield dynamics.
    
    This function transforms a Hamiltonian from the standard basis to a diagonal 
    tensor product basis suitable for thermofield calculations. The transformation 
    involves creating a tensor product space and then constructing orthogonal 
    diagonal basis vectors.
    
    Args:
        hamiltonian (np.ndarray): Input Hamiltonian matrix (square)
        
    Returns:
        tuple: (change_of_basis_matrix, primitive_hamiltonian)
    """
    
    # Step 1: Create tensor product Hamiltonian H ⊗ I
    # This expands the Hilbert space for thermofield dynamics
    physical_hilbert_dim = hamiltonian.shape[0]
    identity_matrix = np.eye(physical_hilbert_dim)
    primitive_hamiltonian = np.kron(hamiltonian, identity_matrix)
    
    # Step 2: Construct uniform state vector (normalized)
    # This serves as the first diagonal basis vector: |u⟩ = (1/√N) Σ|i⟩
    uniform_vector = np.ones(physical_hilbert_dim) / np.sqrt(physical_hilbert_dim)
    
    # Step 3: Generate overcomplete set of diagonal basis vectors
    # Each vector is orthogonal to the uniform vector: |v_n⟩ = |n⟩ - (1/√N)|u⟩
    diagonal_vectors = []
    for n in range(physical_hilbert_dim):
        diagonal_vec = -uniform_vector / np.sqrt(physical_hilbert_dim)
        diagonal_vec[n] += 1  # Add delta function at position n
        diagonal_vectors.append(diagonal_vec)
    
    diagonal_vectors = np.array(diagonal_vectors)
    
    # Step 4: Apply Löwdin orthogonalization to remove linear dependence
    # The overcomplete set has one linearly dependent vector
    overlap_matrix = diagonal_vectors.T @ diagonal_vectors
    eigenvals, eigenvecs = np.linalg.eigh(overlap_matrix)
    
    # Step 5: Remove zero eigenvalue (linearly dependent component)
    # Keep only linearly independent eigenvectors (skip first eigenvalue ≈ 0)
    independent_eigenvecs = eigenvecs[:, 1:]
    
    # Step 6: Construct orthogonal diagonal basis
    # Transform back to original space: C_{mλ} = diagonal_vectors @ independent_eigenvecs
    reduced_diagonal_basis = diagonal_vectors @ independent_eigenvecs
    
    # Step 7: Assemble complete diagonal basis matrix
    # First column: uniform vector, remaining columns: orthogonal diagonal vectors
    diagonal_basis = np.zeros((physical_hilbert_dim, physical_hilbert_dim))
    diagonal_basis[:, 0] = uniform_vector
    diagonal_basis[:, 1:] = reduced_diagonal_basis
    
    # Step 8: Construct change of basis matrix for tensor product space
    tensor_dim = primitive_hamiltonian.shape[0]
    change_of_basis_matrix = np.zeros((tensor_dim, tensor_dim))
    
    # Track non-diagonal basis vector placement
    off_diagonal_counter = 0
    
    # Step 9: Fill change of basis matrix systematically
    for col in range(tensor_dim):
        # First N columns: map diagonal basis vectors to tensor product space
        if col < physical_hilbert_dim:
            for i in range(physical_hilbert_dim):
                # Diagonal elements (i,i) get the diagonal basis vectors
                tensor_index = i * physical_hilbert_dim + i
                change_of_basis_matrix[tensor_index, col] = diagonal_basis[i, col]
        
        # Remaining columns: place off-diagonal tensor product basis vectors
        else:
            # Find next available off-diagonal position (i ≠ j)
            placed = False
            for i in range(physical_hilbert_dim):
                for j in range(physical_hilbert_dim):
                    if i != j:  # Only off-diagonal elements
                        tensor_index = i * physical_hilbert_dim + j + off_diagonal_counter
                        
                        # Ensure we don't exceed matrix dimensions
                        if tensor_index < tensor_dim:
                            change_of_basis_matrix[tensor_index, col] = 1
                            off_diagonal_counter += 1
                            placed = True
                            break
                if placed:
                    break
    
    return change_of_basis_matrix, primitive_hamiltonian


def H_tilde_maker(hamiltonian):
    change_of_basis_mat, primitive_hamiltonian = thermofield_change_of_basis(hamiltonian)
    H_tilde = change_of_basis_mat.T@primitive_hamiltonian@change_of_basis_mat
    return(H_tilde)
                        
# hamiltonian = np.array([[7,9,1,9,0],[0,2,1,6,8],[9,0,9,2,1],[1,3,6,2,7],[12, 2, 4,1,15]],dtype=float)
hamiltonian = np.array([[7,9,2],[1,3,4],[2,4,7]],dtype=float)
# hamiltonian = np.array([[7,9],[1,3]],dtype=float)

hamiltonian += hamiltonian.T
hamiltonian *= 0.5
np.set_printoptions(2)
H_tilde = H_tilde_maker(hamiltonian)
# H_tilde_og = bz.H_tilde_maker(hamiltonian)


physical_hilbert_space_dim = hamiltonian.shape[0]

temps, int_eng_anal, occ_anal, Z_anal = bz.analytic_results_boltzmann(0.5,200,hamiltonian)

H_tilde = bz.H_tilde_partition(H_tilde)
T_0_init, T_ai_init = bz.T_inits(H_tilde) 
T_init = (T_0_init,T_ai_init)

real_temp_values,internal_energy_results,partition_results = bz.euler_solver(T_init,0.5,10000,H_tilde)

# Create a figure with 2 subplots (1 row, 2 columns)
fig, axs = plt.subplots(2, 1, figsize=(10, 10),sharex=True)

# --- First subplot: Internal Energy ---
axs[0].plot(temps, int_eng_anal, '1', label='Analytical', markevery=1500)
axs[0].plot(real_temp_values, internal_energy_results, label='Thermofield')
axs[0].set_title('Internal Energy for Single Site Rotor')
axs[0].set_ylabel('U/kb (K)', fontsize=14)
axs[0].set_xlabel('Temperature (K)')
axs[0].set_xlim(0, 200)
axs[0].tick_params(axis='both', which='major', labelsize=12)
axs[0].legend()

# --- Second subplot: Partition Function ---
axs[1].plot(temps, Z_anal, '1', label='Analytical', markevery=1500)
axs[1].plot(real_temp_values, np.array(partition_results) * physical_hilbert_space_dim, label='Thermofield')
axs[1].set_title('Partition function for Single Site Rotor')
axs[1].set_ylabel('Z', fontsize=14)
axs[1].set_xlabel('Temperature (K)')
axs[1].set_xlim(0, 200)
axs[1].tick_params(axis='both', which='major', labelsize=12)
axs[1].legend()

plt.tight_layout()
plt.show()

# # testing 

# np.set_printoptions(2)

# # test of change of basis matrix              
# H_tilde = change_of_basis_matrix.T@primitive_hamiltonian@change_of_basis_matrix
# H_tilde_true = fuck.H_tilde_maker(hamiltonian)

# # # Place hamiltonian in basis primitive basis 
# # # Its diagonal in primitive basis 
# # primitive_hamiltonian = np.diag(np.diag(hamiltonian))

# # # Write hamiltonian as in primitive tensor product basis
# # # diagonal_basis.T as C_{\lambda,m}
# # H_Tilde_1 = diagonal_basis.T@primitive_hamiltonian@diagonal_basis







