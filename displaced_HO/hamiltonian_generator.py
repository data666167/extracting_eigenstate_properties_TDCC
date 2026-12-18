import numpy as np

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
        
def random_positive_quadratic_hamiltonian_int(n, eig_min=1, eig_max=10, seed=None):
    rng = np.random.default_rng(seed)
    while True:
        # Diagonal matrix with randomly chosen positive integers
        D = np.diag(rng.integers(eig_min, eig_max + 1, size=n))
        # Random orthogonal matrix (float)
        Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
        # Construct symmetric matrix, float-valued
        H_float = Q.T @ D @ Q
        # Round to integers
        H_int = np.round(H_float).astype(int)
        # Check for positive eigenvalues and diagonals
        eigs = np.linalg.eigvalsh(H_int)
        diags = np.diag(H_int)
        if np.all(eigs > 0) and np.all(diags > 0):
            return H_int

# Usage example:
hamiltonian = random_positive_quadratic_hamiltonian_int(5)
print(hamiltonian)
breakpoint()