import numpy as np

def apply_a1(n1,basis_size):
    if n1 == 0:
        return None, 0.0
    return n1-1 , np.sqrt(n1)

def apply_a1_dag(n1,basis_size):
    if n1 + 1 == basis_size:           # prevent n1 -> N
        return None, 0.0
    return n1+1 , np.sqrt(n1+1)


def gamma_11(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 
    for K in range(dim):
        K1, fac1 = apply_a1(K, HO_basis_size)
        if K1 is None:
            continue
        K2, fac2 = apply_a1_dag(K1, HO_basis_size)
        # K2 must equal original K by construction, but no harm checking
        if K2 != K:
            continue
        val += np.conj(C[K]) * C[K] * fac1 * fac2
    return val

def gamma_anhil_1(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):
        K1, fac1 = apply_a1(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        val += np.conj(C[K1])*C[K]  * fac1 
    return val


def gamma_creat_1(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):
        K1, fac1 = apply_a1_dag(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        val += np.conj(C[K1])*C[K]  * fac1 
    return val


def gamma_double_creat_1(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):   
        K1, fac1 = apply_a1_dag(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac2 = apply_a1_dag(K1, HO_basis_size)  # a2
        if K2 is None:
            continue
        val += np.conj(C[K2])*C[K]  * fac2 *fac1
    return val

def gamma_double_anhil_1(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):   
        K1, fac1 = apply_a1(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac2 = apply_a1(K1, HO_basis_size)  # a2
        if K2 is None:
            continue
        val += np.conj(C[K2])*C[K]  * fac2 *fac1
    return val


