import numpy as np
def decode(K, N):
    n1 = K // N   # a1
    n2 = K % N    # a2
    return n1, n2

def encode(n1, n2, N):
    # n1 ≡ a1 (slow index), n2 ≡ a2 (fast index)
    return n1 * N + n2

def apply_a1(K, N):
    n1, n2 = decode(K, N)
    if n1 == 0:
        return None, 0.0
    return encode(n1-1, n2, N), np.sqrt(n1)

def apply_a1_dag(K, N):
    n1, n2 = decode(K, N)
    if n1 + 1 == N:           # prevent n1 -> N
        return None, 0.0
    return encode(n1+1, n2, N), np.sqrt(n1+1)

def apply_a2(K, N):
    n1, n2 = decode(K, N)
    if n2 == 0:
        return None, 0.0
    return encode(n1, n2-1, N), np.sqrt(n2)

def apply_a2_dag(K, N):
    n1, n2 = decode(K, N)
    if n2 + 1 == N:           # prevent n2 -> N
        return None, 0.0
    return encode(n1, n2+1, N), np.sqrt(n2+1)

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

def gamma_22(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 
    for K in range(dim):
        K1, fac1 = apply_a2(K, HO_basis_size)
        if K1 is None:
            continue
        K2, fac2 = apply_a2_dag(K1, HO_basis_size)
        # K2 must equal original K by construction, but no harm checking
        if K2 != K:
            continue
        val += np.conj(C[K]) * C[K] * fac1 * fac2
    return val

def gamma_12(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):
        K1, fac2 = apply_a2(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac1 = apply_a1_dag(K1, HO_basis_size)  # a1^\dagger
        if K2 is None:
            continue
        val += np.conj(C[K2]) * C[K] * fac1 * fac2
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

def gamma_anhil_2(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):
        K1, fac1 = apply_a2(K, HO_basis_size)  # a2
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

def gamma_creat_2(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):
        K1, fac1 = apply_a2_dag(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        val += np.conj(C[K1])*C[K]  * fac1
    return val

def gamma_double_creat_2(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):   
        K1, fac1 = apply_a2_dag(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac2 = apply_a2_dag(K1, HO_basis_size)  # a2
        if K2 is None:
            continue
        val += np.conj(C[K2])*C[K]  * fac2 *fac1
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

def gamma_double_creat_12(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):   
        K1, fac1 = apply_a1_dag(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac2 = apply_a2_dag(K1, HO_basis_size)  # a2
        if K2 is None:
            continue
        val += np.conj(C[K2])*C[K]  * fac2 *fac1
    return val

def gamma_double_anhil_2(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):   
        K1, fac1 = apply_a2(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac2 = apply_a2(K1, HO_basis_size)  # a2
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

def gamma_double_anhil_12(C, HO_basis_size):
    dim = C.shape[0]
    val = 0.0 + 0.0j
    for K in range(dim):   
        K1, fac1 = apply_a1(K, HO_basis_size)  # a2
        if K1 is None:
            continue
        K2, fac2 = apply_a2(K1, HO_basis_size)  # a2
        if K2 is None:
            continue
        val += np.conj(C[K2])*C[K]  * fac2 *fac1
    return val
