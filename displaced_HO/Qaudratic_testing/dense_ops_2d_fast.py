import numpy as np

def precompute_maps(HO_basis_size):
    N = HO_basis_size
    dim = N * N
    idx = np.arange(dim)
    n1 = idx // N
    n2 = idx % N

    # a1, a1†
    mask_a1   = n1 > 0
    idx_a1    = (n1 - 1) * N + n2
    fac_a1    = np.sqrt(n1)

    mask_a1_d = n1 + 1 < N
    idx_a1_d  = (n1 + 1) * N + n2
    fac_a1_d  = np.sqrt(n1 + 1)

    # a2, a2†
    mask_a2   = n2 > 0
    idx_a2    = n1 * N + (n2 - 1)
    fac_a2    = np.sqrt(n2)

    mask_a2_d = n2 + 1 < N
    idx_a2_d  = n1 * N + (n2 + 1)
    fac_a2_d  = np.sqrt(n2 + 1)

    return {
        "N": N,
        "dim": dim,
        "idx": idx,
        "n1": n1,
        "n2": n2,
        "mask_a1": mask_a1,
        "idx_a1": idx_a1,
        "fac_a1": fac_a1,
        "mask_a1_d": mask_a1_d,
        "idx_a1_d": idx_a1_d,
        "fac_a1_d": fac_a1_d,
        "mask_a2": mask_a2,
        "idx_a2": idx_a2,
        "fac_a2": fac_a2,
        "mask_a2_d": mask_a2_d,
        "idx_a2_d": idx_a2_d,
        "fac_a2_d": fac_a2_d,
    }

def gamma_11_vec(C, maps):
    # <C| a1† a1 |C> = sum_K |C_K|^2 n1(K)
    n1 = maps["n1"]
    return np.sum(np.abs(C)**2 * n1)


def gamma_22_vec(C, maps):
    # <C| a2† a2 |C> = sum_K |C_K|^2 n2(K)
    n2 = maps["n2"]
    return np.sum(np.abs(C)**2 * n2)


def gamma_12_vec(C, maps):
    # <a1† a2> = sum_K C*_ (a1† a2 K) C_K * sqrt(n1(a1† a2 K)) * sqrt(n2(K))
    mask_a2   = maps["mask_a2"]
    idx_a2    = maps["idx_a2"]
    fac_a2    = maps["fac_a2"]
    idx_a1_d  = maps["idx_a1_d"]
    fac_a1_d  = maps["fac_a1_d"]

    # valid K where a2 then a1† are both allowed
    mask = mask_a2 & maps["mask_a1_d"][idx_a2]
    K    = np.where(mask)[0]

    K1   = idx_a2[K]          # after a2
    K2   = idx_a1_d[K1]       # after a1†
    f1   = fac_a2[K]
    f2   = fac_a1_d[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)


def gamma_anhil_1_vec(C, maps):
    mask = maps["mask_a1"]
    K    = np.where(mask)[0]
    K1   = maps["idx_a1"][K]
    f1   = maps["fac_a1"][K]
    return np.sum(np.conj(C[K1]) * C[K] * f1)


def gamma_anhil_2_vec(C, maps):
    mask = maps["mask_a2"]
    K    = np.where(mask)[0]
    K1   = maps["idx_a2"][K]
    f1   = maps["fac_a2"][K]
    return np.sum(np.conj(C[K1]) * C[K] * f1)


def gamma_creat_1_vec(C, maps):
    mask = maps["mask_a1_d"]
    K    = np.where(mask)[0]
    K1   = maps["idx_a1_d"][K]
    f1   = maps["fac_a1_d"][K]
    return np.sum(np.conj(C[K1]) * C[K] * f1)


def gamma_creat_2_vec(C, maps):
    mask = maps["mask_a2_d"]
    K    = np.where(mask)[0]
    K1   = maps["idx_a2_d"][K]
    f1   = maps["fac_a2_d"][K]
    return np.sum(np.conj(C[K1]) * C[K] * f1)


def gamma_double_creat_1_vec(C, maps):
    # ⟨C| a1† a1† a1 a1 |C⟩ implemented as sum_K C*_{K2} C_K f1 f2
    mask_a1_d = maps["mask_a1_d"]
    idx_a1_d  = maps["idx_a1_d"]
    fac_a1_d  = maps["fac_a1_d"]

    dim = maps["dim"]
    # first creation a1†: K -> K1
    K  = np.where(mask_a1_d)[0]
    K1 = idx_a1_d[K]

    # second creation a1†: K1 -> K2, must still be valid and in-bounds
    valid2 = (K1 >= 0) & (K1 < dim) & mask_a1_d[K1]
    K  = K[valid2]
    K1 = K1[valid2]
    K2 = idx_a1_d[K1]

    f1 = fac_a1_d[K]
    f2 = fac_a1_d[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)


def gamma_double_creat_2_vec(C, maps):
    mask_a2_d = maps["mask_a2_d"]
    idx_a2_d  = maps["idx_a2_d"]
    fac_a2_d  = maps["fac_a2_d"]

    dim = maps["dim"]
    K  = np.where(mask_a2_d)[0]
    K1 = idx_a2_d[K]

    valid2 = (K1 >= 0) & (K1 < dim) & mask_a2_d[K1]
    K  = K[valid2]
    K1 = K1[valid2]
    K2 = idx_a2_d[K1]

    f1 = fac_a2_d[K]
    f2 = fac_a2_d[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)


def gamma_double_creat_12_vec(C, maps):
    # a1† then a2†
    mask_a1_d = maps["mask_a1_d"]
    idx_a1_d  = maps["idx_a1_d"]
    fac_a1_d  = maps["fac_a1_d"]

    mask_a2_d = maps["mask_a2_d"]
    idx_a2_d  = maps["idx_a2_d"]
    fac_a2_d  = maps["fac_a2_d"]

    dim = maps["dim"]
    # first a1†: K -> K1
    K  = np.where(mask_a1_d)[0]
    K1 = idx_a1_d[K]

    # second a2†: K1 -> K2, must be valid
    valid2 = (K1 >= 0) & (K1 < dim) & mask_a2_d[K1]
    K  = K[valid2]
    K1 = K1[valid2]
    K2 = idx_a2_d[K1]

    f1 = fac_a1_d[K]
    f2 = fac_a2_d[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)



def gamma_double_anhil_1_vec(C, maps):
    mask_a1 = maps["mask_a1"]
    idx_a1  = maps["idx_a1"]
    fac_a1  = maps["fac_a1"]

    dim = maps["dim"]
    # first a1: K -> K1
    K  = np.where(mask_a1)[0]
    K1 = idx_a1[K]

    # second a1: K1 -> K2, must be valid
    valid2 = (K1 >= 0) & (K1 < dim) & mask_a1[K1]
    K  = K[valid2]
    K1 = K1[valid2]
    K2 = idx_a1[K1]

    f1 = fac_a1[K]
    f2 = fac_a1[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)


def gamma_double_anhil_2_vec(C, maps):
    mask_a2 = maps["mask_a2"]
    idx_a2  = maps["idx_a2"]
    fac_a2  = maps["fac_a2"]

    dim = maps["dim"]
    K  = np.where(mask_a2)[0]
    K1 = idx_a2[K]

    valid2 = (K1 >= 0) & (K1 < dim) & mask_a2[K1]
    K  = K[valid2]
    K1 = K1[valid2]
    K2 = idx_a2[K1]

    f1 = fac_a2[K]
    f2 = fac_a2[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)


def gamma_double_anhil_12_vec(C, maps):
    mask_a1 = maps["mask_a1"]
    idx_a1  = maps["idx_a1"]
    fac_a1  = maps["fac_a1"]

    mask_a2 = maps["mask_a2"]
    idx_a2  = maps["idx_a2"]
    fac_a2  = maps["fac_a2"]

    dim = maps["dim"]
    # first a1: K -> K1
    K  = np.where(mask_a1)[0]
    K1 = idx_a1[K]

    # then a2: K1 -> K2
    valid2 = (K1 >= 0) & (K1 < dim) & mask_a2[K1]
    K  = K[valid2]
    K1 = K1[valid2]
    K2 = idx_a2[K1]

    f1 = fac_a1[K]
    f2 = fac_a2[K1]

    return np.sum(np.conj(C[K2]) * C[K] * f1 * f2)
