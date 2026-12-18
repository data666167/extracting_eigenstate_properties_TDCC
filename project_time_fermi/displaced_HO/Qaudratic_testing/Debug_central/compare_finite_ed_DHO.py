import diagonalization as diag
import dense_ops_2d_fast as dpf
import revised_funcs as rfd
import numpy as np

# For DHO check that results are exact
hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 0.01
hamiltonian_TH[(1,0)] = np.array([.01,.02])  
hamiltonian_TH[(1,1)] = np.array([[.3,0],
                                [0,.2]],dtype=complex)            
hamiltonian_TH[(2,0)] = 0*np.array([[.01, .008],
                                [.008, .02]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()

beta = np.linspace(1,5,15)

basis_size_per_mode = 40
vals, vecs = diag.exact_diagonalization_2_mode(hamiltonian_TH,basis_size_per_mode)
maps = dpf.precompute_maps(basis_size_per_mode)
partition_t = []
density_mat_t = []
exact_d_i_t = []
exact_di_t = []
exact_d_ij_t = []
exact_dij_t = []
U_ex =[]
for i in beta:
    weights = np.exp(-vals * i)
    partition = np.sum(weights)

    # if vecs has eigenvectors as columns: (dim, nstates)
    gam11 = np.array([dpf.gamma_11_vec(vecs[:,k], maps) for k in range(len(vals))])
    gam22 = np.array([dpf.gamma_22_vec(vecs[:,k], maps) for k in range(len(vals))])
    gam12 = np.array([dpf.gamma_12_vec(vecs[:,k], maps) for k in range(len(vals))])

    create_gam11 = np.array([dpf.gamma_double_creat_1_vec(vecs[:,k], maps) for k in range(len(vals))])
    create_gam22 = np.array([dpf.gamma_double_creat_2_vec(vecs[:,k], maps) for k in range(len(vals))])
    create_gam12 = np.array([dpf.gamma_double_creat_12_vec(vecs[:,k], maps) for k in range(len(vals))])

    create_gam1 = np.array([dpf.gamma_creat_1_vec(vecs[:,k], maps) for k in range(len(vals))])
    create_gam2 = np.array([dpf.gamma_creat_2_vec(vecs[:,k], maps) for k in range(len(vals))])

    anhil_gam1 = np.array([dpf.gamma_anhil_1_vec(vecs[:,k], maps) for k in range(len(vals))])
    anhil_gam2 = np.array([dpf.gamma_anhil_2_vec(vecs[:,k], maps) for k in range(len(vals))])

    anhil_gam11 = np.array([dpf.gamma_double_anhil_1_vec(vecs[:,k], maps) for k in range(len(vals))])
    anhil_gam22 = np.array([dpf.gamma_double_anhil_2_vec(vecs[:,k], maps) for k in range(len(vals))])
    anhil_gam12 = np.array([dpf.gamma_double_anhil_12_vec(vecs[:,k], maps) for k in range(len(vals))])

    fast_di_j_t = np.zeros((2, 2), dtype=float)
    fast_di_j_t[0,0] = np.sum(weights * gam11.real)
    fast_di_j_t[1,1] = np.sum(weights * gam22.real)
    fast_di_j_t[0,1] = fast_di_j_t[1,0] = np.sum(weights * gam12.real)

    fast_dij_t = np.zeros((2, 2), dtype=float)
    fast_dij_t[0,0] = np.sum(weights * create_gam11.real)
    fast_dij_t[1,1] = np.sum(weights * create_gam22.real)
    fast_dij_t[0,1] = fast_dij_t[1,0] = np.sum(weights * create_gam12.real)

    fast_d_ij_t = np.zeros((2, 2), dtype=float)
    fast_d_ij_t[0,0] = np.sum(weights * anhil_gam11.real)
    fast_d_ij_t[1,1] = np.sum(weights * anhil_gam22.real)
    fast_d_ij_t[0,1] = fast_d_ij_t[1,0] = np.sum(weights * anhil_gam12.real)

    fast_di_j_t /= partition
    fast_dij_t /= partition
    fast_d_ij_t /= partition
    fast_d_i = np.array([np.sum(weights*anhil_gam1),np.sum(weights*anhil_gam2)])/partition
    fast_di = np.array([np.sum(weights*create_gam1),np.sum(weights*create_gam2)])/partition
    
    E = (hamiltonian_TH[(0,0)] 
        + np.sum(fast_dij_t*hamiltonian_TH[(2,0)])
        + np.sum(fast_d_ij_t*hamiltonian_TH[(0,2)])
        + np.sum(fast_d_i*hamiltonian_TH[(0,1)])
        + np.sum(fast_di*hamiltonian_TH[(1,0)]) 
        + np.sum(fast_di_j_t*hamiltonian_TH[(1,1)]))
    
    U_ex.append(E)
    partition_t.append(partition)
    density_mat_t.append(fast_di_j_t)
    exact_d_i_t.append(fast_d_i)
    exact_di_t.append(fast_di)
    exact_d_ij_t.append(fast_d_ij_t)
    exact_dij_t.append(fast_dij_t)
    
U_ex = np.array(U_ex)
partition_t = np.array(partition_t)
density_mat_t = np.array(density_mat_t)
exact_d_i_t = np.array(exact_d_i_t)
exact_di_t = np.array(exact_di_t)
exact_d_ij_t = np.array(exact_d_ij_t)
exact_dij_t = np.array(exact_dij_t)


beta,partition_function,internal_energy,di_t,dij_t,d_i_j_t = rfd.dho_solutions(hamiltonian_TH,beta=beta)

print(np.abs(partition_t -partition_function))

np.abs(partition_t - partition_function)
np.abs(U_ex-internal_energy)
np.abs(density_mat_t - d_i_j_t)
np.abs(exact_di_t - di_t)
np.abs(exact_d_ij_t - dij_t)

# ED has errors $10^-6$ for when beta 1.8571428571428572 for the DHO 



breakpoint()