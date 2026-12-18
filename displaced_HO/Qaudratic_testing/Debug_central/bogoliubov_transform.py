import numpy as np
import diagonalization as diag
import dense_ops_2d_fast as dpf

hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 1
hamiltonian_TH[(1,0)] = 0*np.array([.01,.02])  
hamiltonian_TH[(1,1)] = np.array([[.2,0.05],
                                [0.05,.1]],dtype=complex)            
hamiltonian_TH[(2,0)] = 0.5*np.array([[.01, .006],
                                [.006, .02]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()

basis_size_per_mode = 50
E_vals, E_vecs = diag.exact_diagonalization_2_mode(hamiltonian_TH,basis_size_per_mode)


H_BG = np.block([[hamiltonian_TH[(1,1)],2*hamiltonian_TH[(0,2)]],[2*hamiltonian_TH[(0,2)],hamiltonian_TH[(1,1)]]])

sigma_vector = np.ones(2*hamiltonian_TH[(1,0)].shape[0])
sigma_vector[hamiltonian_TH[(1,0)].shape[0]:] *= -1
sigma= np.diag(sigma_vector)

bg_mat = sigma@H_BG
vals,vecs= np.linalg.eig(bg_mat)

N = hamiltonian_TH[(1,0)].shape[0]
sigma = np.diag(np.r_[np.ones(N), -np.ones(N)])

eps = vals.real
pos = eps > 0
eps_pos = eps[pos]
vecs_pos = vecs[:, pos].copy()   # shape (2N, N)

# σ-normalize each eigenvector
for k in range(vecs_pos.shape[1]):
    phi = vecs_pos[:, k]
    norm = phi.conj().T @ (sigma @ phi)
    vecs_pos[:, k] /= np.sqrt(norm)

U = vecs_pos[:N, :]      # (N, N)
V = vecs_pos[N:, :]      # (N, N)

E0 = hamiltonian_TH[(0,0)] + -0.5*(np.trace(hamiltonian_TH[(1,1)]).real - np.sum(eps_pos))

maps = dpf.precompute_maps(basis_size_per_mode)
d_0 = np.block([[dpf.gamma_11_vec(E_vecs[:,7],maps),dpf.gamma_12_vec(E_vecs[:,7],maps)],[dpf.gamma_12_vec(E_vecs[:,7],maps),dpf.gamma_22_vec(E_vecs[:,7],maps)]])
d1 = [dpf.gamma_creat_1_vec(E_vecs[:,7], maps),dpf.gamma_creat_2_vec(E_vecs[:,7], maps)]


d2 = np.block([[dpf.gamma_double_creat_1_vec(E_vecs[:,7], maps),dpf.gamma_double_creat_12_vec(E_vecs[:,7], maps)],[dpf.gamma_double_creat_12_vec(E_vecs[:,7], maps),dpf.gamma_double_creat_2_vec(E_vecs[:,7], maps)]])

N = np.zeros((2,2))
N[1,1] = 2
N[0,0] = 1
d1_1_bg = U@N@U.T + V@(np.eye(2)+N)@V.T 
d2_bg = U@(np.eye(2)+N)@V.T + V@N@U.T
# N[0,0] = 1
# first eigenstate number operator 

# Thermo density matrix
# occupation number

beta = 0.0001
Z = np.exp(-E0*beta)/np.prod(1-np.exp(-eps_pos*beta))
n_i = np.diag((np.exp(eps_pos*beta)-1)**-1)

d1_1_bg_th = U@n_i@U.T + V@(np.eye(2)+n_i)@V.T 
d2_bg_th = U@(np.eye(2)+n_i)@V.T + V@n_i@U.T

weights = np.exp(-E_vals * beta)
partition_ed = np.sum(weights)
anhil_gam11 = np.sum(weights*np.array([dpf.gamma_double_anhil_1_vec(E_vecs[:,k], maps) for k in range(len(E_vals))]))
anhil_gam22 = np.sum(weights*np.array([dpf.gamma_double_anhil_2_vec(E_vecs[:,k], maps) for k in range(len(E_vals))]))
anhil_gam12 = np.sum(weights*np.array([dpf.gamma_double_anhil_12_vec(E_vecs[:,k], maps) for k in range(len(E_vals))]))


d_2_ed=np.array([[anhil_gam11,anhil_gam12],[anhil_gam12,anhil_gam22]])/partition_ed

breakpoint()
# the elements of the based the order of eigenvalues from bogoliubov diagonalization
beta = np.linspace(5,8,15)
partition_t = []
density_mat_t = []
exact_d_i_t = []
exact_di_t = []
exact_d_ij_t = []
exact_dij_t = []
U_ex =[]
for i in beta:
    weights = np.exp(-E_vals * i)
    partition = np.sum(weights)

    # if vecs has eigenvectors as columns: (dim, nstates)
    gam11 = np.array([dpf.gamma_11_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    gam22 = np.array([dpf.gamma_22_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    gam12 = np.array([dpf.gamma_12_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])

    create_gam11 = np.array([dpf.gamma_double_creat_1_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    create_gam22 = np.array([dpf.gamma_double_creat_2_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    create_gam12 = np.array([dpf.gamma_double_creat_12_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])

    create_gam1 = np.array([dpf.gamma_creat_1_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    create_gam2 = np.array([dpf.gamma_creat_2_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])

    anhil_gam1 = np.array([dpf.gamma_anhil_1_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    anhil_gam2 = np.array([dpf.gamma_anhil_2_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])

    anhil_gam11 = np.array([dpf.gamma_double_anhil_1_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    anhil_gam22 = np.array([dpf.gamma_double_anhil_2_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])
    anhil_gam12 = np.array([dpf.gamma_double_anhil_12_vec(E_vecs[:,k], maps) for k in range(len(E_vals))])

    fast_di_j_t = np.zeros((2, 2), dtype=complex)
    fast_di_j_t[0,0] = np.sum(weights * gam11.real)
    fast_di_j_t[1,1] = np.sum(weights * gam22.real)
    fast_di_j_t[0,1] = fast_di_j_t[1,0] = np.sum(weights * gam12.real)

    fast_dij_t = np.zeros((2, 2), dtype=complex)
    fast_dij_t[0,0] = np.sum(weights * create_gam11.real)
    fast_dij_t[1,1] = np.sum(weights * create_gam22.real)
    fast_dij_t[0,1] = fast_dij_t[1,0] = np.sum(weights * create_gam12.real)

    fast_d_ij_t = np.zeros((2, 2), dtype=complex)
    fast_d_ij_t[0,0] = np.sum(weights * anhil_gam11.real)
    fast_d_ij_t[1,1] = np.sum(weights * anhil_gam22.real)
    fast_d_ij_t[0,1] = fast_d_ij_t[1,0] = np.sum(weights * anhil_gam12.real)

    fast_di_j_t /= partition
    fast_dij_t /= partition
    fast_d_ij_t /= partition
    fast_d_i = np.array([np.sum(weights*anhil_gam1),np.sum(weights*anhil_gam2)])/partition
    fast_di = np.array([np.sum(weights*create_gam1),np.sum(weights*create_gam2)])/partition
    
    partition_t.append(partition)
    density_mat_t.append(fast_di_j_t)
    exact_dij_t.append(fast_dij_t)

Z = []
dmat = []
d2mat = []
for i in beta:
    Z.append(np.exp(-E0*i)/np.prod(1-np.exp(-eps_pos*i))) # bug incompatible shaps eps_pos and beta 
    n_i = np.diag((np.exp(eps_pos*i)-1)**-1)
    dmat.append(U@n_i@U.T + V@(np.eye(2)+n_i)@V.T)
    d2mat.append(U@(np.eye(2)+n_i)@V.T + V@n_i@U.T)

print('di_j error abs',np.abs(np.array(dmat)-np.array(density_mat_t)))
print('d_ij error abs',np.abs(np.array(d2mat)-np.array(exact_dij_t)))
print('Z error abs',np.abs(np.array(Z)-np.array(partition_t)))
# Z = np.exp(-E0*beta)/np.prod(1-np.exp(-eps_pos*beta)) # bug incompatible shaps eps_pos and beta 

# dmat = [U@n_i[i]@U.T + V@(np.eye(2)+n_i[i])@V.T  for i in range(15)]

breakpoint()