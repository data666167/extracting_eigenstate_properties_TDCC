import numpy as np
import diagonalization as diag
import dense_ops_2d_fast as dpf
import revised_funcs as rfd

hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 0.01
hamiltonian_TH[(1,0)] = np.array([.01,.04])  
hamiltonian_TH[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)            
hamiltonian_TH[(2,0)] = 0.5*np.array([[.01, .006],
                                [.006, .02]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()

basis_size_per_mode = 40
E_vals, E_vecs = diag.exact_diagonalization_2_mode(hamiltonian_TH,basis_size_per_mode)

#linear disp 
M = hamiltonian_TH[(1,1)] + hamiltonian_TH[(2,0)]+ hamiltonian_TH[(2,0)] 
alpha = -np.linalg.solve(M, hamiltonian_TH[(1,0)])  
cprime = alpha@hamiltonian_TH[(1,0)] + alpha@hamiltonian_TH[(1,0)] + alpha@hamiltonian_TH[(1,1)]@alpha + (alpha@hamiltonian_TH[(0,2)]@alpha) + (alpha@hamiltonian_TH[(2,0)]@alpha)

breakpoint()
# bg part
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

E0 = cprime + hamiltonian_TH[(0,0)] -0.5*(np.trace(hamiltonian_TH[(1,1)]).real - np.sum(eps_pos))


breakpoint()
# comparison
maps = dpf.precompute_maps(basis_size_per_mode)
d_0 = np.block([[dpf.gamma_11_vec(E_vecs[:,9],maps),dpf.gamma_12_vec(E_vecs[:,9],maps)],[dpf.gamma_12_vec(E_vecs[:,9],maps),dpf.gamma_22_vec(E_vecs[:,9],maps)]])
d1 = [dpf.gamma_creat_1_vec(E_vecs[:,9], maps),dpf.gamma_creat_2_vec(E_vecs[:,9], maps)]
d2 = np.block([[dpf.gamma_double_creat_1_vec(E_vecs[:,9], maps),dpf.gamma_double_creat_12_vec(E_vecs[:,9], maps)],[dpf.gamma_double_creat_12_vec(E_vecs[:,9], maps),dpf.gamma_double_creat_2_vec(E_vecs[:,9], maps)]])
breakpoint()
N = np.zeros((2,2))
N[1,1] = 1
N[0,0] = 2
d1_1_bg = U@N@U.T + V@(np.eye(2)+N)@V.T + np.outer(alpha,alpha)
d2_bg = U@(np.eye(2)+N)@V.T + V@N@U.T + np.outer(alpha,alpha)
d1_bg = alpha
# the ninth lowest eigenstate density matrix matches

breakpoint()
# Checking Z and density matrices 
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
    
    E = (hamiltonian_TH[(0,0)] 
        + np.sum(fast_dij_t*hamiltonian_TH[(2,0)])
        + np.sum(fast_d_ij_t*hamiltonian_TH[(0,2)])
        + np.sum(fast_d_i*hamiltonian_TH[(0,1)])
        + np.sum(fast_di*hamiltonian_TH[(1,0)]) 
        + np.sum(fast_di_j_t*hamiltonian_TH[(1,1)]))
    
    U_ex.append(E)
    partition_t.append(partition)
    density_mat_t.append(fast_di_j_t)
    exact_dij_t.append(fast_dij_t)
    exact_d_ij_t.append(fast_d_ij_t)
    exact_di_t.append(fast_di)
    exact_d_i_t.append(fast_d_i)

partition_t = np.array(partition_t)
density_mat_t = np.array(density_mat_t)
exact_dij_t = np.array(exact_dij_t)
exact_d_ij_t = np.array(exact_d_ij_t)
exact_di_t = np.array(exact_di_t)
exact_d_i_t = np.array(exact_d_i_t)
 
    
Z = []
dmat = []
d2mat = []
U_alt = []
aa = np.outer(alpha,alpha)
for i in beta:
    Z.append(np.exp(-E0*i)/np.prod(1-np.exp(-eps_pos*i))) 
    
    n_i = np.diag((np.exp(eps_pos*i)-1)**-1)
    U_alt.append(np.sum(eps_pos*((np.exp(i*eps_pos)-1)**-1)) + E0)
    dmat.append(U@n_i@U.T + V@(np.eye(2)+n_i)@V.T + aa)
    d2mat.append(U@(np.eye(2)+n_i)@V.T + V@n_i@U.T + aa)

Z = np.array(Z)
dmat = np.array(dmat)
d2mat = np.array(d2mat)



# compare to thermofield theory in the same range
hamiltonian_thermo ={}
hamiltonian_thermo[(0,0)] = 0.01
hamiltonian_thermo[(1,0)] = np.array([.01,.04])  
hamiltonian_thermo[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)            
hamiltonian_thermo[(2,0)] = np.array([[.01, .006],
                                [.006, .02]],
                                dtype=complex)
hamiltonian_thermo[(0,1)] = hamiltonian_thermo[(1,0)].conj().copy()  
hamiltonian_thermo[(0,2)] = hamiltonian_thermo[(2,0)].conj().copy()

dense_dict = {(0,0):partition_t[0],(1,0):exact_di_t[0],(0,1):exact_d_i_t[0],(1,1):density_mat_t[0],(2,0):exact_dij_t[0],(0,2):exact_d_ij_t[0]}
solved_t,th_internal_energy,t_0_t,t_i_t,t_ij_t,coeffs = rfd.thermal_solver_non_DHO(hamiltonian_thermo,time_range=beta,ref_temp=1/10,init_d=dense_dict)

sinh = coeffs[0]
cosh = coeffs[1]

coshcosh = np.outer(cosh,cosh)
sinhsinh = np.outer(sinh,sinh)
sinhcosh = np.outer(sinh,cosh)
sinhsinh_dij =  np.diag(np.diag(sinhsinh))

tf_z = np.exp(t_0_t)
tf_d1 = []
tf_d_1 = []
tf_d1_1 = []
tf_d2 = []
tf_d_2 = []

for idx,t_t in enumerate(solved_t):
    t_i_a = t_i_t[idx][:2]
    t_i_b = t_i_t[idx][2:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = t_ij_t[idx][:2,:2]
    t_ij_bb = t_ij_t[idx][2:,2:]
    t_ij_ab = t_ij_t[idx][:2,2:]
    t_ij_ba = t_ij_t[idx][2:,:2]
    
    tf_d1.append(t_i_b*sinh)
    tf_d_1.append(t_i_a*cosh)
    tf_d1_1.append(sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij)
    tf_d2.append(sinhsinh*(t_ij_bb+t_i_bb))
    tf_d_2.append(coshcosh*(t_ij_aa+t_i_aa))
    
tf_d1 = np.array(tf_d1)
tf_d_1 = np.array(tf_d_1)
tf_d1_1 = np.array(tf_d1_1)
tf_d2 = np.array(tf_d2)
tf_d_2 = np.array(tf_d_2)

print('ERROR of BG diagonal hamiltonian thermo results to finite ED')
print('di_j error abs',np.abs(dmat-np.array(density_mat_t)))
print('d_ij error abs',np.abs(d2mat-np.array(exact_dij_t)))
print('Z error abs',np.abs(Z-np.array(partition_t)))
print('internal energy',np.abs(np.array(U_alt)-np.array(U_ex)))

print('ERROR of BG diagonal hamiltonian thermofield results')
print('di_j error abs',np.abs(tf_d1_1-dmat))
print('d_ij error abs',np.abs(tf_d2-d2mat))
print('Z error abs',np.abs(tf_z-Z))
print('internal energy',np.abs(np.array(th_internal_energy)-np.array(U_ex)))


breakpoint()