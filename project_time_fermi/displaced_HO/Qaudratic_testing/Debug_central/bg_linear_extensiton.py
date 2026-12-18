import numpy as np
import diagonalization as diag
import dense_ops_2d_fast as dpf
import revised_funcs as rfd

hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 0.01
hamiltonian_TH[(1,0)] = np.array([.01,.04,0.02])  
hamiltonian_TH[(1,1)] = np.array([[.3,0.05,0.005],
                                  [0.05,.2,0.04],
                                  [0.005,0.04,.1]],dtype=complex)            
hamiltonian_TH[(2,0)] = 0.5*np.array([[.023, .006,0.004],
                                      [.006, .01, 0.005],
                                      [0.004, 0.005,0.04]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()

#linear disp 
M = hamiltonian_TH[(1,1)] + hamiltonian_TH[(2,0)]+ hamiltonian_TH[(2,0)] 
alpha = -np.linalg.solve(M, hamiltonian_TH[(1,0)])  
cprime = alpha@hamiltonian_TH[(1,0)] + alpha@hamiltonian_TH[(1,0)] + alpha@hamiltonian_TH[(1,1)]@alpha + (alpha@hamiltonian_TH[(0,2)]@alpha) + (alpha@hamiltonian_TH[(2,0)]@alpha)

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
beta = np.linspace(5,8,15)
Z = []
dmat = []
d2mat = []
U_alt = []
aa = np.outer(alpha,alpha)
for i in beta:
    Z.append(np.exp(-E0*i)/np.prod(1-np.exp(-eps_pos*i)))     
    n_i = np.diag((np.exp(eps_pos*i)-1)**-1)
    U_alt.append(np.sum(eps_pos*((np.exp(i*eps_pos)-1)**-1)) + E0)
    dmat.append(U@n_i@U.T + V@(np.eye(3)+n_i)@V.T + aa)
    d2mat.append(U@(np.eye(3)+n_i)@V.T + V@n_i@U.T + aa)

Z = np.array(Z)
dmat = np.array(dmat)
d2mat = np.array(d2mat)

# compare to thermofield theory in the same range
hamiltonian_thermo ={}
hamiltonian_thermo[(0,0)] = 0.01
hamiltonian_thermo[(1,0)] = np.array([.01,.04,0.02])  
hamiltonian_thermo[(1,1)] = np.array([[.3,0.05,0.005],
                                  [0.05,.2,0.04],
                                  [0.005,0.04,.1]],dtype=complex)            
hamiltonian_thermo[(2,0)] = np.array([[.023, .006,0.004],
                                      [.006, .01, 0.005],
                                      [0.004, 0.005,0.04]],
                                dtype=complex)
hamiltonian_thermo[(0,1)] = hamiltonian_thermo[(1,0)].conj().copy()  
hamiltonian_thermo[(0,2)] = hamiltonian_thermo[(2,0)].conj().copy()

dense_dict = {(0,0):Z[0],(1,0):alpha,(0,1):alpha,(1,1):dmat[0],(2,0):d2mat[0],(0,2):d2mat[0]}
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
    t_i_a = t_i_t[idx][:3]
    t_i_b = t_i_t[idx][3:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = t_ij_t[idx][:3,:3]
    t_ij_bb = t_ij_t[idx][3:,3:]
    t_ij_ab = t_ij_t[idx][:3,3:]
    t_ij_ba = t_ij_t[idx][3:,:3]
    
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

print('ERROR of BG diagonal hamiltonian thermofield results')
print('di_j error abs',np.abs(tf_d1_1-dmat))
print('d_ij error abs',np.abs(tf_d2-d2mat))
print('Z error abs',np.abs(tf_z-Z))
print('internal energy',np.abs(np.array(th_internal_energy)-np.array(U_alt)))


breakpoint()