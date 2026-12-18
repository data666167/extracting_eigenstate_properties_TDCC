import numpy as np 
import revised_funcs as rfd
import diagonalization as diag
import matplotlib.pyplot as plt
import dense_ops_2d_fast as dpf

hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 0.01
hamiltonian_TH[(1,0)] = np.array([.01,.02])  
hamiltonian_TH[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)            
hamiltonian_TH[(2,0)] = 0.5*np.array([[.01, .008],
                                [.008, .02]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()

beta = np.linspace(5,8,15)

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

hamiltonian_TH ={}
hamiltonian_TH[(0,0)] = 0.01
hamiltonian_TH[(1,0)] = np.array([.01,.02])  
hamiltonian_TH[(1,1)] = np.array([[.3,0.05],
                                [0.05,.2]],dtype=complex)            
hamiltonian_TH[(2,0)] = np.array([[.01, .008],
                                [.008, .02]],
                                dtype=complex)
hamiltonian_TH[(0,1)] = hamiltonian_TH[(1,0)].conj().copy()  
hamiltonian_TH[(0,2)] = hamiltonian_TH[(2,0)].conj().copy()


dense_dict = {(0,0):partition_t[0],(1,0):exact_di_t[0],(0,1):exact_d_i_t[0],(1,1):density_mat_t[0],(2,0):exact_dij_t[0],(0,2):exact_d_ij_t[0]}
solved_t,th_internal_energy,t_0_t,t_i_t,t_ij_t,coeffs = rfd.thermal_solver_non_DHO(hamiltonian_TH,time_range=beta,ref_temp=1/10,init_d=dense_dict)
# we now check the flipped beta
flip_dense_dict = {(0,0):partition_t[-1],(1,0):exact_di_t[-1],(0,1):exact_d_i_t[-1],(1,1):density_mat_t[-1],(2,0):exact_dij_t[-1],(0,2):exact_d_ij_t[-1]}
flip_solved_t,flip_internal_energy,flip_t_0_t,flip_t_i_t,flip_t_ij_t,coeffs = rfd.thermal_solver_non_DHO(hamiltonian_TH,time_range=np.flip(beta),ref_temp=1/10,init_d=flip_dense_dict)

flip_solved_t= np.flip(flip_solved_t)
flip_internal_energy= np.flip(flip_internal_energy)
flip_t_0_t= np.flip(flip_t_0_t)
flip_t_i_t= np.flip(flip_t_i_t,axis=0)
flip_t_ij_t= np.flip(flip_t_ij_t,axis=0)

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


flip_tf_z = np.exp(flip_t_0_t)
flip_tf_d1 = []
flip_tf_d_1 = []
flip_tf_d1_1 = []
flip_tf_d2 = []
flip_tf_d_2 = []

for idx,t_t in enumerate(solved_t):
    t_i_a = flip_t_i_t[idx][:2]
    t_i_b = flip_t_i_t[idx][2:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = flip_t_ij_t[idx][:2,:2]
    t_ij_bb = flip_t_ij_t[idx][2:,2:]
    t_ij_ab = flip_t_ij_t[idx][:2,2:]
    t_ij_ba = flip_t_ij_t[idx][2:,:2]
    
    flip_tf_d1.append(t_i_b*sinh)
    flip_tf_d_1.append(t_i_a*cosh)
    flip_tf_d1_1.append(sinhcosh*(t_ij_ba+t_i_ba)+sinhsinh_dij)
    flip_tf_d2.append(sinhsinh*(t_ij_bb+t_i_bb))
    flip_tf_d_2.append(coshcosh*(t_ij_aa+t_i_aa))
    
flip_tf_d1 = np.array(flip_tf_d1)
flip_tf_d_1 = np.array(flip_tf_d_1)
flip_tf_d1_1 = np.array(flip_tf_d1_1)
flip_tf_d2 = np.array(flip_tf_d2)
flip_tf_d_2 = np.array(flip_tf_d_2)



print('_______________________________')
print(np.abs(tf_z-partition_t)/np.abs(partition_t))
print(np.abs(th_internal_energy-U_ex))
print(np.abs(tf_d1 - exact_di_t))
print(np.abs(tf_d2 - exact_dij_t))
print(np.abs(tf_d1_1 - density_mat_t))
print('_______________________________')
print(np.abs(partition_t-flip_tf_z)/np.abs(partition_t))
print(np.abs(U_ex-flip_internal_energy))
print(np.abs(flip_tf_d1-exact_di_t))
print(np.abs(flip_tf_d2-exact_dij_t))
print(np.abs(flip_tf_d1_1-density_mat_t))
print('_______________________________')

plt.plot(beta,tf_z,label= 'Forward TH')
plt.plot(beta,flip_tf_z,label= 'Backward TH')
plt.plot(beta,partition_t,':',label='Exact')
plt.xlabel('beta')
plt.legend()
plt.title('partition_function')
plt.show()

plt.plot(beta,th_internal_energy,label= 'Forward TH')
plt.plot(beta,flip_internal_energy,label= 'Backward TH')
plt.plot(beta,U_ex,':',label='Exact')
plt.xlabel('beta')
plt.legend()
plt.title('internal_energy')
plt.show()

plt.plot(beta,np.log10(np.abs(th_internal_energy-U_ex)),label= 'Forward TH')
plt.plot(beta,np.log10(np.abs(U_ex-flip_internal_energy)),label= 'Backward TH')
plt.xlabel('beta')
plt.ylabel('log error')
plt.legend()
plt.title('internal_energy error')
plt.show()

exact_diag = density_mat_t.diagonal(axis1=1, axis2=2)
tf_forward = tf_d1_1.diagonal(axis1=1, axis2=2)
tf_backward = flip_tf_d1_1.diagonal(axis1=1, axis2=2)

plt.plot(beta,np.log10(np.abs(tf_forward-exact_diag)),label= 'Forward TH')
plt.plot(beta,np.log10(np.abs(tf_backward-exact_diag)),label= 'Backward TH')
plt.xlabel('beta')
plt.ylabel('log error')
plt.legend()
plt.title('diagonal element error')
plt.show()


plt.plot(beta,np.log10(np.abs(tf_z-partition_t)),label= 'Forward TH')
plt.plot(beta,np.log10(np.abs(flip_tf_z-partition_t)),label= 'Backward TH')
plt.xlabel('beta')
plt.ylabel('log error')
plt.legend()
plt.title('partition error')
plt.show()

plt.plot(beta,exact_diag)
plt.show()

breakpoint()