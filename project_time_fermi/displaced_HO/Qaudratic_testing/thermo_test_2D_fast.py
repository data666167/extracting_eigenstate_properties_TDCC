import numpy as np
import dense_ops_2D as dp 
import dense_ops_2d_fast as dpf
import diagonalization as diag
import displaced_ho_funcs_f18 as dof
import matplotlib.pyplot as plt

import time as tm

hamiltonian_ED ={}
hamiltonian_ED[(0,0)] = 0.01
hamiltonian_ED[(1,0)] = np.array([.01,.02])  
hamiltonian_ED[(1,1)] = np.array([[.3,0.05],[0.05,.2]],dtype=complex)
                                
hamiltonian_ED[(2,0)] = 0.5*np.array([[.01, .008],[.008, .02]],dtype=complex)

hamiltonian_ED[(0,1)] = hamiltonian_ED[(1,0)].conj().copy()  
hamiltonian_ED[(0,2)] = hamiltonian_ED[(2,0)].conj().copy()

start = tm.time()
basis_size_per_mode = 40
vals, vecs = diag.exact_diagonalization_2_mode(hamiltonian_ED,basis_size_per_mode)
end = tm.time()
print('ED timing:',end-start)

beta = np.linspace(1/0.2,1/0.02,15)
initial_beta = beta[0] 

start = tm.time()
maps = dpf.precompute_maps(basis_size_per_mode)

weights = np.exp(-vals * initial_beta)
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
end = tm.time()

fast_dense_dict = {(0,0):partition,(1,0):fast_di,(0,1):fast_d_i,(1,1):fast_di_j_t,(2,0):fast_dij_t,(0,2):fast_d_ij_t}
print('fast timing:',end-start)

# propagate 
start = tm.time()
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
    
    E = (hamiltonian_ED[(0,0)] 
        + np.sum(fast_dij_t*hamiltonian_ED[(2,0)])
        + np.sum(fast_d_ij_t*hamiltonian_ED[(0,2)])
        + np.sum(fast_d_i*hamiltonian_ED[(0,1)])
        + np.sum(fast_di*hamiltonian_ED[(1,0)]) 
        + np.sum(fast_di_j_t*hamiltonian_ED[(1,1)]))
    
    U_ex.append(E)
    partition_t.append(partition)
    density_mat_t.append(fast_di_j_t)
    exact_d_i_t.append(fast_d_i)
    exact_di_t.append(fast_di)
    exact_d_ij_t.append(fast_d_ij_t)
    exact_dij_t.append(fast_dij_t)
end = tm.time()
print('exact_time_prop:',end-start)

partition_t = np.array(partition_t)
density_mat_t = np.array(density_mat_t)
exact_d_i_t = np.array(exact_d_i_t)
exact_di_t = np.array(exact_di_t)
exact_d_ij_t = np.array(exact_d_ij_t)
exact_dij_t = np.array(exact_dij_t)


breakpoint()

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

t,t_0_t,_,_,dtf,params = dof.solver(hamiltonian_TH,1,0.01,True,True,beta,init_density=fast_dense_dict,ref_temp=1/10)


beta2 = np.concatenate([np.linspace(1/100,1/0.3,15),np.linspace(1/0.2,1/0.02,15)])
t2,t_0_t2,_2,_2,dtf2,params2 = dof.solver_hot(hamiltonian_TH,1,0.01,True,True,beta2,init_density=fast_dense_dict,ref_temp=1/10)

beta3 = np.concatenate([np.array([1/0.2]),np.linspace(1/0.3,1/100,15)])
t3,t_0_t3,_3,_3,dtf3,params3 = dof.solver(hamiltonian_TH,1,0.01,True,True,beta3,init_density=fast_dense_dict,ref_temp=1/10)



plt.plot(beta,np.exp(t_0_t),'rx')
plt.plot(beta,partition_t)
plt.show()

plt.plot(beta,params[-1],'rx')
plt.plot(beta,U_ex)
plt.show()

breakpoint()
t_i_t2 = params2[0]  
t_ij_t2 = params2[1]
sinh2 = params2[3][0]
cosh2 = params2[3][1]
coshcosh2 = np.outer(cosh2,cosh2)
sinhsinh2 = np.outer(sinh2,sinh2)
sinhcosh2 = np.outer(sinh2,cosh2)
sinhsinh_dij2 =  np.diag(np.diag(sinhsinh2))

tf_d12 = []
tf_d_12 = []
tf_d1_12 = []
tf_d22 = []
tf_d_22 = []

for idx,t_t in enumerate(t2):
    t_i_a2 = t_i_t2[idx][:2]
    t_i_b2 = t_i_t2[idx][2:]
 
    t_i_ba2 = np.outer(t_i_b2,t_i_a2)
    t_i_aa2 = np.outer(t_i_a2,t_i_a2)
    t_i_bb2 = np.outer(t_i_b2,t_i_b2)
    
    t_ij_aa2 = t_ij_t2[idx][:2,:2]
    t_ij_bb2 = t_ij_t2[idx][2:,2:]
    t_ij_ab2 = t_ij_t2[idx][:2,2:]
    t_ij_ba2 = t_ij_t2[idx][2:,:2]
    
    tf_d12.append(t_i_b2*sinh2)
    tf_d_12.append(t_i_a2*cosh2)
    tf_d1_12.append(sinhcosh2*(t_ij_ba2+t_i_ba2)+sinhsinh_dij2)
    tf_d22.append(sinhsinh2*(t_ij_bb2+t_i_bb2))
    tf_d_22.append(coshcosh2*(t_ij_aa2+t_i_aa2))
    

tf_d12 = np.array(tf_d12)
tf_d_12 = np.array(tf_d_12)
tf_d22 = np.array(tf_d22)
tf_d_22 = np.array(tf_d_22)
tf_d1_12 = np.array(tf_d1_12)


t_i_t3 = params3[0]  
t_ij_t3 = params3[1]
sinh3 = params3[3][0]
cosh3 = params3[3][1]
coshcosh3 = np.outer(cosh2,cosh2)
sinhsinh3 = np.outer(sinh2,sinh2)
sinhcosh3 = np.outer(sinh2,cosh2)
sinhsinh_dij3 =  np.diag(np.diag(sinhsinh2))

tf_d13 = []
tf_d_13 = []
tf_d1_13 = []
tf_d23 = []
tf_d_23 = []

for idx,t_t in enumerate(t3):
    t_i_a3 = t_i_t3[idx][:2]
    t_i_b3 = t_i_t3[idx][2:]
 
    t_i_ba3 = np.outer(t_i_b3,t_i_a3)
    t_i_aa3 = np.outer(t_i_a3,t_i_a3)
    t_i_bb3 = np.outer(t_i_b3,t_i_b3)
    
    t_ij_aa3 = t_ij_t3[idx][:2,:2]
    t_ij_bb3 = t_ij_t3[idx][2:,2:]
    t_ij_ab3 = t_ij_t3[idx][:2,2:]
    t_ij_ba3 = t_ij_t3[idx][2:,:2]
    
    tf_d13.append(t_i_b3*sinh3)
    tf_d_13.append(t_i_a3*cosh3)
    tf_d1_13.append(sinhcosh3*(t_ij_ba3+t_i_ba3)+sinhsinh_dij3)
    tf_d23.append(sinhsinh3*(t_ij_bb3+t_i_bb3))
    tf_d_23.append(coshcosh3*(t_ij_aa3+t_i_aa3))
    
tf_d13 = np.array(tf_d13)
tf_d_13 = np.array(tf_d_13)
tf_d23 = np.array(tf_d23)
tf_d_23 = np.array(tf_d_23)
tf_d1_13 = np.array(tf_d1_13)


t_i_t = params[0]  
t_ij_t = params[1]
sinh = params[3][0]
cosh = params[3][1]
coshcosh = np.outer(cosh,cosh)
sinhsinh = np.outer(sinh,sinh)
sinhcosh = np.outer(sinh,cosh)
sinhsinh_dij =  np.diag(np.diag(sinhsinh))

tf_d1 = []
tf_d_1 = []
tf_d1_1 = []
tf_d2 = []
tf_d_2 = []

for idx,t_t in enumerate(t):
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
tf_d2 = np.array(tf_d2)
tf_d_2 = np.array(tf_d_2)
tf_d1_1 = np.array(tf_d1_1)


print(np.average(np.abs(np.exp(t_0_t)-partition_t)))
print(np.average(np.abs(density_mat_t - tf_d1_1)))
print(np.average(np.abs(exact_d_i_t   - tf_d_1)))
print(np.average(np.abs(exact_di_t    - tf_d1)))
print(np.average(np.abs(exact_d_ij_t  - tf_d_2)))
print(np.average(np.abs(exact_dij_t   - tf_d2)))

# print(np.abs(np.exp(t_0_t2[-15:])-partition_t))
# print(np.abs(density_mat_t - tf_d1_12))
# print(np.abs(exact_d_i_t   - tf_d_12))
# print(np.abs(exact_di_t    - tf_d12))
# print(np.abs(exact_d_ij_t  - tf_d_22))
# print(np.abs(exact_dij_t   - tf_d22))


plt.plot(beta,partition_t)
plt.plot(beta2,np.exp(t_0_t2),'r')
plt.plot(beta,np.exp(t_0_t),':')
plt.xlim(5,50)
plt.ylim(0,2)
plt.show()

breakpoint()