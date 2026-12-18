import numpy as np
import dense_ops_1D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18 as dof
import matplotlib.pyplot as plt

h_ED = {}
h_ED[(0,0)] = np.array([1]) 
h_ED[(1,0)] = np.array([0.02])
h_ED[(1,1)] = np.array([[.3]]) 
h_ED[(2,0)] = np.array([[.008]]) 
h_ED[(0,1)] = np.copy(h_ED[(1,0)]) 
h_ED[(0,2)] = np.copy(h_ED[(2,0)])

basis_size_per_mode = 500
vals,vecs  = diag.exact_diagonalization_1_mode(h_ED,basis_size_per_mode)

beta = np.linspace(1/5,1,15) 
initial_beta = beta[0] 

partition_func = np.array([0.0]) 
d_i = np.array([0.0])
di_j = np.array([[0.0]]) 
dij = np.array([[0.0]]) 
di = np.array([0.0]) 
d_ij = np.array([[0.0]])

for idx,val in enumerate(vals):
    vec = vecs[:,idx]
    thermal_weight = np.exp(-val*initial_beta)
    # print(thermal_weight)
    partition_func[0] += thermal_weight
    di_j[0,0] += thermal_weight*dp.gamma_11(vec,basis_size_per_mode).real
    d_i[0] += thermal_weight*dp.gamma_anhil_1(vec,basis_size_per_mode).real
    di[0] += thermal_weight*dp.gamma_creat_1(vec,basis_size_per_mode).real
    dij[0,0] += thermal_weight*dp.gamma_double_creat_1(vec,basis_size_per_mode).real
    d_ij[0,0] += thermal_weight*dp.gamma_double_anhil_1(vec,basis_size_per_mode).real

di /= partition_func
di_j /= partition_func
d_i /= partition_func
dij /= partition_func
d_ij /= partition_func
d0 = partition_func

dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

partition_t = []
density_mat_t = []
exact_d_i_t = []
exact_di_t = []
exact_d_ij_t = []
exact_dij_t = []
for i in beta:
    partition = np.sum(np.exp(-vals*i))
    di_j_t = 0.0
    di_t = 0
    d_i_t = 0
    dij_t = 0
    d_ij_t = 0
    for idx,val in enumerate(vals):
        vec = vecs[:,idx]
        thermal_weight = np.exp(-val*i)
        di_j_t += thermal_weight*dp.gamma_11(vec,basis_size_per_mode).real
        d_i_t += thermal_weight*dp.gamma_anhil_1(vec,basis_size_per_mode).real
        di_t += thermal_weight*dp.gamma_creat_1(vec,basis_size_per_mode).real
        d_ij_t += thermal_weight*dp.gamma_double_anhil_1(vec,basis_size_per_mode).real
        dij_t += thermal_weight*dp.gamma_double_creat_1(vec,basis_size_per_mode).real

    di_j_norm = di_j_t/partition
    d_i_t_norm = d_i_t/partition
    di_t_norm = di_t/partition
    d_ij_t_norm = d_ij_t/partition
    dij_t_norm = dij_t/partition
    
    partition_t.append(partition)
    density_mat_t.append(di_j_norm)
    exact_d_i_t.append(d_i_t_norm)
    exact_di_t.append(di_t_norm)
    exact_d_ij_t.append(d_ij_t_norm)
    exact_dij_t.append(dij_t_norm)

h_th = {}
h_th[(0,0)] = np.array([1]) 
h_th[(1,0)] = np.array([0.02])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[.008]]) 
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

t,t_0_t,_,_,dtf,params = dof.solver(h_th,1,0.01,True,True,beta,init_density=dense_dict,ref_temp=1/10)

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
    t_i_a = t_i_t[idx][:1]
    t_i_b = t_i_t[idx][1:]
 
    t_i_ba = np.outer(t_i_b,t_i_a)
    t_i_aa = np.outer(t_i_a,t_i_a)
    t_i_bb = np.outer(t_i_b,t_i_b)
    
    t_ij_aa = t_ij_t[idx][:1,:1]
    t_ij_bb = t_ij_t[idx][1:,1:]
    t_ij_ab = t_ij_t[idx][:1,1:]
    t_ij_ba = t_ij_t[idx][1:,:1]
    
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

plt.plot(beta,np.exp(t_0_t),label='TFCC')
plt.plot(beta,partition_t,':',label='ED')
plt.xlabel('beta')
plt.legend()
plt.ylabel('partition function')
plt.show()

plt.plot(beta,dtf.flatten(),label = 'TFCC')
plt.plot(beta,density_mat_t,':',label = 'ED')
plt.xlabel('beta')
plt.ylabel('d^i_j element')
plt.legend()
plt.show()

error_density = np.abs(np.array(dtf).flatten() - np.array(density_mat_t))
error_partition = np.abs(np.array(partition_t)-np.exp(t_0_t))

plt.plot(t,np.log10(error_density),label=r'Error $d^i_j$')
plt.plot(t,np.log10(error_partition),label='Error Z')
plt.ylabel('Log error')
plt.xlabel(r'$\beta$')
plt.legend()
plt.show()

breakpoint()
plt.plot(t,np.log10(np.abs(tf_d_1.flatten()-np.array(exact_d_i_t))))
plt.plot(t,np.log10(np.abs(tf_d1.flatten()-np.array(exact_di_t))))
plt.show()

plt.plot(t,np.log10(np.abs(tf_d_2.flatten()-np.array(exact_d_ij_t))),label=r'error $d_{ij}$')
plt.plot(t,np.log10(np.abs(tf_d2.flatten()-np.array(exact_dij_t))),label=r'error $d^{ij}$')
plt.ylabel('Log error')
plt.xlabel(r'$\beta$')
plt.title(r'Log error of $d^2$ and $d_2$')
plt.legend()
plt.show()


breakpoint()