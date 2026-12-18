import displaced_ho_funcs_f18 as dof
import revised_funcs as rfd
import matplotlib.pyplot as plt


# import dense_ops_2d_fast as dpf
# import diagonalization as diag
import numpy as np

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

beta = np.linspace(0.001,5,100)


# matches shit 
beta,partition_function,internal_energy,di_t,dij_t,d_i_j_t = rfd.dho_solutions(hamiltonian_TH,beta=beta)
solved_t,th_internal_energy,t_0_t,t_i_t,t_ij_t,coeffs = rfd.thermal_solver(hamiltonian_TH,time_range=beta,ref_temp=1/10)

# we now check the flipped beta
flip_solved_t,flip_internal_energy,flip_t_0_t,flip_t_i_t,flip_t_ij_t,coeffs = rfd.thermal_solver(hamiltonian_TH,time_range=np.flip(beta),ref_temp=1/10)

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

# because the partition function is so large the number of decimal places absolute error is rather 
# large however if we consider the relative error then we keep about 10 digits of precision for the 
# forward integration  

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
print(np.abs(tf_z-partition_function)/np.abs(partition_function))
print(np.abs(th_internal_energy-internal_energy))
print(np.abs(tf_d1 - di_t))
print(np.abs(tf_d2 - dij_t))
print(np.abs(tf_d1_1 - d_i_j_t))
print('_______________________________')
print(np.abs(partition_function-flip_tf_z)/np.abs(partition_function))
print(np.abs(internal_energy-flip_internal_energy))
print(np.abs(flip_tf_d1-di_t))
print(np.abs(flip_tf_d2-dij_t))
print(np.abs(flip_tf_d1_1-d_i_j_t))
print('_______________________________')

d_i_j_t

plt.plot(beta,tf_z,label= 'Forward TH')
plt.plot(beta,flip_tf_z,label= 'Backward TH')
plt.plot(beta,partition_function,':',label='Exact')
plt.xlabel('beta')
plt.legend()
plt.title('partition_function')
plt.show()

plt.plot(beta,th_internal_energy,label= 'Forward TH')
plt.plot(beta,flip_internal_energy,label= 'Backward TH')
plt.plot(beta,internal_energy,':',label='Exact')
plt.xlabel('beta')
plt.legend()
plt.title('internal_energy')
plt.show()

plt.plot(beta,np.log10(np.abs(th_internal_energy-internal_energy)),label= 'Forward TH')
plt.plot(beta,np.log10(np.abs(internal_energy-flip_internal_energy)),label= 'Backward TH')
plt.xlabel('beta')
plt.ylabel('log error')
plt.legend()
plt.title('internal_energy error')
plt.show()

exact_diag = d_i_j_t.diagonal(axis1=1, axis2=2)
tf_forward = tf_d1_1.diagonal(axis1=1, axis2=2)
tf_backward = flip_tf_d1_1.diagonal(axis1=1, axis2=2)

plt.plot(beta,np.log10(np.abs(tf_forward-exact_diag)),label= 'Forward TH')
plt.plot(beta,np.log10(np.abs(tf_backward-exact_diag)),label= 'Backward TH')
plt.xlabel('beta')
plt.ylabel('log error')
plt.legend()
plt.title('diagonal element error')
plt.show()

plt.plot(beta,exact_diag)
plt.show()

breakpoint()