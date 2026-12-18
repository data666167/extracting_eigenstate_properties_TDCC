import numpy as np
import dense_ops_1D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18_d_prop as dof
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

breakpoint()#vecs.T@vecs[0,:]


d_0 = 1
d_i = np.array([0.0])
di_j = np.array([[0.0]]) 
dij = np.array([[0.0]]) 
di = np.array([0.0]) 
d_ij = np.array([[0.0]])

dense_dict = {(0,0):d_0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

h_th = {}
h_th[(0,0)] = np.array([1]) 
h_th[(1,0)] = np.array([0.02])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[.008]]) 
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

t,t_0_t,_,_,dtf,params = dof.solver(h_th,100,0.01,thermofield=True,time_prop=True,init_density=dense_dict,ref_temp=1/10)

# Retrieve time dependent density matrices  
t_i_t = params[0]
t_ij_t = params[1]
sinh = params[3][0]
cosh = params[3][1]
coshcosh = np.outer(cosh,cosh)
sinhsinh = np.outer(sinh,sinh)
sinhcosh = np.outer(sinh,cosh)
sinhsinh_dij =  np.diag(np.diag(sinhsinh))

tf_d1 = [] # upper 
tf_d_1 = [] # lower
tf_d2 = [] # upper
tf_d_2 = [] #lower
tf_d1_1 = []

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


exact_d1_t = []
exact_d_1_t = []
exact_d2_t = []
exact_d_2_t = []
exact_d1_1_t = []
exact_acl = []
for t_i in t:
    # initial wavefunction
    c_0 = vecs[0,:] # eigenbasis
    # time propagate state for HO basis 
    phases = np.exp(-1j*t_i*vals) # eigenbasis 
    time_propagated_state = c_0*phases # eigenbasis 
    ho_time_propagated_state = vecs@time_propagated_state # ho basis 

    # retrieve density matrix for time propagated state 
    exact_d1 = dp.gamma_creat_1(ho_time_propagated_state,basis_size_per_mode)
    exact_d_1 = dp.gamma_anhil_1(ho_time_propagated_state,basis_size_per_mode)
    exact_d2 = dp.gamma_double_creat_1(ho_time_propagated_state,basis_size_per_mode)
    exact_d_2 = dp.gamma_double_anhil_1(ho_time_propagated_state,basis_size_per_mode)
    exact_d1_1 = dp.gamma_11(ho_time_propagated_state,basis_size_per_mode)
    
    exact_d1_t.append(exact_d1)
    exact_d_1_t.append(exact_d_1)
    exact_d2_t.append(exact_d2)
    exact_d_2_t.append(exact_d_2)
    exact_d1_1_t.append(exact_d1_1)
    exact_acl.append(np.sum((c_0**2)*phases))

exact_d1_t = np.array(exact_d1_t)
exact_d_1_t = np.array(exact_d_1_t)
exact_d2_t = np.array(exact_d2_t)
exact_d_2_t = np.array(exact_d_2_t)
exact_d1_1_t = np.array(exact_d1_1_t)
exact_acl = np.array(exact_acl) 

plt.plot(t,exact_acl)
plt.plot(t,np.exp(t_0_t),':')
plt.show()

plt.plot(t,np.log10(np.exp(t_0_t)-exact_acl))
plt.title('log 10 acl error')
plt.show()

q_th = (np.sqrt(2)*tf_d_1.real).flatten()
q_ex = ((0.5**(0.5))*(exact_d1_t+exact_d_1_t))

plt.plot(t,exact_d_1_t.real,":")
plt.plot(t,tf_d_1.real)
plt.plot(t,exact_d_1_t.imag,":")
plt.plot(t,tf_d_1.imag)
plt.show()

plt.plot(t,q_th,label='thermo')
plt.plot(t,q_ex,'r:',label='exact')
plt.legend()
plt.title(r'$\langle Q(t) \rangle$')
plt.xlabel('time')
plt.ylabel('position q')
plt.show()

plt.plot(t,np.log10(np.abs(q_ex-q_th)))
plt.title(r'Log error in $\langle Q(t) \rangle$')
plt.ylabel(r'Log error')
plt.xlabel('time')
plt.show()

plt.plot(t,tf_d2.flatten(),label='thermo')
plt.plot(t,exact_d2_t.flatten(),'r:',label='exact')
plt.title(r'$d^{ij}(t)$')
plt.xlabel('time')
plt.ylabel('amplitude')
plt.legend()
plt.show()

plt.plot(t,tf_d_2.flatten(),label = 'thermo')
plt.plot(t,exact_d_2_t.flatten(),'r:',label='exact')
plt.title(r'$d_{ij}(t)$')
plt.xlabel('time')
plt.ylabel('amplitude')
plt.legend()
plt.show()

plt.plot(t,tf_d1_1.flatten(),label='thermo')
plt.plot(t,exact_d1_1_t.flatten(),'r:',label='exact')
plt.title(r'$d^{i}_{j}(t)$')
plt.xlabel('time')
plt.ylabel('amplitude')
plt.legend()
plt.show()

E_t = h_ED[(0,0)]+ h_ED[(1,0)]*exact_d1_t + (h_ED[(1,1)]*exact_d1_1_t).flatten() + (h_ED[(2,0)]*exact_d2_t).flatten() + h_ED[(0,1)]*exact_d_1_t + (h_ED[(0,2)]*exact_d_2_t).flatten()
E_tf = h_ED[(0,0)]+ (h_ED[(1,0)]*tf_d1).flatten() + (h_ED[(1,1)]*tf_d1_1).flatten() + (h_ED[(2,0)]*tf_d2).flatten() + (h_ED[(0,1)]*tf_d_1).flatten() + (h_ED[(0,2)]*tf_d_2).flatten()

plt.plot(t,E_t,'ED')
plt.plot(t,E_tf,'TF-CCSD')
plt.title('Energy function')
plt.show()

breakpoint()
