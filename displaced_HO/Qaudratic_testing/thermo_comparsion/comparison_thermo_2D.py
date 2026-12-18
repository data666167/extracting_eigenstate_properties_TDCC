import numpy as np 
import matplotlib.pyplot as plt
# using the results written 
# compare d^i_j and partition functions between both version of the hamiltonian with H(2,0) and without
# This might help figure out the issue if there is one

beta = np.linspace(1/0.2,1/0.02,15)
# breakpoint()
exact_dij_2D_no_h2 = np.load('exact_dij_2D_no_h2.npy')
exact_partition_2D_no_h2 = np.load('exact_partition_2D_no_h2.npy')
th_dij_2D_no_h2 = np.load('th_dij_2D_no_h2.npy').reshape(len(beta),4)
th_t_0_t_2D_no_h2 = np.exp(np.load('th_t_0_t_2D_no_h2.npy'))

exact_dij_2D = np.load('exact_dij_2D.npy')
exact_partition_2D = np.load('exact_partition_2D.npy')
th_dij_2D = np.load('th_dij_2D.npy').reshape(len(beta),4)
th_t_0_t_2D = np.exp(np.load('th_t_0_t_2D.npy'))


plt.plot(beta,th_t_0_t_2D,label='TFCC')
plt.plot(beta,exact_partition_2D,':',label='ED')
plt.plot(beta,th_t_0_t_2D_no_h2,label='TFCC no H2')
plt.plot(beta,exact_partition_2D_no_h2,':',label='ED no H2')
plt.xlabel('beta')
plt.ylabel('partition function')
plt.legend()
plt.show()

plt.plot(beta,th_dij_2D,'r',label='TFCC')
plt.plot(beta,exact_dij_2D,'rx',label='ED')
plt.plot(beta,th_dij_2D_no_h2,'b',label='TFCC no H2')
plt.plot(beta,exact_dij_2D_no_h2,'bx',label='ED no H2')
plt.xlabel('beta')
plt.ylabel('partition function')
plt.legend()
plt.show()

breakpoint()
