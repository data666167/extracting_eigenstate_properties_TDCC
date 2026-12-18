import numpy as np
import dense_ops as dp
hamiltonian = {}

    
hamiltonian[(0,0)] = 1
hamiltonian[(1,0)] = np.array([.8,.2])  
hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

evals = np.load('H2_evals.npy')      # shape (50,)
evecs = np.load('H2_evecs.npy')      # shape (50, 50)

# evals = np.load('H2_no_doubles_evals.npy')      # shape (50,)
# evecs = np.load('H2_no_doubles_evecs.npy')      # shape (50, 50) 


# breakpoint()



di_j = np.array([[dp.gamma_11(d,50),dp.gamma_12(d,50)],
                 [dp.gamma_12(d,50),dp.gamma_22(d,50)]])

# di_j = np.array([[0.60679757, 0.01357778],
#        [0.01354986, 0.00386361]])
# di_j = di_j.T
# di_j *= 0.5

d_i = np.array([dp.gamma_anhil_1(d,50),dp.gamma_anhil_2(d,50)])
di = np.array([dp.gamma_creat_1(d,50),dp.gamma_creat_2(d,50)])

dij = 0.5*np.array([[dp.gamma_double_creat_1(d,50),dp.gamma_double_creat_12(d,50)],
                 [dp.gamma_double_creat_12(d,50),dp.gamma_double_creat_2(d,50)]])

d_ij = 0.5*np.array([[dp.gamma_double_anhil_1(d,50),dp.gamma_double_anhil_12(d,50)],
                 [dp.gamma_double_anhil_12(d,50),dp.gamma_double_anhil_2(d,50)]])

E = [hamiltonian[(0,0)] 
       + np.sum(d_ij*hamiltonian[(2,0)])
       + np.sum(dij*hamiltonian[(0,2)])
       + np.sum(di*hamiltonian[(0,1)])
       + np.sum(d_i*hamiltonian[(1,0)]) 
       + np.sum(di_j*hamiltonian[(1,1)])]

intensities = eigvecs[0,:]  
breakpoint()