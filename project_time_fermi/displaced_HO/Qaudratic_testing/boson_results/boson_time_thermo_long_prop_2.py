import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd
import time as tm
import revised_funcs as rfd

hamiltonian = {}
    
hamiltonian[(0,0)] = 1
hamiltonian[(1,0)] = np.array([.8,.2])  
hamiltonian[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

hamiltonian_thermo = {}
    
hamiltonian_thermo[(0,0)] = 1
hamiltonian_thermo[(1,0)] = np.array([.8,.2])  
hamiltonian_thermo[(1,1)] = np.array([[1,.05],
                                [.05,2.3]],dtype=complex)
                                
hamiltonian_thermo[(2,0)] = 2*np.array([[.01, .08],
                                [.08, .09]],
                                dtype=complex)

hamiltonian_thermo[(0,1)] = hamiltonian_thermo[(1,0)].conj().copy()  
hamiltonian_thermo[(0,2)] = hamiltonian_thermo[(2,0)].conj().copy()

data = np.loadtxt("thesis_test_ch_1_h2_HO50_T10.0_j27",skiprows=1).T
intesities = data[1,:]
eigvals = data[0,:]
E0,eps_pos,alpha,U,V = rfd.exact_hamiltonian_components(hamiltonian)
N = np.eye(2,2)

bg_freq_calc = [[0,0],[1,0],[2,0],[0,1],[3,0],[1,1],[4,0],[2,1],[0,2],[5,0]]

exact_density_mats = []

for idx,i in enumerate(bg_freq_calc):
    f = E0 + eps_pos[0]*i[0] +  eps_pos[1]*i[1]
    N[0,0] = i[0]
    N[1,1] = i[1]
    d1_bg,d1_1_bg,d2_bg = rfd.exact_density_matrix(N,alpha,U,V)
    e_t2 = hamiltonian[0,0]+np.sum(hamiltonian[(1,0)]*d1_bg+hamiltonian[(0,1)]*d1_bg)+np.sum(d2_bg*hamiltonian[(2,0)]+d2_bg*hamiltonian[(0,2)]+ d1_1_bg*hamiltonian[(1,1)])
    e_t = eigvals[idx]

    exact_density_mats.append([d1_bg,d1_1_bg,d2_bg])
    print('check exact density matrix fist 10 eigenvalue correspondence:',np.abs(f-e_t),np.abs(e_t2-e_t))
print('*********************')

t = np.arange(0,1000000,0.01)
start = tm.time()
F0, F1, F2, F2sq, hamiltonian_dict_used, coeffs = rfd.time_solver_chunk_test(hamiltonian_thermo,t,ref_temp=1,hi_temp=.01,thermofield=True,eigenvalues=eigvals[:10],number_chunks=100)
end = tm.time()
print('time for calculation:',end-start)

retrieved_d_1 = []
retrieved_d1 = []
retrieved_d_2 = []
retrieved_d2 = []
retrieved_d1_1 = []
retrieved_energy =[]

err_eigvalue = []
err_d1 = []
err_d_1 = []
err_d1_1 = []
err_d2 = []
err_d_2 = []

for idx, i in enumerate(eigvals[:10]):
    t_i  = F1[idx] / F0[idx]              # shape (4,)
    t_ij = ((F2[idx] + F2sq[idx]) / F0[idx]) - np.outer(t_i, t_i)
    energy_check_ft = rfd.energy_calc(hamiltonian_dict_used,t_i,t_ij)
    tf_z,tf_d1,tf_d_1,tf_d1_1,tf_d2,tf_d_2 = rfd.eigenstate_density_mat_comp(np.array([0]),t_i,t_ij,coeffs)
    # breakpoint()
    print('****************************************')
    print(f'exact energy: {i}')
    print(f'diff for eigvalue {i}:',np.abs(energy_check_ft-i))
    print(f'diff for d^i eigvalue {i}:',np.max(np.abs(tf_d1-exact_density_mats[idx][0])))
    print('Exact:',exact_density_mats[idx][0], 'test:',tf_d1)
    print(f'diff for d_i eigvalue {i}:',np.max(np.abs(tf_d_1-exact_density_mats[idx][0])))
    print('Exact:',exact_density_mats[idx][0], 'test:',tf_d_1)
    print(f'diff for d^i_j eigvalue {i}:',np.max(np.abs(tf_d1_1-exact_density_mats[idx][1])))
    print('exact:',exact_density_mats[idx][1],'test:',tf_d1_1)
    print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d2-exact_density_mats[idx][2])))
    print('exact:',exact_density_mats[idx][2],'test:',tf_d2)
    print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d_2-exact_density_mats[idx][2])))
    print('exact:',exact_density_mats[idx][2],'test:',tf_d_2)
    
    err_eigvalue.append(np.abs(energy_check_ft-i))
    err_d1.append(np.max(np.abs(tf_d1-exact_density_mats[idx][0])/np.abs(exact_density_mats[idx][0])))
    err_d_1.append(np.max(np.abs(tf_d_1-exact_density_mats[idx][0])/np.abs(exact_density_mats[idx][0])))
    err_d1_1.append(np.max(np.abs(tf_d1_1-exact_density_mats[idx][1])/np.abs(exact_density_mats[idx][1])))
    err_d2.append(np.max(np.abs(tf_d2-exact_density_mats[idx][2])/np.abs(exact_density_mats[idx][2])))
    err_d_2.append(np.max(np.abs(tf_d_2-exact_density_mats[idx][2])/np.abs(exact_density_mats[idx][2])))



    retrieved_d_1.append(tf_d1)
    retrieved_d1.append(tf_d_1)
    retrieved_d_2.append(tf_d_2)
    retrieved_d2.append(tf_d2)
    retrieved_d1_1.append(tf_d1_1)
    retrieved_energy.append(energy_check_ft)


data = {
    'exact_energies':eigvals[:10],
    'err_eigvalue':err_eigvalue,
    'err_d1':err_d1,
    'err_d_1':err_d_1,
    'err_d1_1':err_d1_1,
    'err_d2':err_d2,
    'err_d_2':err_d_2,
}

df = pd.DataFrame(data)

df.to_csv(f"M12_boson_chunk_thermo_{t[-1]}.csv", index=False)

breakpoint()
