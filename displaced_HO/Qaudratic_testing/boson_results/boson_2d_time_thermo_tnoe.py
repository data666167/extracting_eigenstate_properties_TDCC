import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd
import time as tm
import revised_funcs_tnoe as rfd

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
# breakpoint()
times = [10000]
for tf in times:
    t = np.arange(0,tf,0.01)
    # start = tm.time()
    # t,t_0_t,t_i_t,t_ij_t,hamiltonian_thermo_used,coeffs = rfd.time_solver(hamiltonian_thermo,t,ref_temp=1,hi_temp=.01,thermofield=True)
    # end = tm.time()
    # print('time for calculation:',end-start)
    # eigvals = data[0,:]
    # intesities = data[1,:]

    # EXACT acl 
    # phases = np.outer(eigvals, t)
    # signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
    # signal = signal_components.sum(axis=0)
    Z,U_alt,alpha,dmat,d2mat = rfd.general_solution(hamiltonian=hamiltonian,beta=[0.1,1])
    dense_dict = {(0,0):Z[0],(1,0):alpha,(0,1):alpha,(1,1):dmat[0],(2,0):d2mat[0],(0,2):d2mat[0]}
    start = tm.time()
    t_tnoe,tnoe_density_mats = rfd.time_solver_TNOE_non_DHO(hamiltonian_thermo,t,init_d=dense_dict)
    end = tm.time()
    print('time for calculation:',end-start)

    # spec = np.fft.fftshift(np.fft.fft(tnoe_density_mats['acf']))
    # freqs= -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
    # plt.vlines(eigvals,0,2,'r')
    # plt.plot(freqs,np.abs(spec)*0.001)
    # plt.xlim(0,10)
    # plt.show()

    err_d1 = []
    err_d_1 = []
    err_d1_1 = []
    err_d2 = []
    err_d_2 = []
    for idx, i in enumerate(eigvals[:10]):
        tnoe_eig_density_mat = rfd.tnoe_eigenstate_density_mat(t_tnoe,tnoe_density_mats,i)
        print(f'exact energy: {i}')
        print(f'diff for d^i eigvalue {i}:',np.max(np.abs(tnoe_eig_density_mat[(1,0)]-exact_density_mats[idx][0])))
        print(f'diff for d_i eigvalue {i}:',np.max(np.abs(tnoe_eig_density_mat[(0,1)]-exact_density_mats[idx][0])))
        print(f'diff for d^i_j eigvalue {i}:',np.max(np.abs(tnoe_eig_density_mat[(1,1)]-exact_density_mats[idx][1])))
        print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tnoe_eig_density_mat[(2,0)]-exact_density_mats[idx][2])))
        print(f'diff for d_ij eigvalue {i}:',np.max(np.abs(tnoe_eig_density_mat[(0,2)]-exact_density_mats[idx][2])))

        err_d1.append(np.max(np.abs(tnoe_eig_density_mat[(1,0)]-exact_density_mats[idx][0])))
        err_d_1.append(np.max(np.abs(tnoe_eig_density_mat[(0,1)]-exact_density_mats[idx][0])))
        err_d1_1.append(np.max(np.abs(tnoe_eig_density_mat[(1,1)]-exact_density_mats[idx][1])))
        err_d2.append(np.max(np.abs(tnoe_eig_density_mat[(2,0)]-exact_density_mats[idx][2])))
        err_d_2.append(np.max(np.abs(tnoe_eig_density_mat[(0,2)]-exact_density_mats[idx][2])))


    data = {
        'exact_energies':eigvals[:10],
        'err_d1':err_d1,
        'err_d_1':err_d_1,
        'err_d1_1':err_d1_1,
        'err_d2':err_d2,
        'err_d_2':err_d_2,
    }

    df = pd.DataFrame(data)
    df.to_csv(f"Nov20_boson_tnoe_window_{t[-1]}.csv", index=False)

breakpoint()
# opt,guess = sp.peak_detector(t,acl,peak_height_minimum=.00005,energy_threshold_ratio=0.001)

# eigidx = [0,1,2,4]
# exact_eigvals = [eigvals[0],eigvals[1],eigvals[2],eigvals[4]]
# retrieved_d_1 = []
# retrieved_d1 = []
# retrieved_d_2 = []
# retrieved_d2 = []
# retrieved_d1_1 = []
# retrieved_energy =[]

# err_eigvalue = []
# err_d1 = []
# err_d_1 = []
# err_d1_1 = []
# err_d2 = []
# err_d_2 = []

# for idx, i in enumerate(eigvals[:10]):
#     eigs = i
#     t_1_eig,t_2_eig,energy_check_ft = rfd.eigenstate_t_amp_extractor(eigs,hamiltonian_thermo_used,t,t_0_t,t_i_t,t_ij_t)
#     tf_z,tf_d1,tf_d_1,tf_d1_1,tf_d2,tf_d_2 = rfd.eigenstate_density_mat_comp(t_0_t[0],np.array(t_1_eig),np.array(t_2_eig),coeffs)
#     # breakpoint()
#     print('****************************************')
#     print(f'exact energy: {i}')
#     print(f'diff for eigvalue {i}:',np.abs(energy_check_ft-i))
#     print(f'diff for d^i eigvalue {i}:',np.max(np.abs(tf_d1-exact_density_mats[idx][0])))
#     print(f'diff for d_i eigvalue {i}:',np.max(np.abs(tf_d_1-exact_density_mats[idx][0])))
#     print(f'diff for d^i_j eigvalue {i}:',np.max(np.abs(tf_d1_1-exact_density_mats[idx][1])))
#     print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d2-exact_density_mats[idx][2])))
#     print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d_2-exact_density_mats[idx][2])))

#     err_eigvalue.append(np.abs(energy_check_ft-i))
#     err_d1.append(np.max(np.abs(tf_d1-exact_density_mats[idx][0])))
#     err_d_1.append(np.max(np.abs(tf_d_1-exact_density_mats[idx][0])))
#     err_d1_1.append(np.max(np.abs(tf_d1_1-exact_density_mats[idx][1])))
#     err_d2.append(np.max(np.abs(tf_d2-exact_density_mats[idx][2])))
#     err_d_2.append(np.max(np.abs(tf_d_2-exact_density_mats[idx][2])))



#     retrieved_d_1.append(tf_d1)
#     retrieved_d1.append(tf_d_1)
#     retrieved_d_2.append(tf_d_2)
#     retrieved_d2.append(tf_d2)
#     retrieved_d1_1.append(tf_d1_1)
#     retrieved_energy.append(energy_check_ft)


# data = {
#     'exact_energies':eigvals[:10],
#     'err_eigvalue':err_eigvalue,
#     'err_d1':err_d1,
#     'err_d_1':err_d_1,
#     'err_d1_1':err_d1_1,
#     'err_d2':err_d2,
#     'err_d_2':err_d_2,
# }

# df = pd.DataFrame(data)

# df.to_csv(f"M12_boson_thermo_{t[-1]}.csv", index=False)

# acl = np.exp(t_0_t)/np.exp(t_0_t)[0]
# freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
# ft = np.fft.fftshift(np.fft.fft(acl))

# plt.plot(freq,np.abs(ft))
# plt.vlines(eigvals,np.min(np.abs(ft)),np.max(np.abs(ft))*1.1,'r',':')
# # plt.xlim(0,6)
# plt.show()

# breakpoint()