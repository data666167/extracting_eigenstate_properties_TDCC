import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd
import time as tm
import revised_funcs as rfd

hamiltonian = {}
    
hamiltonian[(0,0)] = 0
hamiltonian[(1,0)] = np.array([0]) #np.array([.8,.2])  
hamiltonian[(1,1)] = np.array([[2]],dtype=complex) #
hamiltonian[(2,0)] = np.array([[0]])
hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()


t = np.arange(0,100000,0.01)
start = tm.time()
t,t_0_t,t_i_t,t_ij_t,hamiltonian_thermo_used,coeffs = rfd.time_solver(hamiltonian,t,ref_temp=1,hi_temp=.01,thermofield=True)
end = tm.time()

eigvals = np.arange(0,20,2)
acl = np.exp(t_0_t)/np.exp(t_0_t)[0]
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
ft = np.fft.fftshift(np.fft.fft(acl))

plt.plot(freq,np.abs(ft))
plt.vlines(eigvals,np.min(np.abs(ft)),np.max(np.abs(ft))*1.1,'r',':')
plt.xlim(0,6)
plt.show()

breakpoint()
exact_density_mats = []
for i in range(0,20):
    exact_density_mats.append([np.array([0]),np.array([[i]]),np.array([[0]])])

err_eigvalue =[]
err_d1 =[]
err_d_1 =[]
err_d1_1 =[]
err_d2 =[]
err_d_2 =[]


for idx, i in enumerate(eigvals[:10]):
    eigs = i
    t_1_eig,t_2_eig,energy_check_ft = rfd.eigenstate_t_amp_extractor(eigs,hamiltonian_thermo_used,t,t_0_t,t_i_t,t_ij_t)
    tf_z,tf_d1,tf_d_1,tf_d1_1,tf_d2,tf_d_2 = rfd.eigenstate_density_mat_comp(t_0_t[0],np.array(t_1_eig),np.array(t_2_eig),coeffs)
    # breakpoint()
    print('****************************************')
    print(f'exact energy: {i}')
    print(f'diff for eigvalue {i}:',np.abs(energy_check_ft-i))
    print(f'diff for d^i eigvalue {i}:',np.max(np.abs(tf_d1-exact_density_mats[idx][0])))
    print(f'diff for d_i eigvalue {i}:',np.max(np.abs(tf_d_1-exact_density_mats[idx][0])))
    print(f'diff for d^i_j eigvalue {i}:',np.max(np.abs(tf_d1_1-exact_density_mats[idx][1])))
    print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d2-exact_density_mats[idx][2])))
    print(f'diff for d^ij eigvalue {i}:',np.max(np.abs(tf_d_2-exact_density_mats[idx][2])))

    err_eigvalue.append(np.abs(energy_check_ft-i))
    err_d1.append(np.max(np.abs(tf_d1-exact_density_mats[idx][0])))
    err_d_1.append(np.max(np.abs(tf_d_1-exact_density_mats[idx][0])))
    err_d1_1.append(np.max(np.abs(tf_d1_1-exact_density_mats[idx][1])))
    err_d2.append(np.max(np.abs(tf_d2-exact_density_mats[idx][2])))
    err_d_2.append(np.max(np.abs(tf_d_2-exact_density_mats[idx][2])))



    # retrieved_d_1.append(tf_d1)
    # retrieved_d1.append(tf_d_1)
    # retrieved_d_2.append(tf_d_2)
    # retrieved_d2.append(tf_d2)
    # retrieved_d1_1.append(tf_d1_1)
    # retrieved_energy.append(energy_check_ft)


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

df.to_csv(f"M12_1D_boson_thermo_{t[-1]}.csv", index=False)

acl = np.exp(t_0_t)/np.exp(t_0_t)[0]
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
ft = np.fft.fftshift(np.fft.fft(acl))

plt.plot(freq,np.abs(ft))
plt.vlines(eigvals,np.min(np.abs(ft)),np.max(np.abs(ft))*1.1,'r',':')
# plt.xlim(0,6)
plt.show()

breakpoint()