import numpy as np
import dense_ops_1D as dp 
import diagonalization as diag
import displaced_ho_funcs_f18_eig as dof
import matplotlib.pyplot as plt

# we check if the thermal propagation from CCSD matches the prop of CI using the thermofield hamiltonian 
h_ED = {}
h_ED[(0,0)] = np.array([1]) 
h_ED[(1,0)] = np.array([0.02])
h_ED[(1,1)] = np.array([[.3]]) 
h_ED[(2,0)] = np.array([[.008]]) 
h_ED[(0,1)] = np.copy(h_ED[(1,0)]) 
h_ED[(0,2)] = np.copy(h_ED[(2,0)])

basis_size_per_mode = 500
vals,vecs  = diag.exact_diagonalization_1_mode(h_ED,basis_size_per_mode)
breakpoint()
d0 = 1
d_i = np.array([0.0])
di_j = np.array([[0.0]]) 
dij = np.array([[0.0]]) 
di = np.array([0.0]) 
d_ij = np.array([[0.0]])

dense_dict = {(0,0):d0,(1,0):di,(0,1):d_i,(1,1):di_j,(2,0):dij,(0,2):d_ij}

h_th = {}
h_th[(0,0)] = np.array([1]) 
h_th[(1,0)] = np.array([0.02])
h_th[(1,1)] = np.array([[.3]]) 
h_th[(2,0)] = 2*np.array([[.008]])
h_th[(0,1)] = np.copy(h_th[(1,0)]) 
h_th[(0,2)] = np.copy(h_th[(2,0)])

t,t_0_t,_,_,dtf,params = dof.solver(h_th,1000,0.01,thermofield=True,time_prop=True,init_density=dense_dict,ref_temp=1/10)
freq = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),t[1]))
spectra = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))

# plot spectra
plt.plot(freq,np.abs(spectra))
plt.vlines(vals,0,np.max(np.abs(spectra))*1.1,colors='r',linestyles=':')
plt.xlabel('Energy (eV)')
plt.ylabel('$|C(\omega)|^2$ (arb. units)')
plt.xlim(0,4)
plt.show()
breakpoint()

# plot the CI from thermofield theory
params[2][(0,2)] *= .5
params[2][(2,0)] *= .5

vals2,vecs2  = diag.exact_diagonalization_2_mode(params[2],50)
intensites2 = vecs2[0,:]**2
auto_ls = []
for t_t in t:
    auto = np.sum(np.exp(-1j*vals2*t_t)*intensites2)
    auto_ls.append(auto)

plt.plot(t,np.log10(np.abs(np.exp(t_0_t)-np.array(auto_ls))))
plt.xlabel('time (fs)')
plt.ylabel('log10 error of TF-TDCC compareed to TF-CI')
plt.show()

# plot the time propagation of the non-transformed hamiltonian to compare 
intensites = vecs[0,:]**2
auto_1d = []
for t_t in t:
    auto = np.sum(np.exp(-1j*vals*t_t)*intensites)
    auto_1d.append(auto)

plt.plot(t,np.exp(t_0_t))
plt.plot(t,auto_ls)
plt.plot(t,auto_1d)
plt.show()

breakpoint()