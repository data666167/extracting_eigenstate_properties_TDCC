import numpy as np
# import displaced_ho_funcs as dof
import matplotlib.pyplot as plt
import pandas as pd
# import textwrap
import signal_process as sp
import diagonalization as diag
import revised_funcs as rfd
# import pandas as pd

hamiltonian = {}

    
hamiltonian[(0,0)] = np.array([0])
hamiltonian[(1,0)] = np.array([2])  
hamiltonian[(1,1)] = np.array([[2]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[0]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

vals, vecs = diag.exact_diagonalization_1_mode(hamiltonian,200)

t = np.arange(0,10000,0.01)
t,t_0_t,t_i_t,t_ij_t,hamiltonian_used,coeffs = rfd.time_solver(hamiltonian,t)


# intesities = vecs[0,:]**2
# phases = np.outer(vals, t)
# signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
# signal = signal_components.sum(axis=0)

# plt.plot(t,signal,':')
# plt.plot(t,np.exp(t_0_t))
# plt.xlim(0,200)
# plt.show()

# if plot_spectra := True:
#     freq =2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),0.01))
#     fft_acl = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))
#     fft_exact = np.fft.fftshift(np.fft.fft(signal))
#     plt.plot(-freq,np.abs(fft_acl))
#     plt.plot(-freq,np.abs(fft_exact),':')
#     plt.xlim(-1,4)
#     plt.show()

    
eigvals = np.arange(-2,8,2)
t_amps_ccsd = []
for i in eigvals:
    
    integrand_T_0_ex = np.exp(1j*i*t) * np.exp(t_0_t)

    integrand_T_1_ex = (integrand_T_0_ex[:,np.newaxis]*t_i_t)
    integrand_T_1_2_ex = (1/np.sqrt(2))*(integrand_T_0_ex[:,np.newaxis]*(t_i_t**2))
    integrand_T_1_3_ex = (1/np.sqrt(6))*(integrand_T_0_ex[:,np.newaxis]*(t_i_t**3))
    integrand_T_1_4_ex = (1/np.sqrt(24))*(integrand_T_0_ex[:,np.newaxis]*(t_i_t**4))
    integrand_T_1_5_ex = (1/np.sqrt(120))*(integrand_T_0_ex[:,np.newaxis]*(t_i_t**5))
    
    ft_T_0_ex = (np.trapezoid(integrand_T_0_ex,t) + np.trapezoid(np.conj(integrand_T_0_ex),t))
    ft_T_1_ex = (np.trapezoid(integrand_T_1_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_ex),t,axis=0))
    ft_T_1_2_ex = (np.trapezoid(integrand_T_1_2_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_2_ex),t,axis=0))
    ft_T_1_3_ex = (np.trapezoid(integrand_T_1_3_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_3_ex),t,axis=0))
    ft_T_1_4_ex = (np.trapezoid(integrand_T_1_4_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_4_ex),t,axis=0))
    ft_T_1_5_ex = (np.trapezoid(integrand_T_1_5_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_5_ex),t,axis=0))
    
    t_i_ex = ft_T_1_ex/ft_T_0_ex
    t_i_2_ex = ft_T_1_2_ex/ft_T_0_ex
    t_i_3_ex = ft_T_1_3_ex/ft_T_0_ex
    t_i_4_ex = ft_T_1_4_ex/ft_T_0_ex
    t_i_5_ex = ft_T_1_5_ex/ft_T_0_ex

    t_amps = np.zeros(5)
    t_amps[0] = t_i_ex[0]
    t_amps[1] = t_i_2_ex[0]
    t_amps[2] = t_i_3_ex[0]
    t_amps[3] = t_i_4_ex[0]
    t_amps[4] = t_i_5_ex[0]
    # breakpoint()
    t_amps_ccsd.append(t_amps)
t_amps_ccsd = np.array(t_amps_ccsd)

c_amps_exact =[]
for idx,i in enumerate(eigvals):
    c_amps = np.zeros(5)
    c_amps[0] = vecs[idx][1]/vecs[idx][0]
    c_amps[1] = vecs[idx][2]/vecs[idx][0]
    c_amps[2] = vecs[idx][3]/vecs[idx][0]
    c_amps[3] = vecs[idx][4]/vecs[idx][0]
    c_amps[4] = vecs[idx][5]/vecs[idx][0]
    c_amps_exact.append(c_amps)
c_amps_exact = np.array(c_amps_exact)

error_moment = []
for idx,i in enumerate(eigvals):
    x = np.abs(t_amps_ccsd[idx]-c_amps_exact[idx])
    error_moment.append(x)
error_moment=np.array(error_moment)
print(error_moment)

data = np.column_stack([eigvals, c_amps_exact,t_amps_ccsd,error_moment])   

df= pd.DataFrame(
    data,
    columns=["eigenvalue", 
             "exact_1_moment", "exact_2_moment", "exact_3_moment", "exact_4_moment", "exact_5_moment",
             "extract_t_1_moment", "extract_t_2_moment", "extract_t_3_moment", "extract_t_4_moment", "extract_t_5_moment",
             "error_1_moment", "error_2_moment", "error_3_moment", "error_4_moment", "error_5_moment"
             ],
)    

df.to_csv(f"exact_extract_1D_moments_{t[-1]}.csv", index=False)
    
breakpoint()

    

