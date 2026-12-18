import numpy as np
import displaced_ho_funcs as dof
import matplotlib.pyplot as plt
import pandas as pd
import textwrap
import signal_process as sp
import pandas as pd

hamiltonian = {}

    
hamiltonian[(0,0)] = 0
hamiltonian[(1,0)] = np.array([2])  
hamiltonian[(1,1)] = np.array([[2]],dtype=complex)
                                
hamiltonian[(2,0)] = np.array([[0]],
                                dtype=complex)

hamiltonian[(0,1)] = hamiltonian[(1,0)].conj().copy()  
hamiltonian[(0,2)] = hamiltonian[(2,0)].conj().copy()

tf = 100000
t,t_0_t,_,_,_,params = dof.solver(hamiltonian,tf,0.01)

# tf = 1000
# t = np.arange(0,tf,.01)
data = np.loadtxt("thesis_test3_ch_1_h2_HO200_T10.0_j28",skiprows=1).T
eigvals = data[0,:]
intesities = data[1,:]

phases = np.outer(eigvals, t)
signal_components = ((intesities[:,None])) * np.exp(-1j * phases)
signal = signal_components.sum(axis=0)

if plot_spectra := True:
    freq =2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(t),0.01))
    fft_acl = np.fft.fftshift(np.fft.fft(np.exp(t_0_t)))
    fft_exact = np.fft.fftshift(np.fft.fft(signal))
    plt.plot(-freq,np.abs(fft_acl))
    plt.plot(-freq,np.abs(fft_exact),':')
    plt.xlim(-1,4)
    plt.show()
    # breakpoint()

if fourier_transform := True:
    eigenvalue = eigvals[0]

    t_1 = params[0]
    # t_2 = params[1]

    integrand_T_0 = np.exp(1j*eigenvalue*t) * np.exp(t_0_t)
    # t_1_sq = (t_1[:, :, None] * t_1[:, None, :])

    integrand_T_1 = (integrand_T_0[:,np.newaxis]*t_1)
    integrand_T_1_2 = (1/np.sqrt(2))*(integrand_T_0[:,np.newaxis]*(t_1**2))
    integrand_T_1_3 = (1/np.sqrt(6))*(integrand_T_0[:,np.newaxis]*(t_1**3))
    integrand_T_1_4 = (1/np.sqrt(24))*(integrand_T_0[:,np.newaxis]*(t_1**4))
    integrand_T_1_5 = (1/np.sqrt(120))*(integrand_T_0[:,np.newaxis]*(t_1**5))
    # integrand_T_2 = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_2))
    # integrand_T_2_sq = (integrand_T_0[:,np.newaxis,np.newaxis]*(t_1_sq))

    ft_T_0 = (np.trapezoid(integrand_T_0,t) + np.trapezoid(np.conj(integrand_T_0),t))
    ft_T_1 = (np.trapezoid(integrand_T_1,t,axis=0) + np.trapezoid(np.conj(integrand_T_1),t,axis=0))
    ft_T_1_2 = (np.trapezoid(integrand_T_1_2,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_2),t,axis=0))
    ft_T_1_3 = (np.trapezoid(integrand_T_1_3,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_3),t,axis=0))
    ft_T_1_4 = (np.trapezoid(integrand_T_1_4,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_4),t,axis=0))
    ft_T_1_5 = (np.trapezoid(integrand_T_1_5,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_5),t,axis=0))
    # ft_T_2 = (np.trapezoid(integrand_T_2,t,axis=0) + np.trapezoid(np.conj(integrand_T_2),t,axis=0)) 
    # t_T_2 = (np.trapezoid(integrand_T_2_sq,t,axis=0) + np.trapezoid(np.conj(integrand_T_2_sq),t,axis=0)) 

    t_i_gs = ft_T_1/ft_T_0
    t_i_2_gs = ft_T_1_2/ft_T_0
    t_i_3_gs = ft_T_1_3/ft_T_0
    t_i_4_gs = ft_T_1_4/ft_T_0
    t_i_5_gs = ft_T_1_5/ft_T_0
    t_ij = np.array([[0]])
    energy_check = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i_gs) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i_gs,t_i_gs)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
    breakpoint()
    
if fourier_transform := True:
    eigenvalue_ex = eigvals[2]

    t_1 = params[0]
    # t_2 = params[1]

    integrand_T_0_ex = np.exp(1j*eigenvalue_ex*t) * np.exp(t_0_t)
    # t_1_sq = (t_1[:, :, None] * t_1[:, None, :])

    integrand_T_1_ex = (integrand_T_0_ex[:,np.newaxis]*t_1)
    integrand_T_1_2_ex = (1/np.sqrt(2))*(integrand_T_0_ex[:,np.newaxis]*(t_1**2))
    integrand_T_1_3_ex = (1/np.sqrt(6))*(integrand_T_0_ex[:,np.newaxis]*(t_1**3))
    integrand_T_1_4_ex = (1/np.sqrt(24))*(integrand_T_0_ex[:,np.newaxis]*(t_1**4))
    integrand_T_1_5_ex = (1/np.sqrt(120))*(integrand_T_0_ex[:,np.newaxis]*(t_1**5))
    # integrand_T_2 = (integrand_T_0_ex[:,np.newaxis,np.newaxis]*(t_2))
    # integrand_T_2_sq = (integrand_T_0_ex[:,np.newaxis,np.newaxis]*(t_1_s_exq))

    ft_T_0_ex = (np.trapezoid(integrand_T_0_ex,t) + np.trapezoid(np.conj(integrand_T_0_ex),t))
    ft_T_1_ex = (np.trapezoid(integrand_T_1_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_ex),t,axis=0))
    ft_T_1_2_ex = (np.trapezoid(integrand_T_1_2_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_2_ex),t,axis=0))
    ft_T_1_3_ex = (np.trapezoid(integrand_T_1_3_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_3_ex),t,axis=0))
    ft_T_1_4_ex = (np.trapezoid(integrand_T_1_4_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_4_ex),t,axis=0))
    ft_T_1_5_ex = (np.trapezoid(integrand_T_1_5_ex,t,axis=0) + np.trapezoid(np.conj(integrand_T_1_5_ex),t,axis=0))
    # ft_T_2 = (np.trapezoid(integrand_T_2,t,axis=0) + np.trapezoid(np.conj(integrand_T_2),t,axis=0)) 
    # t_T_2 = (np.trapezoid(integrand_T_2_sq,t,axis=0) + np.trapezoid(np.conj(integrand_T_2_sq),t,axis=0)) 

    t_i_ex = ft_T_1_ex/ft_T_0_ex
    t_i_2_ex = ft_T_1_2_ex/ft_T_0_ex
    t_i_3_ex = ft_T_1_3_ex/ft_T_0_ex
    t_i_4_ex = ft_T_1_4_ex/ft_T_0_ex
    t_i_5_ex = ft_T_1_5_ex/ft_T_0_ex
    t_ij = np.array([[0]])
    energy_check = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i_ex) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i_ex,t_i_ex)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))
    # breakpoint()
    
if check_coeffs := True:    
    C_dict_gs = {}
    C_dict_gs[0] = -0.6065306597126333
    C_dict_gs[1] = 0.6065306597126334/C_dict_gs[0] 
    C_dict_gs[2] = (-0.42888194248035355/C_dict_gs[0] )
    C_dict_gs[3] = (0.24761510494160183/C_dict_gs[0] )
    C_dict_gs[4] = (-0.12380755247080091/C_dict_gs[0]) 
    C_dict_gs[5] = (0.05536842069051658/C_dict_gs[0])
    # breakpoint()

    # second excited state
    C_dict_2nd = {} 
    C_dict_2nd[0] = -0.4288819424803535
    C_dict_2nd[1] = (-0.42888194248035355/C_dict_2nd[0])
    C_dict_2nd[2] = (0.30326532985631693/C_dict_2nd[0])
    C_dict_2nd[3] = (0.17509031982842527/C_dict_2nd[0])
    C_dict_2nd[4] = (-0.43772579957106306/C_dict_2nd[0])
    C_dict_2nd[5] = (0.43066524307239196/C_dict_2nd[0])

    t_i = np.array([C_dict_gs[1]])
    t_ij = np.array([[0]]) 
    energy_check = (hamiltonian[(0,0)] + np.einsum('i,i->',hamiltonian[(0,1)],t_i) + 0.5*np.einsum('ij,i,j->',hamiltonian[(0,2)],t_i,t_i)+ 0.5*np.einsum('ij,ij->',hamiltonian[(0,2)],t_ij))

    # breakpoint()
    
t_gs = np.array([t_i_gs,t_i_2_gs,t_i_3_gs,t_i_4_gs,t_i_5_gs]).flatten()
C_gs = np.array([C_dict_gs[1],C_dict_gs[2],C_dict_gs[3],C_dict_gs[4],C_dict_gs[5]])
t_ex = np.array([t_i_ex,t_i_2_ex,t_i_3_ex,t_i_4_ex,t_i_5_ex]).flatten()
C_ex = np.array([C_dict_2nd[1],C_dict_2nd[2],C_dict_2nd[3],C_dict_2nd[4],C_dict_2nd[5]])
# breakpoint()
# build DataFrame: keys = column names, values = arrays
df = pd.DataFrame({
    "t_amps_gs": t_gs,
    "t_amps_ex": t_ex,
    "C_coeff_gs": C_gs,
    "C_coeff_ex": C_ex,
    "gs_diff": C_gs-t_gs,
    "ex_diff": C_ex-t_ex
})

# write to CSV
df.to_csv(f"T1_M23_check_{tf}.csv", index=False)
