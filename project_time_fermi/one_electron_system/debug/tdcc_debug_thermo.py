import numpy as np
import tdcc_utils_debug as tdcc
# import signal_processing_utils as spu
import time as tm
import matplotlib.pyplot as plt


hamiltonian_0  = np.array([[-1, 0.02,0.002],
                        [ 0.02,10,0.02],
                        [ 0.002,0.02,30]])

hamiltonian_1  = np.array([[-1, 0.2, 0.3, 0.4],
                        [ 0.2, -3, 0.7, 0.5], 
                        [ 0.3,  0.7, 3, 0.6],
                        [ 0.4,  0.5, 0.6, 2]])

hamiltonian_2  = np.array([[-7, 0.2, 0.3, 0.4],
                        [ 0.2, -2, 0.7, 0.5], 
                        [ 0.3,  0.7, 5, 0.6],
                        [ 0.4,  0.5, 0.6, 9]])

hamiltonian_3 = np.array(
    [[-1, 0.7, 0.3, 0.4,0.7],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2,0.2],
    [ 0.7,  0.8, 0.75,.2,4]])

hamiltonian_4 = np.array(
    [[-1, 0.2, 0.3, 0.4,0.2],
    [ 0.2, -3, 0.2, 0.3,0.8], 
    [ 0.3,  0.2, 3, 0.6,0.3],
    [ 0.4,  0.3, 0.6, 2,0.2],
    [ 0.2,  0.8, 0.3,.2,4]])

hamiltonian_5 = np.array(
    [[-1, 0.2, 0.3, 0.1,0.2],
    [ 0.2, -3, 0.2, 0.3,0.25], 
    [ 0.3,  0.2, 3, 0.2,0.3],
    [ 0.1,  0.3, 0.2, 2,0.2],
    [ 0.2,  0.25, 0.3,.2,4]])

hamiltonian_6 = np.array([[5.5,2,1,2],
                          [0,5,1,3],
                          [2.5,0.1,2.5,2],
                          [1,3,3,4.2]],
                         dtype=float)

# hamiltonian corresponds to thermofield electronic calculations   
hamiltonian_thermo = np.array(
    [[-1, 0.7, 0.3, 0.4,2],
    [ 0.7, -3, 0.7, 0.75,0.8], 
    [ 0.3,  0.7, 3, 0.6,0.75],
    [ 0.4,  0.75, 0.6, 2.5,0.2],
    [ 2,  0.8, 0.75,.2,9]])

def random_symmetric_non_degenerate_int(n, int_min=-10, int_max=10, seed=None):
    '''
    Generate a random symmetric integer matrix of size n x n with non-degenerate eigenvalues.
    Entries are sampled uniformly from [int_min, int_max].
    '''
    import numpy as np
    rng = np.random.default_rng(seed)
    while True:
        # Sample random integers for upper triangle including diagonal
        A = rng.integers(int_min, int_max + 1, size=(n, n))
        # Force symmetry
        S = np.triu(A)
        S = S + S.T - np.diag(np.diag(S))
        eigs = np.linalg.eigvalsh(S)
        # Check for non-degeneracy (all eigenvalues are distinct)
        if np.all(np.abs(np.diff(np.sort(eigs))) > 1e-10):
            return S


def steep_decay_mask(n, decay_strength=3.0):
    '''
    Create an n x n mask with strong diagonal, and off-diagonals decaying steeply.
    The decay_strength parameter controls how rapidly off-diagonal values weaken.
    '''
    # (i, j) indices meshgrid
    idx = np.arange(n)
    mask = np.exp(-decay_strength * np.abs(idx[:, None] - idx[None, :]))
    return mask

hamiltonian = np.array(
    [[-1, 0.7 ],
    [ 0.7, -3 ]])

rand_hamiltonian = random_symmetric_non_degenerate_int(4,seed=1)
rand_hamiltonian = rand_hamiltonian*steep_decay_mask(rand_hamiltonian.shape[0],decay_strength=1.5)

n_el =2
hamiltonian_mat = hamiltonian.copy()
damping = 2
time = 1000
ref_temp = 1000
stepsize = 0.1

# tf_hamiltonian_dict,n_p,h_tilde_mat = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el)

# start = tm.time()
# time_TH, T_0_TH, T_ai_t_TH = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict,time,stepsize,'DOP853')
# end = tm.time()
# print(end-start)
# breakpoint()

tf_hamiltonian_dict_alt,n_p_alt,h_tilde_mat_alt = tdcc.get_thermo_hamiltonian_dict(hamiltonian_mat,ref_temp,n_el,high_temp_state=True)
# time_TH_alt, T_0_TH_alt, T_ai_t_TH_alt = tdcc.solve_ivp_wrapper_T_0(tdcc.tdcc_differential_equation,tf_hamiltonian_dict_alt,time,stepsize,'DOP853',init_state=True)

x = np.zeros(np.prod(hamiltonian_mat.shape)+1,dtype=complex)
# x[1] += 0.1
# x[2] += 0.1
t_0s = []
ts = []
t_ais = []
comp_term_0 = [] #constant
comp_term_1 = []
comp_term_2 = []
comp_term_3 = []
t = 0

h_v_o = tf_hamiltonian_dict_alt['h_vrt_occ']
h_o_o = tf_hamiltonian_dict_alt['h_occ_occ']
h_v_v = tf_hamiltonian_dict_alt['h_vrt_vrt']
h_o_v = tf_hamiltonian_dict_alt['h_occ_vrt']

for i in range(20000):
    t_0s.append(x[-1])
    t_ais.append(x[:-1].copy())
    ts.append(t)
    t_ai_c = np.reshape(x[:-1],h_v_o.shape)
    comp_term_0.append((-1j*h_v_o).flatten())
    comp_term_1.append((-1j*-np.einsum('ji,aj->ai',h_o_o,t_ai_c)).flatten())
    comp_term_2.append((-1j*np.einsum('ab,bi->ai',h_v_v,t_ai_c)).flatten())
    comp_term_3.append((-1j*-np.einsum('kb,bi,ak-> ai',h_o_v,t_ai_c,t_ai_c)).flatten())
    
    t += 0.0001
    x += tdcc.tdcc_differential_equation(1,x,tf_hamiltonian_dict_alt)*0.0001
    # if np.any(np.isnan(tdcc.tdcc_differential_equation(1,x,tf_hamiltonian_dict)*0.001)):
    print(x)



plt.title(r'Quasi‑energy parameter $t_0(t)$')
plt.plot(ts,t_0s)
plt.xlabel('Time (fs)')
plt.xlim(0,0.975)
plt.ylim(-40,1)
plt.ylabel('Amplitude')
plt.show()

plt.title(r'T-amp elements')
plt.plot(ts,np.array(t_ais).real,'r',label ='real component')
plt.plot(ts,np.array(t_ais).imag,'b',label ='imag component')
# plt.xlim(0.8,1)
# plt.ylim(-40,40)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
# plt.legend()
plt.show()
breakpoint()

plt.title(r'Component $-i h^a_{i}$ elements')
plt.plot(ts,np.array(comp_term_0).real,'r',label ='real component')
plt.plot(ts,np.array(comp_term_0).imag,'b',label ='imag component')
# plt.xlim(0.8,1)
# plt.ylim(-4,1)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
plt.show()

plt.title(r'Component $-i(- \sum_{j} t^a_{j}(t) h^j_{i})$  elements')
plt.plot(ts,np.array(comp_term_1).real,'r',label ='real component')
plt.plot(ts,np.array(comp_term_1).imag,'b',label ='imag component')
# plt.xlim(0.8,1)
# plt.ylim(-40,40)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
plt.show()        

plt.title(r'Component $-i\sum_{b} h^a_{b} t^b_{i}(t)$ elements')
plt.plot(ts,np.array(comp_term_2).real,'r',label ='real component')
plt.plot(ts,np.array(comp_term_2).imag,'b',label ='imag component')
# plt.xlim(0.8,1)
# plt.ylim(-40,40)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
plt.show()

plt.title(r'Sum of components $-i(- \sum_{j} t^a_{j}(t) h^j_{i})-i\sum_{b} h^a_{b} t^b_{i}(t)$ elements')
plt.plot(ts,(np.array(comp_term_2)+np.array(comp_term_1)).real,'r',label ='real component')
plt.plot(ts,(np.array(comp_term_2)+np.array(comp_term_1)).imag,'b',label ='imag component')
# plt.xlim(0.8,1)
# plt.ylim(-40,40)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
plt.show()

plt.title(r'Component $-i(-\sum_{k} \sum_{b} h^k_{b} t^b_{i}(t) t^a_{k}(t))$ elements')
plt.plot(ts,np.array(comp_term_3).real,'r',label ='real component')
plt.plot(ts,np.array(comp_term_3).imag,'b',label ='imag component')
# plt.xlim(0.8,1)
# plt.ylim(-40,40)
plt.xlabel('Time (fs)')
plt.ylabel('Amplitude')
plt.show()

breakpoint()
# plt.title(r'Autocorrelation function')
# plt.plot(ts,np.exp(t_0s))
# plt.xlabel('Time (fs)')
# plt.ylabel('Amplitude')
# plt.show()

# plt.title(r'Autocorrelation function')
# plt.plot(time_TH, np.exp(T_0_TH))
# plt.plot(ts,np.exp(t_0s),'--',label='plpp')
# plt.legend()
# plt.xlabel('Time (fs)')
# plt.ylabel('Amplitude')
# # plt.xlim(0,(20000*0.0001)+1)
# plt.show()

auto_tdcc = np.exp(np.array(T_0_TH))
freq_range = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(time_TH),time_TH[1]))
spectra_tdcc = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc)))

auto_tdcc_alt = np.exp(np.array(T_0_TH_alt))
freq_range_alt = -2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(time_TH_alt),time_TH_alt[1]))
spectra_tdcc_alt = np.abs(np.fft.fftshift(np.fft.fft(auto_tdcc_alt)))

# plt.title(r'Survival amplitude')
# plt.plot(time_TH,auto_tdcc,label='tdcc')
# plt.xlim(-10, 10)
# plt.show()

plt.title(r'Spectra of response state survival amplitude')
plt.plot(freq_range,spectra_tdcc,label='tdcc')
plt.plot(freq_range_alt,spectra_tdcc_alt,label='tdcc')
plt.xlim(-10, 10)
plt.show()

exact_energy, D_ED_mat, canonical_orbits = tdcc.exact_solution(hamiltonian_mat,n_el,-2,thermofield=True)
tf_t_ai,_ = tdcc.ft_t_ai_amplitude_calculator(exact_energy,time_TH,T_0_TH,T_ai_t_TH)
tf_t_ai_alt,_ = tdcc.ft_t_ai_amplitude_calculator(exact_energy,time_TH_alt,T_0_TH_alt,T_ai_t_TH_alt)

D_T_mat = tdcc.thermofield_density_matrix(tf_t_ai,n_p)
D_T_mat_alt = tdcc.thermofield_density_matrix(tf_t_ai_alt,n_p_alt) 
D_TH_mat = tdcc.t_density_matrix(tf_t_ai)
D_TH_mat= tdcc.get_physical_density_matrix(D_TH_mat,n_p)

D_TH_mat_alt = tdcc.t_density_matrix(tf_t_ai_alt)
D_TH_mat_alt = tdcc.get_physical_density_matrix(D_TH_mat_alt,n_p_alt)

print('D_T_mat:',np.average(np.abs(D_T_mat-D_ED_mat)))
print('D_T_mat_alt:',np.average(np.abs(D_T_mat_alt-D_ED_mat)))
print('D_TH_mat:',np.average(np.abs(D_TH_mat-D_ED_mat)))
print('D_TH_mat_alt:',np.average(np.abs(D_TH_mat_alt-D_ED_mat)))



breakpoint()



