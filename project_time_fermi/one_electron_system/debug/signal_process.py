import numpy as np
import matplotlib.pyplot as plt

E = 4.3
time = np.arange(0,1000,0.1)
scalar_amplitudes = 5
scalar_signal =  scalar_amplitudes*np.exp(-1j*time*E)
phase = np.exp(-1j*time*E)[:,np.newaxis,np.newaxis] 

mat_amplitude =  np.array([[1,4],[1,4]])
mat_signal = mat_amplitude*phase

normalized_ampltiude_matrix = mat_amplitude/scalar_amplitudes 

freq_range = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(time),time[1]))
spectra_reg = np.abs(np.fft.fftshift(np.fft.fft(np.exp(np.array(scalar_signal)))))

plt.title(r'Spectra of survival amplitude: High temperature $|\theta(\beta)\rangle$')
plt.plot(freq_range,spectra_reg)
plt.xlim(-4, 12.5)
plt.show()

integrand_T_0 = np.exp(1j*E*time) * scalar_signal
integrand_T_ai = np.exp(1j*E*time)[:,np.newaxis,np.newaxis] * mat_signal
ft_mat = (np.trapezoid(integrand_T_ai,time,axis=0) + np.trapezoid(np.conj(integrand_T_ai),time,axis=0))*.5
     
ft_scalar = (np.trapezoid(integrand_T_0,time) + np.trapezoid(np.conj(integrand_T_0),time))*.5
print(normalized_ampltiude_matrix)
print(ft_mat/ft_scalar)
breakpoint()