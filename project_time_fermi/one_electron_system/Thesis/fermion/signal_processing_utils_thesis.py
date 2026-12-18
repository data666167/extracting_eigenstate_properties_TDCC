import pandas as pd
import matplotlib.pyplot as plt
import scipy as sp
import numpy as np

def fft_procedure(time:np.array ,signal: np.array) :
    """Wrapper function for the fft of the signal and calculates the nyquist frequency 

    Parameters
    ----------
    time : np.array
        array of time values
    signal : np.array
        array signal evaluated per each time value 

    Returns
    -------
    Tuple[np.array,np.array,float,float]
        index 0: frequencies that FFT is calculated over  
        index 1: FFT over the range of frequencies  
        index 2: frequency resolution
        index 3: Nyquist frequency  
    """
    
    step_size = time[1]-time[0]
    fft_signal = np.fft.fftshift(np.fft.fft(signal)) 
    fft_freqs = 2*np.pi*np.fft.fftshift(np.fft.fftfreq(len(time),step_size)) 
    
    sampling_frequency = 1/step_size
    
    nyquist_frequency = sampling_frequency/2
    frequency_resolution = 2*np.pi*(sampling_frequency/len(time))

    return(fft_freqs,fft_signal,frequency_resolution ,nyquist_frequency) 

def fourier_transforms(signal: np.array , t: np.array, delta_t:float, freq:float) -> float:
    """Performs the discrete fourier transform of a signal for a given frequency 

    Parameters
    ----------
    signal : np.array
        1D array of signal evaluated at all over range specified in the time array   
    t : np.array
        1D array of evenly distanced points over a time interval 
    delta_t : float
        Difference between 2 time points 
    freq : float
        Frequency in which fourier transform is performed for 

    Returns
    -------
    float
        Fourier transform of the signal for the given frequency  
    """
    # expression_1 = np.trapezoid(np.exp(1j * freq * t) * np.conjugate(signal), t)
    # expression_2 = np.trapezoid(np.exp(-1j * freq * t) * signal, t)
    # residual = 0.5*(expression_1 + expression_2)
    return np.trapezoid(signal * np.exp(-1j*freq*t), dx=t[1]-t[0])/t[-1]

def first_derivative_fourier_transforms(signal, t, delta_t, freq):
    F = np.trapezoid(signal * np.exp(-1j*freq*t), dx=delta_t)
    F_prime = -1j * np.trapezoid(t * signal * np.exp(-1j*freq*t), dx=delta_t)
    return 2 * np.real(F_prime * np.conj(F))  # REAL derivative

def second_derivative_fourier_transforms(signal, t, delta_t, freq):
    F = np.trapezoid(signal * np.exp(-1j*freq*t), dx=delta_t)
    F_prime = -1j * np.trapezoid(t * signal * np.exp(-1j*freq*t), dx=delta_t)
    F_dbl_prime = -np.trapezoid(t**2 * signal * np.exp(-1j*freq*t), dx=delta_t)
    return 2 * (np.real(F_dbl_prime * np.conj(F)) + np.abs(F_prime)**2)  # REAL

def newtons_method(signal, time, freq_guess, freq_left, freq_right, max_iters=30):
    delta_t = time[1] - time[0]
    freq = freq_guess
    damping = 1.0
    converged = False
    prev_mag = 0
    mag_history = []

    for iter in range(max_iters):
        # Calculate derivatives and magnitude
        f1 = first_derivative_fourier_transforms(signal, time, delta_t, freq)
        f2 = second_derivative_fourier_transforms(signal, time, delta_t, freq)
        current_mag = np.abs(fourier_transforms(signal, time, delta_t, freq))
        mag_history.append(current_mag)

        # Convergence checks
        if (np.abs(f1) < 1e-8) or (len(mag_history) > 5 and np.std(mag_history[-5:]) < 1e-8):
            converged = True
            break

        # Handle flat/inflection regions
        if np.abs(f2) < 1e-12:
            freq += 0.01*(freq_right - freq_left)  # Escape flat region
            continue

        # Newton step calculation
        step = -f1 / f2
        freq_candidate = freq + damping * step

        # Boundary handling with validation
        if not (freq_left < freq_candidate < freq_right):
            freq_candidate = np.clip(freq_candidate, freq_left + 1e-6, freq_right - 1e-6)
            candidate_mag = np.abs(fourier_transforms(signal, time, delta_t, freq_candidate))
            if candidate_mag > current_mag:
                freq = freq_candidate
                damping = 1.0  # Reset damping
            else:
                damping *= 0.5
            continue

        # Step validation
        candidate_mag = np.abs(fourier_transforms(signal, time, delta_t, freq_candidate))
        if candidate_mag > current_mag:
            freq = freq_candidate
            damping = min(1.0, damping*1.2)
        else:
            damping *= 0.5

    # Post-convergence validation
    final_mag = np.abs(fourier_transforms(signal, time, delta_t, freq))
    if final_mag < 0.01 * np.max(np.abs(fft_procedure(time, signal)[1])):
        converged = False
        
    return freq, converged



def peak_detector(time:np.array,signal:np.array,peak_height_minimum=0.0005,energy_threshold_ratio=0.1):
    """Detects peaks in the fft of a signal and removes them until signal energy is bellow a threshold 

    Parameters
    ----------
    time : np.array
        equidistant time point 
    signal : np.array
        signal the same size as time array 
    peak_height_minimum : float, optional
        minimum height for a peak to be detected in the fft, by default 0.0005
    energy_threshold_ratio : float, optional
        threshold of original signal that must be made before ending peak detection algorithm , by default 0.01

    Returns
    -------
    Tuple[list[float],list[float]]
        Optimized peak frequencies and original peak frequencies 
    """
    # initialization of freqs
    peak_frequencies = []
    original_guess = []
    
    original_energy = np.sum(np.abs(signal)**2)
    current_energy = original_energy
    threshold_energy = energy_threshold_ratio * original_energy

    fft_frequency_range, fft_signal ,_ , _=fft_procedure(time,signal)
    
    # normalization of fft
    fft_signal = np.abs(fft_signal / len(signal)) 
    
    # initial signals
    fft_frequency_initial = np.copy(fft_frequency_range)
    fft_signal_initial = np.copy(np.abs(fft_signal))
    
    peak_height_maximum = None
    
    number_of_plots = 3
    fig, axes = plt.subplots(number_of_plots, sharex=True,figsize = (8,11))
    count = 0 
    while current_energy > threshold_energy:
        
        # Create FFT spectra and frequency range
        fft_frequency_range, fft_signal ,_ , _=fft_procedure(time,signal)
        
        # Normalize FFT spectra 
        fft_signal = np.abs(fft_signal/len(signal))   
           
        # Get coarse peak information from fft data
        peaks_index = sp.signal.find_peaks(fft_signal,height=(peak_height_minimum,peak_height_maximum))[0]
    
        if not peaks_index.size > 0:
            print('No more peaks above minimum height')
            break 
        
        peaks_frequency = fft_frequency_range[peaks_index]
        peaks_heights = fft_signal[peaks_index]
        max_peak_index = np.argmax(peaks_heights)
        max_peak_frequency = peaks_frequency[max_peak_index]
        upper_bound = fft_frequency_range[peaks_index[max_peak_index]+1]
        lower_bound = fft_frequency_range[peaks_index[max_peak_index]-1]
        
        # Use Newton's method to optimize the peak frequency location 
        optimized_peak_maximum_frequency,conv = newtons_method(signal, time,max_peak_frequency,lower_bound,upper_bound)

        # Determine intensity of the signal (this is the Fourier coefficient)
        optimized_intensity = fourier_transforms(signal,time,time[1],optimized_peak_maximum_frequency)
        unoptimized_intensity = fourier_transforms(signal,time,time[1],max_peak_frequency) 
        
        # Create signal corresponding to found peak frequency being removed from the original signal  
        optimized_peak_signal = optimized_intensity*np.exp(1j * optimized_peak_maximum_frequency * time)
        
        # Subtract the optimized peak from the original signal
        new_signal = signal - optimized_peak_signal
        
        # Append guess and optimized frequencies
        # negative signs introduced to match eigenvalue actual sign 
        original_guess.append(-max_peak_frequency)
        peak_frequencies.append(-optimized_peak_maximum_frequency)
        
        # Update signal 
        signal = new_signal
        current_energy = np.sum(np.abs(signal)**2)
        
        # only for plotting purposes to debug
        fft_frequency_range, fft_signal ,_ , _ = fft_procedure(time,new_signal)
        fft_signal = fft_signal/len(new_signal)
        
        print('opt',optimized_intensity)
        print('unopt',unoptimized_intensity)
        print('fft height',np.max(peaks_heights))
        print('guess freq',max_peak_frequency)
        print(conv)
        
        # ax = axes[count] if number_of_plots > 1 else axes
        if count == 0:
            axes[0].plot(-fft_frequency_initial, fft_signal_initial,label="Initial spectra")
            axes[0].plot(-fft_frequency_range, np.abs(fft_signal),':', label="Final spectra")
            axes[0].set_ylabel(r"$S(E)$")
            axes[0].legend(loc="upper right")
        elif count == 2:
            axes[1].plot(-fft_frequency_initial, fft_signal_initial,label="Initial spectra")
            axes[1].plot(-fft_frequency_range, np.abs(fft_signal),':', label="Final spectra")
            axes[1].set_ylabel(r"$S(E)$")
        elif count == 4:
            axes[2].plot(-fft_frequency_initial, fft_signal_initial,label="Initial spectra")
            axes[2].plot(-fft_frequency_range, np.abs(fft_signal),':', label="Final spectra")
            axes[2].set_ylabel(r"$S(E)$")

        # else:
        #     ax.plot(-fft_frequency_initial, fft_signal_initial)
        #     ax.plot(-fft_frequency_range, np.abs(fft_signal),'--')
        #     ax.set_ylabel(r"$S(E)$")
        
        # ax.set_xlim(-5, 5)
        # ax.set_title(f'FFT after peak search and {count+1} peak deletion(s)')
        
        # negative signs introduced to match eigenvalue actual value
        # plt.plot(-fft_frequency_initial,fft_signal_initial,label="Initial spectra")
        # plt.plot(-fft_frequency_range,np.abs(fft_signal),label = "Final spectra")
        # plt.title('Final FFT after peak search and peak deletion')
        # plt.xlim(-10, 10)
        # plt.legend()
        # plt.show()
        
        count += 1
        # breakpoint()
        #print(peak_frequencies,original_guess)
    
    
    # ax = axes[count] if number_of_plots > 1 else axes
    
    # if count == 0:
    #     ax.plot(-fft_frequency_initial, fft_signal_initial,label="Initial spectra")
    #     ax.plot(-fft_frequency_range, np.abs(fft_signal), label="Modified spectra")
    #     ax.set_ylabel(r"$S(E)$")
        
    # else:
    #     ax.plot(-fft_frequency_initial, fft_signal_initial)
    #     ax.plot(-fft_frequency_range, np.abs(fft_signal),'--')
    #     ax.set_ylabel(r"$S(E)$")
    
    # ax.set_xlim(-5, 5)
    # ax.set_title(f'FFT after peak search and final peak deletion(s)')
    
    axes[2].set_xlim(-4, 5.25)
    fig.supxlabel("Energy (eV)")
    
    # handles, labels = axes[0].get_legend_handles_labels()
    # fig.legend(handles, labels, loc='upper right')

    plt.tight_layout()
    plt.show()    
        
    # plt.plot(-fft_frequency_initial,fft_signal_initial,label="Initial spectra")
    # plt.plot(-fft_frequency_range,np.abs(fft_signal),label = "Final spectra")
    # plt.title('Final FFT after peak search and peak deletion')
    # plt.xlim(-10, 10)
    # plt.legend()
    # plt.show()
    print('Successfully Completed')
    
    return peak_frequencies, original_guess

def peak_detector_og(time:np.array,signal:np.array,peak_height_minimum=0.0005,energy_threshold_ratio=0.1):
    """Detects peaks in the fft of a signal and removes them until signal energy is bellow a threshold 

    Parameters
    ----------
    time : np.array
        equidistant time point 
    signal : np.array
        signal the same size as time array 
    peak_height_minimum : float, optional
        minimum height for a peak to be detected in the fft, by default 0.0005
    energy_threshold_ratio : float, optional
        threshold of original signal that must be made before ending peak detection algorithm , by default 0.01

    Returns
    -------
    Tuple[list[float],list[float]]
        Optimized peak frequencies and original peak frequencies 
    """
    # initialization of freqs
    peak_frequencies = []
    original_guess = []
    
    original_energy = np.sum(np.abs(signal)**2)
    current_energy = original_energy
    threshold_energy = energy_threshold_ratio * original_energy

    fft_frequency_range, fft_signal ,_ , _=fft_procedure(time,signal)
    
    # normalization of fft
    fft_signal = np.abs(fft_signal / len(signal)) 
    
    # initial signals
    fft_frequency_initial = np.copy(fft_frequency_range)
    fft_signal_initial = np.copy(np.abs(fft_signal))
    
    peak_height_maximum = None
    
    while current_energy > threshold_energy:
        
        # Create FFT spectra and frequency range
        fft_frequency_range, fft_signal ,_ , _=fft_procedure(time,signal)
        
        # Normalize FFT spectra 
        fft_signal = np.abs(fft_signal/len(signal))   
           
        # Get coarse peak information from fft data
        peaks_index = sp.signal.find_peaks(fft_signal,height=(peak_height_minimum,peak_height_maximum))[0]
    
        if not peaks_index.size > 0:
            print('No more peaks above minimum height')
            break 
        
        peaks_frequency = fft_frequency_range[peaks_index]
        peaks_heights = fft_signal[peaks_index]
        max_peak_index = np.argmax(peaks_heights)
        max_peak_frequency = peaks_frequency[max_peak_index]
        upper_bound = fft_frequency_range[peaks_index[max_peak_index]+1]
        lower_bound = fft_frequency_range[peaks_index[max_peak_index]-1]
        
        # Use Newton's method to optimize the peak frequency location 
        optimized_peak_maximum_frequency,conv = newtons_method(signal, time,max_peak_frequency,lower_bound,upper_bound)

        # Determine intensity of the signal (this is the Fourier coefficient)
        optimized_intensity = fourier_transforms(signal,time,time[1],optimized_peak_maximum_frequency)
        unoptimized_intensity = fourier_transforms(signal,time,time[1],max_peak_frequency) 
        
        # Create signal corresponding to found peak frequency being removed from the original signal  
        optimized_peak_signal = optimized_intensity*np.exp(1j * optimized_peak_maximum_frequency * time)
        
        # Subtract the optimized peak from the original signal
        new_signal = signal - optimized_peak_signal
        
        # Append guess and optimized frequencies
        # negative signs introduced to match eigenvalue actual sign 
        original_guess.append(-max_peak_frequency)
        peak_frequencies.append(-optimized_peak_maximum_frequency)
        
        # Update signal 
        signal = new_signal
        current_energy = np.sum(np.abs(signal)**2)
        
        # only for plotting purposes to debug
        fft_frequency_range, fft_signal ,_ , _ = fft_procedure(time,new_signal)
        fft_signal = fft_signal/len(new_signal)
        
        print('opt',optimized_intensity)
        print('unopt',unoptimized_intensity)
        print('fft height',np.max(peaks_heights))
        print('guess freq',max_peak_frequency)
        print(conv)
        
        
        # negative signs introduced to match eigenvalue actual value
        plt.plot(-fft_frequency_initial,fft_signal_initial,label="Initial spectra")
        plt.plot(-fft_frequency_range,np.abs(fft_signal),':',label = "Final spectra")
        plt.xlabel('Energy (eV)')
        plt.ylabel(r'$S(E)$')
        plt.xlim(-5, 5)
        plt.legend()
        plt.show()
        
        # count += 1
        # breakpoint()
        #print(peak_frequencies,original_guess)
           
    plt.plot(-fft_frequency_initial,fft_signal_initial,label="Initial spectra")
    plt.plot(-fft_frequency_range,np.abs(fft_signal),label = "Final spectra")
    plt.title('Final FFT after peak search and peak deletion')
    plt.xlim(-10, 10)
    plt.legend()
    plt.show()
    print('Successfully Completed')
    
    return peak_frequencies, original_guess