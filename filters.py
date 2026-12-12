
import numpy as np
from scipy.signal import firwin, remez, freqz
from scipy.ndimage import convolve1d


# ==========================================
# 1. WINDOW METHOD
# ==========================================

def design_window_filter(num_taps=21, cutoff=0.15):

    coefficients = firwin(
        num_taps,
        cutoff,
        window="hamming",
        fs=1.0
    )

    return coefficients


# ==========================================
# 2. FREQUENCY SAMPLING METHOD
# ==========================================

def design_frequency_sampling_filter(
    num_taps=21,
    cutoff=0.15
):

    if num_taps % 2 == 0:
        raise ValueError("Use an odd number of taps.")

    # DFT frequency samples
    frequencies = np.fft.fftfreq(num_taps, d=1.0)

    # Desired ideal low-pass frequency response
    desired = (
        np.abs(frequencies) <= cutoff
    ).astype(float)

    # Linear phase delay
    delay = (num_taps - 1) / 2

    # Apply linear phase
    frequency_response = desired * np.exp(
        -1j * 2 * np.pi * frequencies * delay
    )

    # Inverse DFT
    coefficients = np.fft.ifft(
        frequency_response
    ).real

    # Normalize DC gain
    coefficients /= np.sum(coefficients)

    return coefficients


# ==========================================
# 3. EQUIRIPPLE METHOD
# ==========================================

def design_equiripple_filter(
    num_taps=21,
    cutoff=0.15
):

    coefficients = remez(
        num_taps,
        [0, cutoff, cutoff + 0.08, 0.5],
        [1, 0],
        fs=1.0
    )

    return coefficients


# ==========================================
# 4. APPLY FIR FILTER TO IMAGE
# ==========================================

def apply_fir_filter(image, coefficients):

    # Horizontal filtering
    filtered = convolve1d(
        image,
        coefficients,
        axis=1,
        mode="reflect"
    )

    # Vertical filtering
    filtered = convolve1d(
        filtered,
        coefficients,
        axis=0,
        mode="reflect"
    )

    return np.clip(filtered, 0, 1)


# ==========================================
# 5. CALCULATE FREQUENCY RESPONSE
# ==========================================

def calculate_frequency_response(coefficients):

    frequencies, response = freqz(
        coefficients,
        worN=1024,
        fs=1.0
    )

    magnitude_db = 20 * np.log10(
        np.maximum(np.abs(response), 1e-10)
    )

    phase = np.unwrap(np.angle(response))

    return frequencies, magnitude_db, phase
