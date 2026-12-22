"""
Original occupancy and spectral-kurtosis methods (first version of this project),
kept for comparison. rfi_analysis.py replaces them with corrected versions.

Known issues with this version on this dataset:
  * medfilt pads the spectrum ends with zeros; with dBm values (~ -95) this raises
    the baseline in the first/last 25 points (2000-2150 and 7850-8000 MHz).
  * a 51-point (306 MHz) median window is narrower than twice the 5G n78 band
    (200 MHz), so the baseline follows the signal there.
  * N_acc = 16 does not match the data (RFI-free channels give SK ~ 0.51 -> N ~ 31).
  * the SK limits use sqrt(4/(M*N)); the generalised-SK variance is ~ 2(1+1/N)/M,
    so the limits are ~3x too narrow.
  * one SK value over the full 15 min also picks up slow gain drift.
"""
import numpy as np
from scipy.stats import norm, median_abs_deviation
from scipy.signal import medfilt


def flag_by_generalized_SK(waterfall_data, M, N_acc=16, pfa=0.01):
    """Generalized SK on linear power (time x channels)."""
    S1 = np.sum(waterfall_data, axis=0)
    S2 = np.sum(waterfall_data ** 2, axis=0)
    SK_gen = N_acc * ((M * S2) / (S1 ** 2) - 1)
    std_dev = np.sqrt(4.0 / (M * N_acc))
    z = norm.ppf(1 - pfa / 2)
    upper_threshold = 1 + z * std_dev
    lower_threshold = 1 - z * std_dev
    flags = (SK_gen > upper_threshold) | (SK_gen < lower_threshold)
    return SK_gen, flags, lower_threshold, upper_threshold


def occupancy_baseline_mad(spectral_data, N=3):
    """Occupancy with threshold = medfilt baseline + N x global MAD (dB data, time x channels)."""
    median_spectrum = np.median(spectral_data, axis=0)
    baseline = medfilt(median_spectrum, kernel_size=51)
    per_channel_mads = median_abs_deviation(spectral_data, axis=0, scale="normal")
    global_mad = np.median(per_channel_mads)
    thresholds = baseline + (N * global_mad)
    occupancy_percentage = np.mean(spectral_data > thresholds, axis=0) * 100
    return occupancy_percentage, baseline, thresholds, global_mad
