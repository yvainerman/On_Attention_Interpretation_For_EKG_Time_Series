import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


# find r-peaks in one lead (pan-tompkins)
def pan_tompkins_detector(ecg_signal, fs):
    # keep 5-15 hz, where the qrs complex is
    lowcut, highcut = 5.0, 15.0
    nyquist = 0.5 * fs
    low, high = lowcut / nyquist, highcut / nyquist
    b, a = butter(1, [low, high], btype="band")
    filtered_ecg = filtfilt(b, a, ecg_signal)

    # slope, then square, then smooth over 150 ms
    diff_ecg = np.diff(filtered_ecg)
    squared_ecg = diff_ecg ** 2
    window_size = int(0.150 * fs)
    mwa_ecg = np.convolve(
        squared_ecg, np.ones(window_size) / window_size, mode="same"
    )

    peaks, _ = find_peaks(mwa_ecg, distance=int(0.6 * fs))
    return peaks


# keep a peak only if enough leads agree on it
def multi_lead_fusion(detected_peaks, fs, fusion_window=0.1, min_leads=None):
    n_leads = len(detected_peaks)
    if min_leads is None:
        min_leads = int(np.ceil(n_leads / 2))

    all_peaks = [(p, lead) for lead, peaks in enumerate(detected_peaks) for p in peaks]
    all_peaks.sort(key=lambda x: x[0])

    fused_peaks = []
    i = 0
    while i < len(all_peaks):
        cluster = [all_peaks[i]]
        i += 1
        while i < len(all_peaks) and all_peaks[i][0] - cluster[-1][0] <= fusion_window * fs:
            cluster.append(all_peaks[i])
            i += 1

        unique_leads = {lead for _, lead in cluster}
        if len(unique_leads) >= min_leads:
            fused_peak = int(np.median([p for (p, _) in cluster]))
            fused_peaks.append(fused_peak)

    return np.array(sorted(fused_peaks))


# find r-peaks that at least 6 of the 12 leads agree on
def detect_r_peaks(ecg_signals, fs):
    detected_peaks = []
    for lead in ecg_signals:
        peaks = pan_tompkins_detector(lead, fs)
        detected_peaks.append(peaks)
    return multi_lead_fusion(detected_peaks, fs, fusion_window=0.1, min_leads=6)


# cut a window around every peak in one lead
def extract_segments_around_peaks(signal, r_peaks, pre_samples, post_samples):
    segments = []
    for peak in r_peaks:
        start = max(0, peak - pre_samples)
        end   = min(len(signal), peak + post_samples)
        if end - start == pre_samples + post_samples:
            segments.append(signal[start:end])
    return segments


# cut a 12-lead recording into beats of 300 samples
def extract_beats_multi_lead(ecg, fs, pre_samples=99, post_samples=201):
    ecg = np.array(ecg)

    r_peaks = detect_r_peaks(ecg, fs)
    if len(r_peaks) == 0:
        return None, None

    rr_intervals = np.diff(r_peaks) / fs
    if len(rr_intervals) > 0:
        mean_rr = float(np.mean(rr_intervals))
        rr_intervals = np.insert(rr_intervals, 0, mean_rr)
    else:
        rr_intervals = np.array([0.0])

    # skip beats that are cut off at the edges
    valid_peak_mask = []
    for peak in r_peaks:
        start = max(0, peak - pre_samples)
        end   = min(ecg.shape[1], peak + post_samples)
        valid_peak_mask.append(end - start == pre_samples + post_samples)

    valid_peaks = r_peaks[valid_peak_mask]
    rr_intervals = rr_intervals[valid_peak_mask]

    if len(valid_peaks) == 0:
        return None, None

    all_lead_segments = []
    for lead_signal in ecg:
        segments = extract_segments_around_peaks(
            lead_signal, valid_peaks, pre_samples, post_samples
        )
        all_lead_segments.append(segments)

    beats_arr = np.stack(
        [np.stack(segments, axis=0) for segments in all_lead_segments],
        axis=-1,
    )

    return beats_arr.astype(np.float32), rr_intervals.astype(np.float32)
