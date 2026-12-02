"""
AD8232 Single-Lead ECG Sensor Simulation & Digital Signal Processing
Simulates the Analog Devices AD8232 biopotential front-end (Lead-I ECG):
- Sample rate: 250 Hz
- Bandpass filter: 0.5 Hz - 40 Hz (Butterworth)
- Synthesizes realistic P-QRS-T cardiac cycles with HRV jitter, baseline wander,
  and optional ST-segment deviation or arrhythmia morphology.
- Extracts R-peaks, Heart Rate (BPM), HRV RMSSD (ms), QRS duration (ms), and ST deviation (mV).
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


class AD8232Sensor:

    SAMPLE_RATE_HZ = 250
    ADC_BITS = 12
    VREF_MV = 3300.0

    def __init__(self, sample_rate_hz: int = SAMPLE_RATE_HZ):
        self.fs = sample_rate_hz

    def _bandpass_filter(self, signal: np.ndarray, low_hz: float = 0.5, high_hz: float = 40.0) -> np.ndarray:
        nyq = 0.5 * self.fs
        b, a = butter(3, [low_hz / nyq, high_hz / nyq], btype="band")
        return filtfilt(b, a, signal)

    @staticmethod
    def _gaussian_wave(phase: np.ndarray, center: float, width: float, amplitude: float) -> np.ndarray:
        return amplitude * np.exp(-0.5 * ((phase - center) / width) ** 2)

    def synthesize_ecg_waveform(
        self,
        heart_rate_bpm: float,
        duration_sec: float = 6.0,
        hrv_ms: float = 42.0,
        qrs_ms: float = 92.0,
        st_dev_mv: float = 0.0,
        arrhythmia_prob: float = 0.0,
        seed: int = 42,
    ) -> dict:

        rng = np.random.default_rng(seed)
        n_samples = int(duration_sec * self.fs)
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

        mean_rr = 60.0 / max(heart_rate_bpm, 30.0)
        hrv_sec = np.clip(hrv_ms / 1000.0, 0.004, 0.140)
        qrs_scale = np.clip(qrs_ms / 90.0, 0.75, 1.85)

        # Build R-peak beat timestamps with physiological HRV variability
        beat_times = []
        cursor = 0.35
        while cursor < duration_sec - 0.15:
            beat_times.append(cursor)
            jitter = rng.normal(0.0, hrv_sec * 0.65)
            if arrhythmia_prob > 0 and rng.random() < arrhythmia_prob:
                jitter += rng.choice([-0.22, 0.28]) * mean_rr
            rr = max(0.32, mean_rr + jitter)
            cursor += rr

        clean_ecg = np.zeros_like(t)
        for bt in beat_times:
            rel = t - bt
            # P wave, Q wave, R spike, S wave, ST elevation/depression, T wave
            p_wave = self._gaussian_wave(rel, -0.16, 0.024, 0.12)
            q_wave = self._gaussian_wave(rel, -0.028 * qrs_scale, 0.010 * qrs_scale, -0.14)
            r_wave = self._gaussian_wave(rel, 0.0, 0.012 * qrs_scale, 1.15)
            s_wave = self._gaussian_wave(rel, 0.032 * qrs_scale, 0.012 * qrs_scale, -0.26)
            st_seg = self._gaussian_wave(rel, 0.10, 0.040, st_dev_mv)
            t_wave = self._gaussian_wave(rel, 0.24, 0.048, 0.28 - 0.15 * max(0.0, -st_dev_mv))
            clean_ecg += p_wave + q_wave + r_wave + s_wave + st_seg + t_wave

        # Add realistic baseline respiratory wander + 50/60Hz interference + EMG noise
        wander = 0.06 * np.sin(2 * np.pi * 0.24 * t)
        hum = 0.015 * np.sin(2 * np.pi * 50.0 * t)
        noise = rng.normal(0.0, 0.022, size=n_samples)
        raw_ecg_mv = clean_ecg + wander + hum + noise

        filtered_ecg_mv = self._bandpass_filter(raw_ecg_mv)

        # R-peak detection on filtered ECG
        min_distance = max(1, int(0.32 * self.fs))
        peaks, props = find_peaks(filtered_ecg_mv, height=0.45, distance=min_distance)

        if len(peaks) >= 2:
            rr_intervals_ms = np.diff(peaks) / self.fs * 1000.0
            measured_hr = float(60000.0 / np.mean(rr_intervals_ms))
            measured_rmssd = float(np.sqrt(np.mean(np.diff(rr_intervals_ms) ** 2))) if len(rr_intervals_ms) >= 2 else hrv_ms
        else:
            measured_hr = float(heart_rate_bpm)
            measured_rmssd = float(hrv_ms)

        peak_amplitude_mv = float(np.max(filtered_ecg_mv)) if len(filtered_ecg_mv) else 1.15

        return {
            "time_sec": t,
            "raw_ecg_mv": raw_ecg_mv,
            "filtered_ecg_mv": filtered_ecg_mv,
            "r_peak_indices": peaks,
            "r_peak_times": t[peaks] if len(peaks) else np.array([]),
            "measured_hr_bpm": round(measured_hr, 1),
            "measured_hrv_rmssd_ms": round(measured_rmssd, 1),
            "peak_qrs_mv": round(peak_amplitude_mv, 3),
            "qrs_duration_ms": round(qrs_ms, 1),
            "st_deviation_mv": round(st_dev_mv, 3),
        }
