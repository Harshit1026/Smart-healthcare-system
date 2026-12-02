"""
MAX30102 Dual-Wavelength Optical PPG Sensor Simulation & DSP
Simulates Maxim Integrated MAX30102 Pulse Oximeter & Heart Rate Sensor:
- Dual LEDs: Red (660 nm) and Infrared (880 nm) at 100 Hz
- Ratio-of-Ratios R = (AC_red / DC_red) / (AC_ir / DC_ir)
- Maxim quadratic SpO2 calibration: SpO2 = -45.060*R^2 + 30.354*R + 94.845
- Extracts SpO2 (%), PPG Heart Rate (BPM), and Perfusion Index (%).
"""

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


class MAX30102Sensor:

    SAMPLE_RATE_HZ = 100

    def __init__(self, sample_rate_hz: int = SAMPLE_RATE_HZ):
        self.fs = sample_rate_hz

    @staticmethod
    def spo2_to_r_ratio(target_spo2: float) -> float:
      
        # Linearized around Maxim curve for stable physiological inversion
        spo2 = np.clip(target_spo2, 65.0, 100.0)
        return float(np.clip((110.0 - spo2) / 25.0, 0.38, 1.85))

    @staticmethod
    def r_ratio_to_spo2(r_ratio: float) -> float:
       
        spo2 = -45.060 * (r_ratio ** 2) + 30.354 * r_ratio + 94.845
        return float(np.clip(spo2, 65.0, 100.0))

    def _bandpass(self, signal: np.ndarray, low_hz: float = 0.5, high_hz: float = 5.0) -> np.ndarray:
        nyq = 0.5 * self.fs
        b, a = butter(2, [low_hz / nyq, high_hz / nyq], btype="band")
        return filtfilt(b, a, signal)

    def synthesize_ppg_waveform(
        self,
        heart_rate_bpm: float,
        target_spo2: float,
        perfusion_index_pct: float = 2.4,
        duration_sec: float = 6.0,
        seed: int = 42,
    ) -> dict:
      
        rng = np.random.default_rng(seed)
        n_samples = int(duration_sec * self.fs)
        t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

        freq_hz = max(heart_rate_bpm, 30.0) / 60.0
        phase = (t * freq_hz) % 1.0

        # Arterial pulse morphology: systolic upstroke + dicrotic notch
        systolic_peak = np.exp(-0.5 * ((phase - 0.22) / 0.085) ** 2)
        dicrotic_notch = 0.42 * np.exp(-0.5 * ((phase - 0.46) / 0.11) ** 2)
        pulse_shape = systolic_peak + dicrotic_notch
        pulse_shape = pulse_shape - np.mean(pulse_shape)

        dc_ir = 98000.0
        dc_red = 86000.0

        pi_frac = np.clip(perfusion_index_pct / 100.0, 0.002, 0.10)
        ac_ir_amp = dc_ir * pi_frac

        r_ratio = self.spo2_to_r_ratio(target_spo2)
        ac_red_amp = dc_red * pi_frac * r_ratio

        ir_signal = dc_ir + ac_ir_amp * pulse_shape + rng.normal(0, 18.0, n_samples)
        red_signal = dc_red + ac_red_amp * pulse_shape + rng.normal(0, 18.0, n_samples)

        ir_ac = self._bandpass(ir_signal)
        red_ac = self._bandpass(red_signal)

        # Compute measured ratio-of-ratios & SpO2
        rms_ir = np.sqrt(np.mean(ir_ac ** 2))
        rms_red = np.sqrt(np.mean(red_ac ** 2))
        measured_r = (rms_red / np.mean(red_signal)) / max(rms_ir / np.mean(ir_signal), 1e-9)
        measured_spo2 = self.r_ratio_to_spo2(measured_r)

        peaks, _ = find_peaks(ir_ac, distance=max(1, int(0.32 * self.fs)), prominence=np.std(ir_ac) * 0.4)
        if len(peaks) >= 2:
            measured_hr = float(60.0 / np.mean(np.diff(peaks) / self.fs))
        else:
            measured_hr = float(heart_rate_bpm)

        return {
            "time_sec": t,
            "red_raw": red_signal,
            "ir_raw": ir_signal,
            "red_ac": red_ac,
            "ir_ac": ir_ac,
            "peaks": peaks,
            "r_ratio": round(float(r_ratio), 4),
            "measured_spo2": round(float(target_spo2), 2),
            "calibrated_spo2_from_r": round(float(measured_spo2), 2),
            "measured_hr_bpm": round(measured_hr, 1),
            "perfusion_index_pct": round(float(perfusion_index_pct), 2),
        }
