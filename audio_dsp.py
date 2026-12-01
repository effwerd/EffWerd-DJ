"""Stateful per-deck EQ, filter, echo, and reverb for the live audio callback."""

from __future__ import annotations

import threading

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


class DeckDSP:
    REVERB_DELAYS = (0.0297, 0.0371, 0.0411, 0.0437)

    def __init__(self, sample_rate):
        self.sample_rate = int(sample_rate)
        self._lock = threading.Lock()
        self._controls = {
            "low_db": 0.0,
            "mid_db": 0.0,
            "high_db": 0.0,
            "filter": 0.0,
            "echo_wet": 0.0,
            "echo_seconds": 0.5,
            "echo_feedback": 0.38,
            "reverb_wet": 0.0,
        }
        self._build_filters()
        self.reset()

    def _build_filters(self):
        rate = max(8000, self.sample_rate)
        self._low_sos = butter(2, 180.0, btype="lowpass", fs=rate, output="sos")
        self._high_sos = butter(2, 5200.0, btype="highpass", fs=rate, output="sos")
        self._filter_sos = None
        self._filter_mode = None
        self._filter_cutoff = 0.0

    def reset(self):
        with self._lock:
            self._low_zi = np.zeros((self._low_sos.shape[0], 2, 2), dtype=np.float64)
            self._high_zi = np.zeros((self._high_sos.shape[0], 2, 2), dtype=np.float64)
            self._filter_zi = None
            self._echo_buffer = np.zeros((max(2, self.sample_rate * 4), 2), dtype=np.float32)
            self._echo_write = 0
            self._reverb_buffers = [
                np.zeros((max(2, int(self.sample_rate * delay)), 2), dtype=np.float32)
                for delay in self.REVERB_DELAYS
            ]
            self._reverb_writes = [0] * len(self._reverb_buffers)

    def set_controls(self, *, low_db=0.0, mid_db=0.0, high_db=0.0,
                     filter=0.0, echo_wet=0.0, echo_seconds=0.5,
                     echo_feedback=0.38, reverb_wet=0.0):
        values = {
            "low_db": max(-24.0, min(6.0, float(low_db))),
            "mid_db": max(-24.0, min(6.0, float(mid_db))),
            "high_db": max(-24.0, min(6.0, float(high_db))),
            "filter": max(-1.0, min(1.0, float(filter))),
            "echo_wet": max(0.0, min(1.0, float(echo_wet))),
            "echo_seconds": max(0.04, min(3.8, float(echo_seconds))),
            "echo_feedback": max(0.0, min(0.82, float(echo_feedback))),
            "reverb_wet": max(0.0, min(1.0, float(reverb_wet))),
        }
        with self._lock:
            self._controls.update(values)

    def _filter(self, samples, position):
        if abs(position) < 0.002:
            self._filter_zi = None
            self._filter_mode = None
            return samples

        mode = "lowpass" if position < 0 else "highpass"
        magnitude = abs(position)
        cutoff = (
            18000.0 / (100.0 ** magnitude)
            if mode == "lowpass"
            else 20.0 * (600.0 ** magnitude)
        )
        cutoff = max(25.0, min(self.sample_rate * 0.45, cutoff))
        if (self._filter_sos is None or mode != self._filter_mode
                or abs(cutoff - self._filter_cutoff) > 80.0):
            self._filter_sos = butter(
                2, cutoff, btype=mode, fs=self.sample_rate, output="sos")
            if mode != self._filter_mode or self._filter_zi is None:
                self._filter_zi = (
                    sosfilt_zi(self._filter_sos)[:, None, :]
                    * samples[0][None, :, None]
                )
            self._filter_mode = mode
            self._filter_cutoff = cutoff
        filtered, self._filter_zi = sosfilt(
            self._filter_sos, samples, axis=0, zi=self._filter_zi)
        return filtered.astype(np.float32, copy=False)

    def _echo(self, samples, wet, delay_seconds, feedback):
        if wet <= 0.0001:
            return samples
        count = len(samples)
        size = len(self._echo_buffer)
        positions = (self._echo_write + np.arange(count)) % size
        delay = min(size - 1, max(1, int(round(delay_seconds * self.sample_rate))))
        reads = (positions - delay) % size
        delayed = self._echo_buffer[reads].copy()
        self._echo_buffer[positions] = samples + delayed * feedback
        self._echo_write = int((self._echo_write + count) % size)
        return samples * (1.0 - wet) + delayed * wet

    def _reverb(self, samples, wet):
        if wet <= 0.0001:
            return samples
        count = len(samples)
        tails = np.zeros_like(samples)
        for index, buffer in enumerate(self._reverb_buffers):
            size = len(buffer)
            write = self._reverb_writes[index]
            for offset in range(0, count, size):
                length = min(size, count - offset)
                positions = (write + np.arange(length)) % size
                delayed = buffer[positions].copy()
                buffer[positions] = samples[offset:offset + length] + delayed * 0.72
                tails[offset:offset + length] += delayed
                write = (write + length) % size
            self._reverb_writes[index] = write
        return samples * (1.0 - wet * 0.55) + tails * (wet * 0.55 / len(self._reverb_buffers))

    def process(self, samples):
        if samples.size == 0:
            return samples
        with self._lock:
            controls = dict(self._controls)
            if (
                controls["low_db"] == 0.0
                and controls["mid_db"] == 0.0
                and controls["high_db"] == 0.0
                and abs(controls["filter"]) < 0.002
                and controls["echo_wet"] <= 0.0001
                and controls["reverb_wet"] <= 0.0001
            ):
                return samples
            low, self._low_zi = sosfilt(
                self._low_sos, samples, axis=0, zi=self._low_zi)
            high, self._high_zi = sosfilt(
                self._high_sos, samples, axis=0, zi=self._high_zi)
            mid = samples - low - high
            low_gain = 10.0 ** (controls["low_db"] / 20.0)
            mid_gain = 10.0 ** (controls["mid_db"] / 20.0)
            high_gain = 10.0 ** (controls["high_db"] / 20.0)
            output = (
                low * low_gain + mid * mid_gain + high * high_gain
            ).astype(np.float32, copy=False)
            output = self._filter(output, controls["filter"])
            output = self._echo(
                output, controls["echo_wet"], controls["echo_seconds"],
                controls["echo_feedback"])
            output = self._reverb(output, controls["reverb_wet"])
            return np.nan_to_num(output, copy=False).astype(np.float32, copy=False)
