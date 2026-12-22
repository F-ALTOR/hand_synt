"""Two-voice synthesizer engine.

Renders sine/saw morphed oscillators with a feedback delay and a one-pole
low-pass filter on a background thread, and pushes 256-sample float32 chunks
to PyAudio. Incoming frequencies are quantized to the selected scale.
"""

import numpy as np
import pyaudio
import threading


class SynthEngine:
    # Scale ratios relative to the base pitch (semitone steps, rounded).
    SCALES = {
        'chromatic': [round(2 ** (i / 12), 3) for i in range(12)],
        'major': [1.0, 1.122, 1.26, 1.335, 1.498, 1.682, 1.888],
        'pentatonic_major': [1.0, 1.122, 1.26, 1.498, 1.682],
        'minor': [1.0, 1.122, 1.189, 1.335, 1.498, 1.587, 1.782],
    }

    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.sample_rate = 44100
        self.stream = self.p.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=256,
        )

        self.freq_left = 220.0
        self.freq_right = 440.0
        self.vol_left = 0.0
        self.vol_right = 0.0
        self.morph_ratio = 0.0
        self.filter_cutoff = 1.0

        self.scale_name = 'pentatonic_major'
        self.base_pitch = 110.0
        self.echo_delay = 0.3
        self.echo_feedback = 0.4

        self.running = True
        self.phase_left = 0.0
        self.phase_right = 0.0
        self.lock = threading.Lock()

        # state for the one-pole low-pass filter
        self.f_low = 0.0

        # 1.5 seconds of feedback delay
        self.delay_buffer_size = int(self.sample_rate * 1.5)
        self.delay_buffer = np.zeros(self.delay_buffer_size, dtype=np.float32)
        self.delay_write_ptr = 0

        self.thread = threading.Thread(target=self._audio_loop, daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ #
    #  Parameters
    # ------------------------------------------------------------------ #

    def quantize_pitch(self, raw_freq):
        """Snap a frequency to the nearest note of the current scale."""
        scale = self.SCALES.get(self.scale_name, [1.0])
        octave = max(0, int(np.log2(raw_freq / self.base_pitch)))
        target_ratios = np.array(scale) * (2 ** octave) * self.base_pitch
        closest_idx = np.argmin(np.abs(target_ratios - raw_freq))
        return target_ratios[closest_idx]

    def set_params(self, freq_left, vol_left, freq_right, vol_right,
                   morph_ratio, filter_cutoff,
                   scale_name='pentatonic_major', echo_feedback=0.4):
        """Update all voice parameters. Values are clipped to safe ranges."""
        with self.lock:
            self.freq_left = self.quantize_pitch(freq_left)
            self.vol_left = np.clip(vol_left, 0.0, 1.0)
            self.freq_right = self.quantize_pitch(freq_right)
            self.vol_right = np.clip(vol_right, 0.0, 1.0)
            self.morph_ratio = np.clip(morph_ratio, 0.0, 1.0)
            self.filter_cutoff = np.clip(filter_cutoff, 0.01, 1.0)
            self.scale_name = scale_name
            self.echo_feedback = np.clip(echo_feedback, 0.0, 0.8)

    # ------------------------------------------------------------------ #
    #  Audio rendering
    # ------------------------------------------------------------------ #

    def _generate_wave(self, phase, step, count, morph):
        """Generate `count` samples starting at `phase`, morphing sine -> saw."""
        t = np.arange(count)
        phases = phase + t * step

        sine_wave = np.sin(phases)

        u = phases / (2.0 * np.pi)
        saw_wave = 2.0 * (u - np.floor(u + 0.5))

        return (1.0 - morph) * sine_wave + morph * saw_wave

    def _audio_loop(self):
        while self.running:
            with self.lock:
                fl = self.freq_left
                vl = self.vol_left
                fr = self.freq_right
                vr = self.vol_right
                morph = self.morph_ratio
                cutoff = self.filter_cutoff
                feedback = self.echo_feedback
                delay_samples = int(self.sample_rate * self.echo_delay)

            step_l = 2 * np.pi * fl / self.sample_rate
            wave_l = self._generate_wave(self.phase_left, step_l, 256, morph) * vl
            self.phase_left = (self.phase_left + 256 * step_l) % (2 * np.pi)

            step_r = 2 * np.pi * fr / self.sample_rate
            wave_r = self._generate_wave(self.phase_right, step_r, 256, morph) * vr
            self.phase_right = (self.phase_right + 256 * step_r) % (2 * np.pi)

            mixed = (wave_l + wave_r) * 0.25

            # feedback delay
            output_chunk = np.zeros(256, dtype=np.float32)
            for i in range(256):
                read_ptr = (self.delay_write_ptr - delay_samples + i) % self.delay_buffer_size
                delayed_val = self.delay_buffer[read_ptr]
                val = mixed[i] + delayed_val * feedback
                self.delay_buffer[self.delay_write_ptr] = val
                self.delay_write_ptr = (self.delay_write_ptr + 1) % self.delay_buffer_size
                output_chunk[i] = val

            # one-pole low-pass filter
            filtered = np.zeros_like(output_chunk)
            alpha = np.clip(cutoff * 0.4, 0.01, 1.0)
            prev_y = self.f_low
            for i in range(256):
                prev_y = prev_y + alpha * (output_chunk[i] - prev_y)
                filtered[i] = prev_y
            self.f_low = prev_y

            samples = filtered.astype(np.float32).tobytes()
            self.stream.write(samples)

    def close(self):
        self.running = False
        self.thread.join()
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()