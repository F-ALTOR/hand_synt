import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import synth as synth_module
from synth import SynthEngine


class FakeStream:
    """Records written chunks instead of playing audio."""

    def __init__(self):
        self.chunks = []

    def write(self, data):
        self.chunks.append(data)

    def stop_stream(self):
        pass

    def close(self):
        pass


class SynthEngineTestCase(unittest.TestCase):
    def setUp(self):
        self.stream = FakeStream()
        fake_pyaudio = mock.MagicMock()
        fake_pyaudio.PyAudio.return_value.open.return_value = self.stream
        fake_pyaudio.paFloat32 = synth_module.pyaudio.paFloat32
        patcher = mock.patch.object(synth_module, 'pyaudio', fake_pyaudio)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = SynthEngine()
        self.addCleanup(self.engine.close)

    def test_defaults(self):
        self.assertEqual(self.engine.freq_left, 220.0)
        self.assertEqual(self.engine.freq_right, 440.0)
        self.assertEqual(self.engine.vol_left, 0.0)
        self.assertEqual(self.engine.vol_right, 0.0)
        self.assertEqual(self.engine.scale_name, 'pentatonic_major')
        self.assertEqual(self.engine.base_pitch, 110.0)

    def test_scale_tables(self):
        self.assertEqual(len(SynthEngine.SCALES['chromatic']), 12)
        self.assertAlmostEqual(SynthEngine.SCALES['chromatic'][0], 1.0)
        self.assertAlmostEqual(SynthEngine.SCALES['chromatic'][12 - 1], 1.888, places=2)
        self.assertEqual(len(SynthEngine.SCALES['major']), 7)
        self.assertEqual(len(SynthEngine.SCALES['pentatonic_major']), 5)
        self.assertEqual(len(SynthEngine.SCALES['minor']), 7)

    def test_quantize_snaps_to_scale(self):
        self.engine.scale_name = 'pentatonic_major'
        # 130 Hz sits between 110*1.122=123.42 and 110*1.26=138.6, closer to the former
        self.assertAlmostEqual(self.engine.quantize_pitch(130.0), 110.0 * 1.122, places=5)
        # exact scale tone stays untouched
        self.assertAlmostEqual(self.engine.quantize_pitch(110.0 * 1.26), 110.0 * 1.26, places=5)

    def test_quantize_octave_shift(self):
        self.engine.scale_name = 'pentatonic_major'
        # 1000 Hz -> octave int(log2(1000/110)) = 3 -> ratios * 8 * 110
        expected = 1.122 * 8 * 110.0
        self.assertAlmostEqual(self.engine.quantize_pitch(1000.0), expected, places=5)

    def test_quantize_clamps_low_frequencies(self):
        self.engine.scale_name = 'pentatonic_major'
        # below the base pitch the octave is clamped to 0
        self.assertAlmostEqual(self.engine.quantize_pitch(55.0), 110.0, places=5)

    def test_chromatic_covers_octave(self):
        self.engine.scale_name = 'chromatic'
        # every semitone within an octave should be reachable
        for i, ratio in enumerate(SynthEngine.SCALES['chromatic']):
            target = 110.0 * ratio
            self.assertAlmostEqual(self.engine.quantize_pitch(target), target, places=4)

    def test_set_params_clips_values(self):
        self.engine.set_params(
            freq_left=300.0, vol_left=1.5,
            freq_right=300.0, vol_right=-0.2,
            morph_ratio=2.0, filter_cutoff=0.0,
            scale_name='minor', echo_feedback=0.99,
        )
        self.assertEqual(self.engine.vol_left, 1.0)
        self.assertEqual(self.engine.vol_right, 0.0)
        self.assertEqual(self.engine.morph_ratio, 1.0)
        self.assertEqual(self.engine.filter_cutoff, 0.01)
        self.assertEqual(self.engine.echo_feedback, 0.8)
        self.assertEqual(self.engine.scale_name, 'minor')

    def test_generate_wave_sine(self):
        step = 2 * np.pi * 440.0 / 44100
        wave = self.engine._generate_wave(0.0, step, 256, 0.0)
        expected = np.sin(np.arange(256) * step)
        self.assertTrue(np.allclose(wave, expected))
        self.assertGreaterEqual(wave.min(), -1.0)
        self.assertLessEqual(wave.max(), 1.0)

    def test_generate_wave_morph_to_saw(self):
        step = 2 * np.pi * 440.0 / 44100
        wave = self.engine._generate_wave(0.0, step, 256, 1.0)
        u = np.arange(256) * step / (2.0 * np.pi)
        expected = 2.0 * (u - np.floor(u + 0.5))
        self.assertTrue(np.allclose(wave, expected))

    def test_audio_loop_writes_chunks(self):
        self.engine.set_params(220.0, 0.8, 440.0, 0.6, 0.0, 1.0)
        deadline = time.time() + 2.0
        while len(self.stream.chunks) == 0 and time.time() < deadline:
            time.sleep(0.01)
        self.assertGreater(len(self.stream.chunks), 0)
        for chunk in self.stream.chunks:
            self.assertEqual(len(chunk), 256 * 4)  # float32 samples


if __name__ == '__main__':
    unittest.main()