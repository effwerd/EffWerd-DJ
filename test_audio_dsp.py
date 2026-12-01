import unittest

import numpy as np

from audio_dsp import DeckDSP


class DeckDspTests(unittest.TestCase):
    def test_neutral_controls_leave_audio_unchanged(self):
        samples = np.zeros((512, 2), dtype=np.float32)
        samples[0] = 0.5
        self.assertIs(DeckDSP(44100).process(samples), samples)

    def test_low_eq_reduces_low_frequency_energy(self):
        sample_rate = 44100
        time_axis = np.arange(sample_rate // 4) / sample_rate
        samples = np.repeat(
            np.sin(2.0 * np.pi * 80.0 * time_axis).astype(np.float32)[:, None],
            2,
            axis=1,
        )
        dsp = DeckDSP(sample_rate)
        dsp.set_controls(low_db=-12.0)
        output = dsp.process(samples)
        self.assertLess(float(np.sqrt(np.mean(output ** 2))), 0.5)

    def test_echo_and_reverb_remain_finite(self):
        dsp = DeckDSP(44100)
        dsp.set_controls(echo_wet=0.4, reverb_wet=0.3)
        impulse = np.zeros((4096, 2), dtype=np.float32)
        impulse[0] = 1.0
        output = dsp.process(impulse)
        self.assertEqual(output.shape, impulse.shape)
        self.assertTrue(np.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
