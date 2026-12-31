import copy
import unittest

import numpy as np

from metabolix.config import DEFAULT_CONFIG, ConfigError, validate_config
from metabolix.validation import sign_alternation


def smooth_grid(shape=(6, 8, 1)):
    """FIDs with a smooth phase, as in a centred reconstruction."""
    i, j, _ = np.indices(shape)
    return (np.exp(0.2j * (i + j))[..., None] * np.exp(-np.arange(32) / 10.0)).astype(np.complex64)


def uncentred(data):
    i, j, _ = np.indices(data.shape[:3])
    return (data * ((-1.0) ** (i + j))[..., None]).astype(np.complex64)


class SignAlternationTests(unittest.TestCase):
    def test_an_uncentred_fft_alternates_on_even_axes_only(self):
        for points, alternates in ((22, True), (21, False)):
            kspace = np.random.default_rng(0).normal(size=points)
            ratio = np.fft.fftshift(np.fft.fft(kspace)) / np.fft.fftshift(np.fft.fft(np.fft.ifftshift(kspace)))
            self.assertEqual(np.allclose(ratio, ratio[0] * (-1.0) ** np.arange(points)), alternates)

    def test_off_reports_and_never_changes_the_data(self):
        data = uncentred(smooth_grid())
        result, record = sign_alternation(data, "off")
        np.testing.assert_array_equal(result, data)
        self.assertEqual((record["suspected_axes"], record["corrected_axes"]), (["i", "j"], []))
        self.assertEqual(sign_alternation(smooth_grid(), "off")[1]["suspected_axes"], [])

    def test_on_restores_a_non_square_grid_exactly(self):
        clean = smooth_grid()
        result, record = sign_alternation(uncentred(clean), "on")
        np.testing.assert_array_equal(result, clean)
        self.assertEqual(record["corrected_axes"], ["i", "j"])

    def test_on_refuses_odd_axes_and_centred_data(self):
        with self.assertRaisesRegex(ValueError, "odd number"):
            sign_alternation(uncentred(smooth_grid((5, 8, 1))), "on")
        with self.assertRaisesRegex(ValueError, "already agree"):
            sign_alternation(smooth_grid(), "on")

    def test_configuration(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        self.assertEqual(config["processing"]["sign_alternation"], "off")
        config["processing"].update(sign_alternation="on", coil_reference="reference.nii.gz")
        with self.assertRaises(ConfigError):
            validate_config(config)


if __name__ == "__main__":
    unittest.main()
