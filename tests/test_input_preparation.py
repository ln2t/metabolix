import copy
import logging
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np

from metabolix.config import DEFAULT_CONFIG, ConfigError, load_config, validate_config
from metabolix.pipeline import _load_metric_maps
from metabolix.validation import ValidatedInput, prepare_finite_copy, sign_alternation, signal_scale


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

    def test_shipped_profiles_load(self):
        folder = Path(__file__).parents[1] / "config"
        self.assertEqual(load_config(folder / "default.yaml", {}), DEFAULT_CONFIG)
        profile = load_config(folder / "ge_mrsi_spec2nii_te144.yaml", {})
        self.assertEqual((profile["processing"]["sign_alternation"], profile["fit"]["start"]), ("on", "best_of_three"))
        self.assertEqual(load_config(folder / "ge_press_te144.yaml", {})["fit"]["start"], "grid_mean")


class ScaleTests(unittest.TestCase):
    def test_auto_is_a_lossless_power_of_two(self):
        data = smooth_grid() * np.float32(8.3e8)
        factor = signal_scale(data, "auto")
        self.assertEqual(np.log2(factor) % 1, 0)
        self.assertTrue(1 <= np.abs(data * factor).max() < 2)
        np.testing.assert_array_equal((data * factor).astype(np.complex64) / factor, data)
        self.assertEqual((signal_scale(data, "off"), signal_scale(data, 1e-8), signal_scale(data * 0, "auto")), (1.0, 1e-8, 1.0))

    def test_the_factor_is_recorded_and_the_source_is_untouched(self):
        data = smooth_grid() * np.float32(8.3e8)
        data[0, 0] = np.nan
        source, valid = data.copy(), np.isfinite(data).all(axis=-1)
        validated = ValidatedInput(nib.Nifti1Image(data, np.eye(4)), {}, data, valid, np.full(valid.shape, "", object), None, [])
        with tempfile.TemporaryDirectory() as folder:
            record = prepare_finite_copy(validated, Path(folder) / "clean.nii.gz", "off", 1e-8)
            written = np.asarray(nib.load(str(Path(folder) / "clean.nii.gz")).dataobj)
        self.assertEqual((record["signal_scale_factor"], written.dtype), (1e-8, np.dtype(np.complex64)))
        self.assertFalse(written[0, 0].any())
        np.testing.assert_allclose(written[valid], source[valid] * 1e-8, rtol=1e-6)
        np.testing.assert_array_equal(data, source)

    def test_only_raw_amplitudes_return_to_input_units(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in ("concs/raw/NAA", "concs/internal/NAA"):
                path = Path(folder) / f"{name}.nii.gz"
                path.parent.mkdir(parents=True)
                nib.save(nib.Nifti1Image(np.full((2, 2, 1), 3.0, np.float32), np.eye(4)), str(path))
            logger = logging.getLogger("test-scale")
            logger.disabled = True
            maps = _load_metric_maps(Path(folder), (2, 2, 1), Path(folder) / "none", DEFAULT_CONFIG, logger, 0.25)
        self.assertEqual((maps["raw_fit_NAA"][0, 0, 0], maps["internal_reference_ratio_NAA"][0, 0, 0]), (12.0, 3.0))


if __name__ == "__main__":
    unittest.main()
