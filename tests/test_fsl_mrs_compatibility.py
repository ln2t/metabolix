import csv
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

from metabolix import reporting, validation
from metabolix.discovery import MRSInput
from metabolix.execution import _without_progress_bars, version_warning
from metabolix.output_layout import OutputLayout
from metabolix.pipeline import _load_not_converged, _publish_fsl_maps, _write_qc_table

ITEM = MRSInput(Path("sub-01_mrs.nii.gz"), None, {"sub": "01"}, True)
QC = {"qc": {"max_crlb_percent": None, "min_snr": None, "max_linewidth_hz": None}}


def save_map(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(values, dtype=np.float32), np.eye(4)), str(path))


class VersionTests(unittest.TestCase):
    def test_only_supported_versions_are_silent(self):
        for version in ("3.0.0", "3.0.2", "FSL-MRS 3.0.2", "4.1"):
            self.assertIsNone(version_warning(version))
        for version in ("2.4.10", "2.5.0", "fsl_mrsi 2.4.17"):
            self.assertIn("older than 3.0.0", version_warning(version))
        self.assertIn("Could not determine", version_warning("unreported"))


class ProgressBarTests(unittest.TestCase):
    def test_progress_is_dropped_and_messages_are_kept(self):
        text = "\r  0%|          | 0/6 [00:00<?, ?fit/s]\r100%|####| 6/6 [00:06<00:00,  1.07s/fit]\nUserWarning: 50% done\n"
        self.assertEqual(_without_progress_bars(text), "UserWarning: 50% done")


class RuntimeTests(unittest.TestCase):
    def test_figures_find_python_behind_fsl_wrappers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            wrapper = root / "share/fsl/bin/fsl_mrsi"
            python = root / "bin/python3"
            for path in (wrapper, python):
                path.parent.mkdir(parents=True)
                path.write_text("#!/bin/sh\n")
                path.chmod(path.stat().st_mode | stat.S_IXUSR)
            self.assertEqual(reporting._fsl_python(str(wrapper)), python)

    def test_basis_metadata_survives_notices(self):
        result = mock.Mock(returncode=0, stdout='Found duplicate basis name "Gly".\n{"component_count": 2}\n', stderr="")
        with mock.patch.object(validation, "_fsl_python", return_value=Path(sys.executable)), \
                mock.patch.object(validation.subprocess, "run", return_value=result):
            self.assertEqual(validation.inspect_basis(Path("b"), 1250.0, 8, "fsl_mrsi"), {"component_count": 2})


class ConvergenceTests(unittest.TestCase):
    def test_failed_fits_are_flagged_but_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            fit = Path(folder)
            self.assertFalse(_load_not_converged(fit, (2, 1, 1)).any())
            save_map(fit / "qc/fit_failed.nii.gz", [[[1]], [[0]]])
            failed = _load_not_converged(fit, (2, 1, 1))
            table = fit / "sub-01_voxelqc.tsv"
            shape = (2, 1, 1)
            _write_qc_table(table, ITEM, np.ones(shape, bool), np.full(shape, "", object), "original",
                            "fit_completed", {"raw_fit_NAA": np.ones(shape)}, QC, failed)
            with table.open(newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([row["qc_flags"] for row in rows], ["fit_not_converged", ""])
            self.assertEqual([row["status"] for row in rows], ["fit_completed"] * 2)
            self.assertEqual([row["raw_fit_NAA"] for row in rows], ["1.0", "1.0"])


class MapLayoutTests(unittest.TestCase):
    def test_maps_are_sorted_by_branch_then_metric(self):
        with tempfile.TemporaryDirectory() as folder:
            layout = OutputLayout(Path(folder) / "out", ITEM)
            for branch in ("original", "waterremoved"):
                fit = Path(folder) / branch
                for name in ("concs/raw/NAA", "concs/internal/NAA", "uncertainties/NAA_sd",
                             "qc/NAA_snr", "qc/NAA_fwhm", "qc/fit_failed"):
                    save_map(fit / f"{name}.nii.gz", [[[1.0]]])
                results = _publish_fsl_maps(layout, branch, fit)
                self.assertTrue(all(Path(entry["path"]).is_file() for entry in results))
            found = sorted(path.parent.relative_to(layout.map_dir).as_posix() for path in layout.map_dir.rglob("*.nii.gz"))
            metrics = ("crlb", "internal-ratio", "linewidth", "raw-amplitude", "snr")
            self.assertEqual(found, [f"{branch}/{metric}" for branch in ("original", "water-removed") for metric in metrics])
            self.assertEqual(len(list(layout.map_dir.rglob("*.json"))), 10)
            self.assertEqual([path for path in layout.map_dir.iterdir() if path.is_file()], [])


if __name__ == "__main__":
    unittest.main()
