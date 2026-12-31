import copy
import os
import shutil
import types
import unittest
from pathlib import Path
from unittest import mock

from metabolix import pipeline
from metabolix.config import DEFAULT_CONFIG, ConfigError, validate_config
from metabolix.multi_start_fit import STARTS, TESTED_FSL_MRS, best_neighbour, interface_problems, select_start


class SelectionTests(unittest.TestCase):
    def test_lowest_error_wins_and_ties_keep_the_earlier_start(self):
        nan = float("nan")
        for errors, expected in (
            ((2.0, 1.0, 3.0), "own"), ((2.0, 3.0, 1.0), "neighbour"), ((1.0, 1.0, 1.0), "grid_mean"),
            ((2.0, 1.0, 1.0), "own"), ((1.0, nan, None), "grid_mean"), ((None, None, 1.0), "neighbour"),
        ):
            self.assertEqual(select_start(dict(zip(STARTS, errors))), expected)

    def test_neighbour_is_adjacent_in_plane_and_order_independent(self):
        errors = {(5, 5, 0): 0.01, (5, 6, 0): 0.4, (4, 4, 0): 0.2, (6, 6, 0): 0.2, (6, 5, 1): 0.1, (5, 7, 0): 0.1, (4, 5, 0): float("nan")}
        self.assertEqual(best_neighbour((5, 5, 0), errors), (4, 4, 0))
        self.assertEqual(best_neighbour((5, 5, 0), dict(reversed(errors.items()))), (4, 4, 0))
        self.assertIsNone(best_neighbour((15, 15, 0), errors))


class CommandTests(unittest.TestCase):
    def command(self, start):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["fit"]["start"] = start
        with mock.patch.object(pipeline, "_fsl_python", return_value=Path("/fsl/python3")):
            return pipeline._fit_command("fsl_mrsi", *map(Path, ("d", "b", "m", "o")), config)

    def test_default_is_plain_fsl_mrsi_and_the_wrapper_keeps_its_arguments(self):
        self.assertEqual(DEFAULT_CONFIG["fit"]["start"], "grid_mean")
        plain, wrapped = self.command("grid_mean"), self.command("best_of_three")
        self.assertEqual(plain[0], "fsl_mrsi")
        self.assertEqual((wrapped[:2], wrapped[3]), (["/fsl/python3", "-I"], "best_of_three"))
        self.assertTrue(Path(wrapped[2]).is_file())
        self.assertEqual(wrapped[4:], plain[1:])

    def test_metropolis_hastings_is_refused(self):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config["fit"].update(start="own", algorithm="MH")
        with self.assertRaises(ConfigError):
            validate_config(config)


def fake_cli():
    cli = types.ModuleType("cli")
    exec("def runvoxel(mrs_in, args, Fitargs, echotime, repetition_time): pass\n"
         "def _slow_fit_logs_from_results(results): pass\n"
         "def _get_concentration_or_nan(result, scaling, metab): pass\n"
         "def main(): return _slow_fit_logs_from_results([runvoxel])\n", vars(cli))
    return cli


class InterfaceTests(unittest.TestCase):
    def problems(self, version=TESTED_FSL_MRS[0], cli=None, voxels=None, fit=lambda mrs, x0, capture_minimize_output: None):
        return interface_problems(version, cli or fake_cli(), voxels or type("MRSI", (), {"__iter__": None}), fit)

    def test_only_the_tested_version_and_interface_are_accepted(self):
        self.assertEqual(self.problems(), [])
        self.assertIn("not a tested version", self.problems(version="3.1.0")[0])
        self.assertIn("x0", self.problems(fit=lambda mrs, capture_minimize_output: None)[0])
        self.assertIn("__iter__", self.problems(voxels=type("MRSI", (), {}))[0])
        changed, unused = fake_cli(), fake_cli()
        changed.runvoxel = lambda voxel, options: None
        unused.main = lambda: None
        self.assertIn("runvoxel has parameters", self.problems(cli=changed)[0])
        self.assertEqual(len(self.problems(cli=unused)), 2)

    def test_installed_fsl_mrs(self):
        """Fails when the installed FSL-MRS is untested or changed; set METABOLIX_FSL_MRSI to choose it."""
        executable = os.environ.get("METABOLIX_FSL_MRSI") or shutil.which("fsl_mrsi")
        if not executable:
            self.skipTest("fsl_mrsi not found")
        pipeline._check_fit_start(executable)


if __name__ == "__main__":
    unittest.main()
