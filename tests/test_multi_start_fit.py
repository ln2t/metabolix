import copy
import unittest
from pathlib import Path
from unittest import mock

from metabolix import pipeline
from metabolix.config import DEFAULT_CONFIG, ConfigError, validate_config
from metabolix.multi_start_fit import STARTS, best_neighbour, select_start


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


if __name__ == "__main__":
    unittest.main()
