"""Smoke tests of the documented direct-script commands and output handling."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples._common import REPOSITORY_ROOT, output_directory
from examples.calibration_demo import gaussian_sample
from examples.gaussian_costs import GaussianModel


class ExampleInterfaceTests(unittest.TestCase):
    def test_exact_score_sampling_is_reproducible(self):
        lengths, coefficients, _ = GaussianModel().interval_scores(4)
        S, X = gaussian_sample(np.random.default_rng(17), 10, lengths, coefficients, 0.0)
        S_again, X_again = gaussian_sample(np.random.default_rng(17), 10, lengths, coefficients, 0.0)
        np.testing.assert_array_equal(S, S_again)
        np.testing.assert_array_equal(X, X_again)
        np.testing.assert_allclose(X, (S / np.sqrt(lengths)) @ coefficients, atol=1e-14)

    def test_reference_outputs_are_protected(self):
        protected = REPOSITORY_ROOT / "experiments" / "low_dimensional" / "reference" / "example_outputs"
        with self.assertRaises(ValueError):
            output_directory(protected)

    def test_work_directory_environment_selects_default_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(os.environ, {"GOCE_WORKDIR": temporary}):
                self.assertEqual(output_directory(), Path(temporary).resolve() / "examples")

    def test_direct_script_commands_write_to_requested_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            commands = [
                ["examples/gaussian_costs.py", "--no-plot"],
                ["examples/calibration_demo.py", "--no-plot", "--fit-paths", "1800",
                 "--calibration-paths", "4000", "--test-pairs", "6000",
                 "--certificate-pairs", "6000", "--basis-intervals", "4"],
            ]
            for command in commands:
                completed = subprocess.run(
                    [sys.executable, *command, "--output-dir", str(destination)],
                    cwd=REPOSITORY_ROOT, text=True, capture_output=True, timeout=60,
                )
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
            analytic = json.loads((destination / "gaussian_costs.json").read_text())
            demonstration = json.loads((destination / "calibration_demo.json").read_text())
            self.assertEqual(len(analytic["indicator_goals"]), 3)
            self.assertTrue((destination / "gaussian_indicator_costs.csv").is_file())
            self.assertIn("not_paper_results", demonstration["kind"])
            roles = demonstration["sample_roles"]
            self.assertEqual(set(roles), set("ABCD"))
            self.assertEqual(len({tuple(item["spawn_key"]) for item in roles.values()}), 4)
            self.assertEqual(demonstration["test_requested"]["N"], 6000)
            self.assertEqual(demonstration["test_margin"]["N"], 6000)
            self.assertAlmostEqual(demonstration["calibration_requested"]["delta"], 0.1)
            self.assertAlmostEqual(demonstration["calibration_margin"]["delta"], 0.15)


if __name__ == "__main__":
    unittest.main()
