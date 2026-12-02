"""Tests for the scalar ABACUS CUBE averaging command."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cube_manipulator import average_profile, read_gaussian_cube


SCRIPT = Path(__file__).resolve().parents[1] / "cube_manipulator.py"


def cube(values, steps=None):
    nx, ny, nz = values.shape
    return {"data": values.ravel(), "nx": nx, "ny": ny, "nz": nz,
            "natom": 1, "R": np.eye(3) if steps is None else steps}


class CubeAverageTest(unittest.TestCase):
    def test_three_axes_and_cell_lengths(self):
        values = np.arange(24.).reshape(2, 3, 4)
        steps = [[0, 2, 0], [3, 4, 0], [2, 1, 2]]
        for axis, dim, spacing in zip("abc", range(3), (2, 5, 3)):
            with self.subTest(axis=axis):
                profile = average_profile(cube(values, steps), axis, points=1)
                np.testing.assert_allclose(profile[:, 0], np.arange(values.shape[dim]) * spacing)
                np.testing.assert_allclose(profile[:, 1], np.moveaxis(values, dim, 0).mean(axis=(1, 2)))

    def test_fourier_interpolation_of_odd_even_and_singleton_grids(self):
        for n in (1, 4, 5):
            with self.subTest(n=n):
                harmonic = n // 2
                values = np.cos(2 * np.pi * harmonic * np.arange(n) / n)
                profile = average_profile(cube(values.reshape(1, 1, n)), "c", points=13)
                expected = np.cos(2 * np.pi * harmonic * np.arange(13) / 13)
                np.testing.assert_allclose(profile[:, 0], np.arange(13) * n / 13)
                np.testing.assert_allclose(profile[:, 1], expected, atol=1e-14)

    def test_periodic_windows_against_direct_sums(self):
        values = np.array([1., -2., 4., 8., 16., -32., 64.])
        grid = cube(values.reshape(1, 1, -1))
        for window, width in ((1, 1), (2, 2), (3.8, 3), (4, 4), (5, 5), (6, 6), (7, 7)):
            with self.subTest(window=window):
                profile = average_profile(grid, "c", window)
                expected = np.zeros(values.size)
                for j in range(-(width // 2), width // 2 + 1):
                    weight = 0.5 if 2 * abs(j) == width else 1.
                    expected += weight * np.roll(values, j)
                np.testing.assert_allclose(profile[:, 2], expected / width)

    def test_decimal_period_and_distant_outliers(self):
        grid = cube(np.arange(25.).reshape(1, 1, 25), np.diag([1., 1., .3068]))
        np.testing.assert_allclose(average_profile(grid, "c", 7.67)[:, 2], 12.)
        values = np.ones(19)
        values[0] = 1e16
        grid = cube(values.reshape(1, 1, -1))
        np.testing.assert_array_equal(average_profile(grid, "c", 1)[:, 2], values)
        np.testing.assert_allclose(average_profile(grid, "c", 4)[4:16, 2], 1.)

    def test_window_and_grid_errors(self):
        grid = cube(np.ones((2, 3, 4)))
        for value in (0, .25, 4.001, float("nan"), float("inf")):
            with self.subTest(window=value), self.assertRaises(ValueError):
                average_profile(grid, "c", value)
        with self.assertRaises(ValueError):
            average_profile(grid, "c", points=-1)
        with self.assertRaises(ValueError):
            average_profile(dict(grid, data=grid["data"][:-1]), "a")
        with self.assertRaises(ValueError):
            average_profile(dict(grid, nz=-4), "c")
        with self.assertRaises(ValueError):
            average_profile(dict(grid, R=np.zeros((3, 3))), "a")

    def test_cli_streams_all_axes_across_block_and_plane_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "long-line.cube"
            out = Path(tmp) / "profile.dat"
            # One line with no final newline. A plane normal to a is larger than
            # a read block, and blocks can split both numbers and planes.
            values = np.random.default_rng(472).normal(size=(3, 81, 97))
            header = "test\nlong line\n0 4 5 6\n3 2 0 0\n81 0 1 1\n97 0 0 1\n"
            inp.write_text(header + "\t".join(f"{v:.12e}" for v in values.ravel()))
            grid = read_gaussian_cube(inp)
            for axis in "abc":
                with self.subTest(axis=axis):
                    cmd = [sys.executable, str(SCRIPT), "-i", str(inp), "-o", str(out),
                           "--average", axis, "--points", "128", "--window", "2.5"]
                    subprocess.run(cmd, check=True)
                    expected = average_profile(grid, axis, window=2.5, points=128)
                    np.testing.assert_allclose(np.loadtxt(out), expected, rtol=1e-12, atol=1e-14)

    def test_cli_checks_complete_scalar_frame_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "test.cube"
            out = Path(tmp) / "profile.dat"
            out.write_text("previous profile")
            header = "test\nscalar\n0 0 0 0\n1 1 0 0\n1 0 1 0\n2 0 0 1\n"
            cmd = [sys.executable, str(SCRIPT), "-i", str(inp), "-o", str(out), "--average", "a"]
            for body, reason in (("", "exactly one scalar"), ("1.0", "exactly one scalar"),
                                 ("1.0 2.0 3.0", "exactly one scalar"),
                                 ("1.0 bad", "could not convert string to float")):
                with self.subTest(body=body):
                    inp.write_text(header + body)
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(reason, result.stderr)
                    self.assertEqual(out.read_text(), "previous profile")
            # A corrupt count must not reserve a profile larger than this file.
            for count in ("1e12", "1e100"):
                with self.subTest(count=count):
                    inp.write_text(header.replace("1 1 0 0", f"{count} 1 0 0") + "1.0 2.0")
                    result = subprocess.run(cmd, capture_output=True, text=True)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("exactly one scalar", result.stderr)
                    self.assertEqual(out.read_text(), "previous profile")
            inp.write_text(header + "1.0 2.0")
            subprocess.run(cmd, check=True)
            np.testing.assert_allclose(np.loadtxt(out), [0.0, 1.5])

    def test_cli_writes_profile_and_keeps_legacy_sum(self):
        with tempfile.TemporaryDirectory() as tmp:
            inp = Path(tmp) / "potes.cube"
            out = Path(tmp) / "profile.dat"
            inp.write_text("ABACUS test\nscalar\n1 4 5 6\n2 1 0 0\n2 0 1 0\n"
                           "4 0 0.6 0.8\n1 1 4 5 6\n"
                           "0 1 2\n3 4 5 6 7 8\n9 10 11 12 13 14 15\n")
            grid = read_gaussian_cube(inp)
            self.assertEqual(grid["origin"], (4, 5, 6))
            cmd = [sys.executable, str(SCRIPT), "-i", str(inp), "-o", str(out)]
            subprocess.run(cmd + ["--average", "c", "--window", "2", "--points", "8"], check=True)
            self.assertIn("distance_bohr planar_average macroscopic_average", out.read_text().splitlines()[0])
            table = np.loadtxt(out)
            self.assertEqual(table.shape, (8, 3))
            np.testing.assert_allclose(table[::2, 1], [6, 7, 8, 9])
            np.testing.assert_allclose(table[:, 0], np.arange(8) * .5)
            subprocess.run(cmd + ["--p1d", "z"], check=True)
            np.testing.assert_allclose(np.loadtxt(out)[:, 1], [24, 28, 32, 36])
            for args in (["--window", "1"], ["--average", "c", "--p1d", "z"]):
                result = subprocess.run(cmd + args, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--average", result.stderr)
