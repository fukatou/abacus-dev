"""Read back a full periodic BXSF exported through the public command."""

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from abacus_plot.bxsf import read_bands


class BxsfTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.band = root / "bands2.txt"
        self.log = root / "running_scf.log"
        self.kpoints = root / "KPT.info"
        self.output = root / "fermi.bxsf"
        self.mesh = (2, 2, 3)

        self.log.write_text("Lattice constant (Angstrom) = 4\n"
                            "Reciprocal vectors: (Cartesian coordinate: in unit of 2 pi/a_0)\n"
                            "1 0 0\n0.25 2 0\n0 0 3\n#FERMI ENERGY# 0 4 eV # up, down\n")
        direct = list(np.ndindex(2, 2, 2))
        points = list(np.ndindex(self.mesh))
        lines = ["nkstot now = 8", "K-POINTS DIRECT COORDINATES",
                 "KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT"]
        for k, (a, b, c) in reversed(list(enumerate(direct, 1))):
            lines.append(f"{k} {a/2:.8f} {b/2:.8f} {c/3:.8f} 0.125")
        lines += ["nkstot = 12 ibzkpt", "K-POINTS REDUCTION ACCORDING TO SYMMETRY",
                  "KPT DIRECT_X DIRECT_Y DIRECT_Z IBZ DIRECT_X DIRECT_Y DIRECT_Z"]
        for k, (a, b, c) in enumerate(points, 1):
            representative_c = min(c, 3 - c)
            rep = direct.index((a, b, representative_c)) + 1
            lines.append(f"{k} {a/2:.8f} {b/2:.8f} {c/3:.8f} {rep} {a/2:.8f} {b/2:.8f} {representative_c/3:.8f}")
        self.kpoints.write_text("\n".join(lines))
        self.band.write_text("# Ionic_Step 1 (spin down)\n" + "".join(
            f"{row+1} 20.5 -20 {row-2.5} {1+row} 20\n" for row in reversed(range(8))))

    def cli(self, *options):
        return subprocess.run([sys.executable, "-m", "abacus_plot.bxsf",
                               "--band", str(self.band), "--kpoints", str(self.kpoints),
                               "--log", str(self.log), "--mesh", "2", "2", "3", "-o",
                               str(self.output), *options], capture_output=True, text=True)

    def test_reduced_grid_spin_band_ids_and_all_periodic_faces(self):
        result = self.cli("--window", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = self.output.read_text().splitlines()
        self.assertIn("Fermi Energy: 4", [line.strip() for line in lines])
        marker = lines.index("  BANDGRID_3D_BANDS")
        self.assertEqual(lines[marker + 1:marker + 4], ["2", "3 3 4", "0 0 0"])
        reciprocal = np.array([line.split() for line in lines[marker + 4:marker + 7]], dtype=float)
        np.testing.assert_allclose(reciprocal, np.pi / 2 * np.array([[1, 0, 0], [.25, 2, 0], [0, 0, 3]]))
        starts = [lines.index("BAND: 2"), lines.index("BAND: 3"), lines.index("END_BANDGRID_3D")]
        for i, shift in enumerate((-2.5, 1)):
            data = np.fromstring(" ".join(lines[starts[i]+1:starts[i+1]]), sep=" ").reshape(3, 3, 4)
            for a, b, c in np.ndindex(data.shape):
                expected_row = 4 * (a % 2) + 2 * (b % 2) + min(c % 3, (-c) % 3)
                self.assertEqual(data[a, b, c], expected_row + shift)

    def test_single_reference_and_explicit_override(self):
        self.band.write_text(self.band.read_text().replace("spin down", "spin up"))
        result = self.cli("--window", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([line for line in self.output.read_text().splitlines() if line.startswith("BAND:")], ["BAND: 2"])
        # A legacy frame without a spin tag cannot choose one of two Fermi levels.
        self.band.write_text(self.band.read_text().split("\n", 1)[1])
        self.assertNotEqual(self.cli().returncode, 0)
        for override, expected in ((("--fermi", "0"), 0), ((), 1)):
            if not override:
                self.log.write_text(self.log.read_text().replace("0 4 eV", "1 eV"))
            result = self.cli(*override)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"Fermi Energy: {expected}\n", self.output.read_text())

    def test_invalid_export_preserves_files(self):
        self.output.write_text("previous export")
        for options in (("--fermi", "10000"), ("--fermi", "nan"), ("--window", "-1"),
                        ("--window", "inf"), ("--mesh", "2", "2", "6")):
            with self.subTest(options=options):
                self.assertNotEqual(self.cli(*options).returncode, 0)
                self.assertEqual(self.output.read_text(), "previous export")
        saved = self.band.read_bytes()
        self.assertNotEqual(self.cli("-o", str(self.band)).returncode, 0)
        self.assertEqual(self.band.read_bytes(), saved)

    def test_malformed_band_input(self):
        for contents in ("", "1 0 3\n1 1 4", "2 0 1", "0 0 3", "1 0 1\n2 1 3 4",
                         "1 0 nan\n2 1 3", "1 0 3\n# Ionic_Step 2\n2 1 4", "1 0 3\n2 1 x",
                         "1.1 0 3", "1 inf 3", "# Ionic_Step 1 (spin dn)\n1 0 3"):
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.band.write_text(contents)
                read_bands(self.band, 2)
