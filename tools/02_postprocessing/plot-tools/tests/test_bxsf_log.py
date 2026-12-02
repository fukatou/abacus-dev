"""Tests for reciprocal vectors and final Fermi energies in ABACUS running logs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from abacus_plot.bxsf_log import read_bxsf_log


LATTICE = "              Lattice constant (Angstrom) = 3\n"
HEADER = " Reciprocal vectors: (Cartesian coordinate: in unit of 2 pi/a_0)\n"
ROWS = "  +1  -0.5  +0\n  +0  +2.5D-1  -0\n  -1.25  +0  +2\n"
CELL = LATTICE + HEADER + ROWS
TWO = " #FERMI ENERGY# -1.5  +2.5 eV    # two fermi energies (up, down)\n"


class BxsfLogTest(unittest.TestCase):
    def parse(self, text, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "running_nscf.log"
            path.write_text(text, encoding="utf-8")
            return read_bxsf_log(path, **kwargs)

    def test_two_fermi_energies_and_reciprocal_vector_orientation(self):
        basis, energies = self.parse(CELL + TWO + CELL + TWO)
        expected = np.array([[1, -.5, 0], [0, .25, 0], [-1.25, 0, 2]]) * (2 * np.pi / 3)
        np.testing.assert_allclose(basis, expected)
        self.assertEqual(energies, (-1.5, 2.5))

    def test_only_tagged_final_energies(self):
        intermediate = "E_Fermi = 12.3 eV\n EFERMI = 3.1 eV\n"
        self.assertEqual(self.parse(CELL + intermediate)[1], ())
        self.assertEqual(self.parse(CELL + intermediate + " #FERMI ENERGY# 0 eV\n")[1], (0.,))

    def test_real_spin_polarized_log_with_legacy_energy_record(self):
        root = Path(__file__).resolve().parents[4]
        log = root / "examples/03_spin_polarized/02_Fe_FM/reference/running_scf.log.ref"
        basis, energies = read_bxsf_log(log)
        np.testing.assert_allclose(basis, np.eye(3) * (.353006 * 2 * np.pi))
        self.assertEqual(energies, ())

    def test_explicit_reference_bypasses_conflicting_energy_records(self):
        for second in (TWO, " #FERMI ENERGY# 13.1 eV\n"):
            text = CELL + " #FERMI ENERGY# -1.5 eV\n" + second
            with self.subTest(second=second), self.assertRaisesRegex(ValueError, "--fermi"):
                self.parse(text)
            self.assertEqual(self.parse(text, read_fermi=False)[1], ())

    def test_changing_cell_is_rejected_even_with_an_explicit_reference(self):
        for changed in (LATTICE.replace("= 3", "= 4"), HEADER + ROWS.replace("-1.25", "-1.26")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, "Changing"):
                self.parse(CELL + changed, read_fermi=False)

    def test_invalid_or_missing_cell(self):
        cases = (HEADER + ROWS, LATTICE, CELL.replace("Angstrom) = 3", "Angstrom) = 0"),
                 CELL.replace("2 pi/a_0", "1/a_0"), CELL.replace("-1.25", "nan"),
                 CELL.replace(" +2\n", " +0\n"), LATTICE + HEADER + "1 0 0\n")
        for text in cases:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)

    def test_malformed_tagged_energies(self):
        for contents in ("-1 Ry", "NaN eV", "1 2 3 eV", "eV", "overflow eV"):
            text = CELL + " #FERMI ENERGY# " + contents + "\n"
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                self.parse(text)
            self.assertEqual(self.parse(text, read_fermi=False)[1], ())
