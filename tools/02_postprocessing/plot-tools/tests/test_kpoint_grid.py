import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from abacus_plot.kpoint_grid import read_kpoint_grid


DIRECT = "KPOINTS DIRECT_X DIRECT_Y DIRECT_Z WEIGHT"
REDUCTION = "KPT DIRECT_X DIRECT_Y DIRECT_Z IBZ DIRECT_X DIRECT_Y DIRECT_Z"


def kpt_info(direct, reduction=None):
    lines = [f"nkstot now = {len(direct)}", " K-POINTS DIRECT COORDINATES", DIRECT, *direct]
    if reduction is not None:
        lines += [f"nkstot = {len(reduction)} ibzkpt", "K-POINTS REDUCTION ACCORDING TO SYMMETRY", REDUCTION, *reduction]
    return "\n".join(lines)


class KPointGridTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "KPT.info"
        self.irreducible = ["1 0 0 0 0.3333", "2 -0.33333333 0 0 0.6667"]
        self.mapping = ["3 0.33333333 0 0 2 0.66666667 0 0",
                        "1 0 0 0 1 1 0 0",
                        "2 -0.33333333 0 0 2 -0.33333333 0 0"]

    def read(self, contents, mesh):
        self.file.write_text(contents, encoding="utf-8")
        return read_kpoint_grid(self.file, mesh)

    def test_nonsquare_mesh_with_shuffled_ids_rows_and_wrapped_points(self):
        positions = list(np.ndindex(2, 3, 4))
        order = np.random.default_rng(42).permutation(len(positions))
        rows = []
        expected = np.empty((2, 3, 4), dtype=int)
        for index, i in enumerate(order):
            x, y, z = positions[i]
            rows.append(f"{index + 1} {x / 2 - 1:.8f} {y / 3:.8f} {z / 4:.8f} 0.0417")
            expected[x, y, z] = index
        grid = self.read(kpt_info(rows[::-1]), (2, 3, 4))
        np.testing.assert_array_equal(grid, expected)
        self.assertTrue(np.issubdtype(grid.dtype, np.integer))

    def test_explicit_reduction_and_periodically_equivalent_representatives(self):
        contents = kpt_info(self.irreducible, self.mapping)
        np.testing.assert_array_equal(self.read(contents, (3, 1, 1)).ravel(), [0, 1, 1])

    def test_full_direct_table_preserves_the_actual_band_rows(self):
        direct = ["1 0 0 0 0.3333", "2 0.66666667 0 0 0.3333", "3 0.33333333 0 0 0.3333"]
        grid = self.read(kpt_info(direct, self.mapping), (3, 1, 1))
        np.testing.assert_array_equal(grid.ravel(), [0, 2, 1])

    def test_repo_fixtures_for_current_and_legacy_column_headings(self):
        root = Path(__file__).resolve().parents[4]
        current = root / "tests/08_RI/64_LIBRPA_NSPIN2/producer_reference/KPT.info"
        old = root / "tests/05_rtTDDFT/12_NO_re_TDDFT/restart/kpoints"
        np.testing.assert_array_equal(read_kpoint_grid(current, (1, 1, 2)), [[[0, 1]]])
        np.testing.assert_array_equal(read_kpoint_grid(old, (1, 1, 1)), [[[0]]])

    def test_rejects_shifted_path_duplicates_missing_rows_and_invalid_ids(self):
        shape = (2, 1, 1)
        cases = [
            (["1 -.25 0 0 .5", "2 .25 0 0 .5"], "Gamma-centered"),
            (["1 0 0 0 .5", "2 0 .5 0 .5"], "Gamma-centered"),
            (["1 0 0 0 .5", "2 1 0 0 .5"], "duplicate"),
            (["1 0 0 0 .5", "1 .5 0 0 .5"], "duplicate"),
            (["0 0 0 0 .5", "2 .5 0 0 .5"], "out-of-range"),
            (["1 0 0 0 .5"], "incomplete"),
            (["1 nan 0 0 .5", "2 .5 0 0 .5"], "non-finite"),
        ]
        for rows, error in cases:
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, error):
                self.read(kpt_info(rows), shape)

    def test_rejects_broken_reduction_assignments_counts_and_unsupported_tables(self):
        direct = self.irreducible
        mapping = self.mapping
        cases = [
            (kpt_info(direct, mapping[:-1]), "incomplete"),
            (kpt_info(direct, [mapping[0], mapping[1], mapping[1]]), "duplicate"),
            (kpt_info(direct, [mapping[0], mapping[1], "2 1 0 0 2 -0.33333333 0 0"]), "duplicate"),
            (kpt_info(direct, ["3 0.33333333 0 0 3 0.33333333 0 0", *mapping[1:]]), "representative"),
            (kpt_info(direct, ["3 0.33333333 0 0 1 0.33333333 0 0", *mapping[1:]]), "representative"),
            (kpt_info(direct, [mapping[0], "1 0 0 0 2 -0.33333333 0 0", "2 -0.33333333 0 0 1 0 0 0"]), "assignments"),
            (kpt_info(direct).replace("now = 2", "now = 5"), "declared count"),
            (kpt_info(direct) + "\nK-POINTS REDUCTION ACCORDING TO SYMMETRY", "missing header"),
            (kpt_info(direct).replace(DIRECT, "IBZ DIRECT_X DIRECT_Y DIRECT_Z WEIGHT ibz2bz"), "table header"),
        ]
        for contents, error in cases:
            with self.subTest(contents=contents), self.assertRaisesRegex(ValueError, error):
                self.read(contents, (3, 1, 1))

    def test_duplicate_full_ids_with_distinct_grid_positions_are_rejected(self):
        mapping = [self.mapping[0], self.mapping[1], "1 -0.33333333 0 0 2 -0.33333333 0 0"]
        with self.assertRaisesRegex(ValueError, "duplicate full k-point ID"):
            self.read(kpt_info(self.irreducible, mapping), (3, 1, 1))

    def test_invalid_or_unsubstantiated_mesh_does_not_allocate_grid(self):
        contents = kpt_info(["1 0 0 0 1"])
        for mesh in [(2, 3), (2, 0, 1), (2., 3, 4), (True, 2, 1), (10**400, 1, 1), (50000, 50000, 50000)]:
            with self.subTest(mesh=mesh), patch("abacus_plot.kpoint_grid.np.empty") as allocate:
                with self.assertRaises(ValueError):
                    self.read(contents, mesh)
                allocate.assert_not_called()

        # A matching untrusted header and requested mesh still cannot justify a dense allocation.
        declared = contents.replace("now = 1", "now = 125000000000000")
        with patch("abacus_plot.kpoint_grid.np.full", side_effect=AssertionError("allocated before counting rows")):
            with self.assertRaisesRegex(ValueError, "declared count"):
                self.read(declared, (50000, 50000, 50000))


if __name__ == "__main__":
    unittest.main()
