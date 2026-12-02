"""Read the lattice and final Fermi energy records from an ABACUS running log."""

import math

import numpy as np


_LATTICE = "lattice constant (angstrom)"
_RECIPROCAL = "reciprocal vectors: (cartesian coordinate: in unit of 2 pi/a_0)"
_FERMI = "#FERMI ENERGY#"


def _finite(token, field):
    try:
        value = float(token.replace("D", "E").replace("d", "e"))
    except ValueError:
        raise ValueError("Invalid {} in running log: {!r}".format(field, token)) from None
    if not math.isfinite(value):
        raise ValueError("Nonfinite {} in running log".format(field))
    return value


def read_bxsf_log(path, read_fermi=True):
    """Return reciprocal lattice rows in Å⁻¹ (including 2π) and final Fermi energies in eV.

    An absent final energy record returns an empty tuple. A two-channel record
    retains the printed up/down order. Disabling energy parsing allows an
    explicit reference even when a fixed-cell log reports several energies.
    """
    lattice_constant = None
    reciprocal = None
    fermi = ()
    with open(path, encoding="utf-8") as log:
        for line in log:
            record = line.strip()
            label = record.lower()
            if label.startswith(_LATTICE):
                name, separator, token = label.partition("=")
                if not separator or name.rstrip() != _LATTICE:
                    raise ValueError("Malformed lattice constant (Angstrom) in running log")
                value = _finite(token.strip(), "lattice constant (Angstrom)")
                if value <= 0:
                    raise ValueError("Lattice constant (Angstrom) must be positive")
                if lattice_constant is not None and lattice_constant != value:
                    raise ValueError("Changing lattice constant in running log. Use a single fixed cell")
                lattice_constant = value
            elif label.startswith("reciprocal vectors:"):
                if " ".join(label.split()) != _RECIPROCAL:
                    raise ValueError("Expected reciprocal vectors in units of 2 pi/a_0")
                rows = []
                for _ in range(3):
                    tokens = next(log, "").split()
                    if len(tokens) != 3:
                        raise ValueError("Expected three rows of three reciprocal lattice components")
                    rows.append([_finite(t, "reciprocal lattice component") for t in tokens])
                matrix = np.array(rows)
                if reciprocal is not None and not np.array_equal(matrix, reciprocal):
                    raise ValueError("Changing reciprocal lattice in running log. Use a single fixed cell")
                reciprocal = matrix
            elif read_fermi and record.startswith(_FERMI):
                fields = record[len(_FERMI):].partition("#")[0].split()
                if len(fields) not in (2, 3) or fields[-1] != "eV":
                    raise ValueError("Expected one or two final Fermi energies followed by eV")
                values = tuple(_finite(t, "final Fermi energy") for t in fields[:-1])
                if fermi and fermi != values:
                    raise ValueError("Conflicting final Fermi energies. Use --fermi with a single-frame band file")
                fermi = values
    if lattice_constant is None or reciprocal is None:
        raise ValueError("Running log must contain a lattice constant (Angstrom) and reciprocal vectors")
    with np.errstate(over="ignore", invalid="ignore"):
        basis = reciprocal * (2 * np.pi / lattice_constant)
    if not np.isfinite(basis).all():
        raise ValueError("Reciprocal lattice in inverse Angstrom is not finite")
    if np.linalg.matrix_rank(basis) != 3:
        raise ValueError("Singular reciprocal lattice in running log")
    return basis, fermi
