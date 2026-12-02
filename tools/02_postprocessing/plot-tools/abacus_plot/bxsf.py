"""Export a single ABACUS band frame to the XCrySDen Fermi-surface format."""

import argparse
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np

from .bxsf_log import read_bxsf_log
from .kpoint_grid import read_kpoint_grid


def read_bands(path, kpoint_count):
    """Read absolute energies in eV, ordered by the file's one-based k-point ID."""
    seen = np.zeros(kpoint_count, dtype=bool)
    energies = None
    spin = None
    frame_seen = False
    with path.open() as stream:
        for number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("# Ionic_Step"):
                    if frame_seen or energies is not None:
                        raise ValueError(f"{path}: select one ionic frame for BXSF export")
                    header = re.fullmatch(r"# Ionic_Step\s+\d+(?:\s+\(spin (up|down)\))?", line)
                    if not header:
                        raise ValueError(f"{path}:{number}: invalid band frame header")
                    spin = header.group(1)
                    frame_seen = True
                continue

            fields = line.split()
            if len(fields) < 3:
                raise ValueError(f"{path}:{number}: expected a k-point ID, path distance and energies")
            try:
                index = int(fields[0]) - 1
                distance = float(fields[1])
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid k-point ID or path distance") from error
            if not 0 <= index < kpoint_count or seen[index]:
                raise ValueError(f"{path}:{number}: unexpected or repeated k-point ID {index + 1}")
            if not np.isfinite(distance):
                raise ValueError(f"{path}:{number}: non-finite path distance")
            if energies is None:
                energies = np.empty((kpoint_count, len(fields) - 2))
            if len(fields) != energies.shape[1] + 2:
                raise ValueError(f"{path}:{number}: inconsistent band count")
            try:
                energies[index] = fields[2:]
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid band energy") from error
            if not np.isfinite(energies[index]).all():
                raise ValueError(f"{path}:{number}: non-finite band energy")
            seen[index] = True
    if energies is None or not seen.all():
        raise ValueError(f"{path}: missing energies for k-points listed in KPT.info")
    return energies, spin


def fermi_level(override, logged, spin):
    if override is not None:
        if not np.isfinite(override):
            raise ValueError("--fermi must be a finite energy in eV")
        return override
    if len(logged) == 1:
        return logged[0]
    if len(logged) == 2 and spin in ("up", "down"):
        return logged[0] if spin == "up" else logged[1]
    raise ValueError("supply --fermi in eV for this spin channel or provide a log with an unambiguous Fermi energy")


def write_bxsf(stream, reciprocal, grid, energies, fermi, window):
    """Write BXSF band-major, with the third reciprocal coordinate varying fastest."""
    if not np.isfinite(window) or window < 0:
        raise ValueError("--window must be a finite nonnegative energy in eV")
    selected = np.flatnonzero((energies.min(axis=0) - window < fermi) &
                              (fermi < energies.max(axis=0) + window))
    if not selected.size:
        raise ValueError("no bands cross the selected Fermi energy window")
    first, last = selected[0], selected[-1]
    na, nb, nc = grid.shape
    stream.write("BEGIN_INFO\n  # Reciprocal vectors in inverse angstroms; energies in eV\n")
    stream.write(f"  Fermi Energy: {fermi:.16g}\nEND_INFO\n")
    stream.write("BEGIN_BLOCK_BANDGRID_3D\n  band_energies\n  BANDGRID_3D_BANDS\n")
    stream.write(f"{last - first + 1}\n{na + 1} {nb + 1} {nc + 1}\n0 0 0\n")
    np.savetxt(stream, reciprocal, fmt="%.16g")
    # Expand just the current slab, including its repeated periodic endpoints.
    slab = np.empty((nb + 1, nc + 1))
    for band in range(first, last + 1):
        stream.write(f"BAND: {band + 1}\n")
        for ia in range(na + 1):
            slab[:-1, :-1] = energies[grid[ia % na], band]
            slab[-1, :-1] = slab[0, :-1]
            slab[:, -1] = slab[:, 0]
            np.savetxt(stream, slab, fmt="%.16g")
    stream.write("END_BANDGRID_3D\nEND_BLOCK_BANDGRID_3D\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--band", required=True, type=Path, help="one band.txt, bands1.txt or bands2.txt frame")
    parser.add_argument("--kpoints", required=True, type=Path, help="KPT.info from the same calculation")
    parser.add_argument("--log", required=True, type=Path, help="running log containing the corresponding cell")
    parser.add_argument("--mesh", required=True, type=int, nargs=3, metavar=("NA", "NB", "NC"),
                        help="full Gamma-centered mesh dimensions, before symmetry reduction")
    parser.add_argument("--fermi", type=float, metavar="EV", help="override the Fermi energy for this band file")
    parser.add_argument("--window", type=float, default=1.0, metavar="EV",
                        help="energy margin on either side of the Fermi energy (default 1 eV)")
    parser.add_argument("-o", "--output", required=True, type=Path, help="destination .bxsf file")
    args = parser.parse_args(argv)

    temporary = None
    try:
        if any(path.resolve() == args.output.resolve() for path in (args.band, args.kpoints, args.log)):
            raise ValueError("choose an output path distinct from the input files")
        reciprocal, logged = read_bxsf_log(args.log, read_fermi=args.fermi is None)
        grid = read_kpoint_grid(args.kpoints, args.mesh)
        energies, spin = read_bands(args.band, int(grid.max()) + 1)
        ef = fermi_level(args.fermi, logged, spin)
        with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as stream:
            temporary = stream.name
            write_bxsf(stream, reciprocal, grid, energies, ef, args.window)
        os.replace(temporary, args.output)
        temporary = None
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    finally:
        if temporary is not None:
            os.unlink(temporary)


if __name__ == "__main__":
    main()
