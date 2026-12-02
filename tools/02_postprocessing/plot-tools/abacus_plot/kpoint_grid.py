"""Map the actual band rows in ABACUS KPT.info onto a periodic Gamma mesh."""

from array import array
import math
import operator
import re

import numpy as np


_DIRECT = ("kpoints", "directx", "directy", "directz", "weight")
_REDUCTION = ("kpt", "directx", "directy", "directz", "ibz", "directx", "directy", "directz")
_TITLES = {"K-POINTS DIRECT COORDINATES": "direct", "K-POINTS REDUCTION ACCORDING TO SYMMETRY": "reduction"}
_COUNT = re.compile(r"nkstot( now)?\s*=\s*(\d+)(?:\s+ibzkpt)?", re.IGNORECASE)
# The modern KPT.info writer prints eight digits after the decimal point.
_COORD_ERROR = 5.0001e-9


def _grid_position(fields, shape):
    """Return the flat C-order index of one fractional Gamma-grid point."""
    position = 0
    for field, n in zip(fields, shape):
        coord = float(field)
        if not math.isfinite(coord):
            raise ValueError("non-finite fractional k-point coordinate")
        fraction = coord % 1.0
        index = round(fraction * n)
        if abs(fraction - index / n) > _COORD_ERROR:
            raise ValueError("k point is off the specified Gamma-centered mesh (shifted or wrong mesh)")
        position = position * n + index % n
    return position


def _read_tables(path, shape, size):
    # Grow only as rows arrive; a mesh argument or a file header is not an allocation bound.
    buffers = {"direct": array("q"), "reduction": array("q")}
    widths = {"direct": 2, "reduction": 4}
    counts = {}
    seen = set()
    titled = set()
    active = None
    with open(path, encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            count = _COUNT.fullmatch(line)
            if count:
                name = "direct" if count.group(1) else "reduction"
                if name in counts:
                    raise ValueError(f"{path}:{lineno}: repeated {name} point count")
                counts[name] = int(count.group(2))
                active = None
                continue
            if line.upper() in _TITLES:
                titled.add(_TITLES[line.upper()])
                active = None
                continue
            fields = line.split()
            if fields[0].upper() in ("KPT", "KPOINTS"):
                header = tuple(field.lower().replace("_", "") for field in fields)
                # Older ABACUS versions label the first column of the direct table KPT.
                if header not in (_DIRECT, ("kpt",) + _DIRECT[1:], _REDUCTION):
                    raise ValueError(f"{path}:{lineno}: unrecognized KPT.info table header")
                active = "reduction" if header == _REDUCTION else "direct"
                if active in seen:
                    raise ValueError(f"{path}:{lineno}: repeated {active} table")
                seen.add(active)
                continue
            try:
                if active is None or len(fields) != (5 if active == "direct" else 8):
                    raise ValueError("expected a KPT.info table header or a complete k-point row")
                rows = buffers[active]
                point = int(fields[0]) - 1
                if not 0 <= point < size or len(rows) >= size * widths[active]:
                    raise ValueError("duplicate or out-of-range k-point ID")
                position = _grid_position(fields[1:4], shape)
                if active == "direct":
                    if not math.isfinite(float(fields[4])):
                        raise ValueError("non-finite k-point weight")
                    rows.extend((point, position))
                else:
                    rep = int(fields[4]) - 1
                    if not 0 <= rep < size:
                        raise ValueError("out-of-range IBZ representative ID")
                    rows.extend((point, position, rep, _grid_position(fields[5:], shape)))
            except ValueError as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    if not titled.issubset(seen):
        raise ValueError(f"{path}: missing header for a declared k-point table")
    tables = {name: np.asarray(buf).reshape(-1, widths[name]) for name, buf in buffers.items()}
    for name, count in counts.items():
        if name not in seen or len(tables[name]) != count:
            raise ValueError(f"{path}: {name} k-point table does not match the declared count {count}")
    return tables["direct"], tables["reduction"] if "reduction" in seen else None


def _map_reduction(path, rows, actual_positions, size):
    full_ids, positions, reps, rep_positions = rows.T
    # Row counts and numeric bounds were checked before allocating these index tables.
    seen_id = np.zeros(size, dtype=bool)
    seen_id[full_ids] = True
    if not seen_id.all():
        raise ValueError(f"{path}: duplicate full k-point ID in the symmetry mapping")

    by_position = np.full(size, -1, dtype=np.intp)
    by_position[positions] = reps
    if np.any(by_position < 0):
        raise ValueError(f"{path}: duplicate full-grid position in the symmetry mapping")

    representatives = np.full(int(reps.max()) + 1, -1, dtype=np.intp)
    representatives[reps] = rep_positions
    if np.any(representatives[reps] != rep_positions):
        raise ValueError(f"{path}: conflicting coordinates for an IBZ representative")
    if np.any(representatives < 0) or not np.array_equal(by_position[representatives], np.arange(len(representatives))):
        raise ValueError(f"{path}: invalid IBZ representative IDs or assignments")
    if len(actual_positions) == size:
        if np.any(actual_positions[full_ids] != positions):
            raise ValueError(f"{path}: full k-point IDs disagree with the direct table")
    elif not np.array_equal(representatives, actual_positions):
        raise ValueError(f"{path}: IBZ representative IDs or coordinates disagree with the direct table")
    return by_position


def read_kpoint_grid(path, mesh):
    """Return zero-based band-row indices indexed by fractional Gamma-grid position (ix, iy, iz).

    The direct table lists the actual calculation points. When reduced, the eight-column
    symmetry table identifies the band row for each full-grid point. Reciprocal-lattice
    translations of a point are equivalent.
    """
    try:
        dimensions = tuple(mesh)
        shape = tuple(operator.index(n) for n in dimensions)
    except TypeError as exc:
        raise ValueError("mesh must contain three positive integers") from exc
    if len(shape) != 3 or min(shape) < 1 or any(isinstance(n, (bool, np.bool_)) for n in dimensions):
        raise ValueError("mesh must contain three positive integers")
    if max(shape) >= 0.5 / _COORD_ERROR:
        raise ValueError("mesh is too fine to resolve at KPT.info coordinate precision")
    size = shape[0] * shape[1] * shape[2]
    if size > np.iinfo(np.intp).max // np.dtype(np.intp).itemsize:
        raise ValueError("mesh is too large to index on this platform")
    direct, reduction = _read_tables(path, shape, size)
    if not len(direct) or direct[:, 0].max() >= len(direct):
        raise ValueError(f"{path}: missing direct k-point ID")
    actual_positions = np.full(len(direct), -1, dtype=np.intp)
    actual_positions[direct[:, 0]] = direct[:, 1]
    if np.any(actual_positions < 0):
        raise ValueError(f"{path}: duplicate direct k-point ID")
    full = len(direct) == size
    if reduction is not None:
        if len(reduction) != size:
            raise ValueError(f"{path}: incomplete full-to-IBZ mapping for mesh {shape}")
        indices = _map_reduction(path, reduction, actual_positions, size)
        if not full:
            return indices.reshape(shape)
    elif not full:
        raise ValueError(f"{path}: incomplete Gamma mesh and no full-to-IBZ mapping")
    else:
        indices = np.empty(size, dtype=np.intp)

    # The direct entries are the actual band rows even if an informational reduction table exists.
    indices.fill(-1)
    indices[direct[:, 1]] = direct[:, 0]
    if np.any(indices < 0):
        raise ValueError(f"{path}: duplicate direct grid position")
    return indices.reshape(shape)
