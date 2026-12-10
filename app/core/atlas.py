"""What-if atlas: one stored response grid per route, sliced without rescoring.

The Response surface tab scores a fresh 2D grid on every widget change, which is the right
trade for two axes held around the sidebar schedule. It cannot answer "what does the whole
thermal window look like": that is four axes at once, ~15,000 full passes through the mill's
feature engineering.

So the atlas is built once, stored as parquet on a Modal volume (``hrcm-jobs``), and sliced
locally. Building is the only expensive step and it happens only when the operator presses
"Build atlas"; loading reads the stored grid back ("Load last atlas"). Nothing here ever
builds on a rerun: with no atlas in session state the tab says so and returns.

Axes per route (the four that carry the metallurgy: entry, finish, cooling and gauge):

    Plate   entry temperature, finishing temperature, laminar header count, plate gauge
    HRC     transfer bar temperature, finishing temperature, coiling temperature, coil gauge

Every node is a full pass through ``core.scoring.score_frame`` — the same scoring layer the
simulator uses — so a sliced atlas value is the number the simulator would give for that
schedule, not an interpolation of a proxy. The rest of the schedule (chemistry in particular)
is held at the sidebar values the atlas was built with.

Slice rendering interpolates the stored cube with ``scipy.interpolate.RegularGridInterpolator``
on a 60x60 evaluation grid, which is exact at the stored nodes and linear between them.
``scipy`` is imported inside ``interpolate_slice`` only: it is a real dependency but not worth
importing while the app boots.

The tab itself is ``views/atlas.py``; this module is the grid maths only.
"""

import hashlib
import importlib
import io

import numpy as np
import pandas as pd


from core import remote_jobs  # noqa: E402
from core.mill_config import SPECS  # noqa: E402
try:
    importlib.reload(remote_jobs)
except Exception:  # noqa: BLE001
    pass

# The four axes of the atlas, per route. Order matters: it is the column order of the stored
# parquet and the order the evaluation grid is laid out in.
AXES = {
    "Plate": ["FM_Temp_Before_Rolling", "FM_Finish_Temp", "ACC_Laminar_Header", "Plate_T_mm"],
    "HRC": ["Temp_Transfer_Bar_C", "Temp_FT_Avg_C", "Temp_CT_Top_C", "Coil_T_mm"],
}


# Interpolation grid for one slice. 60x60 is smooth on screen and cheap to evaluate.
SLICE_GRID = 60


def _digest(payload):
    """Stable identity for one atlas payload; keys the slice cache and detects a new build."""
    return hashlib.sha1(bytes(payload)).hexdigest()[:16]


# ------------------------------------------------------------------------------- axis lookups
def spec_rows(mill):
    """The mill's SPECS rows by column key, straight from ``core.mill_config`` (the single source of ranges)."""
    return {row[1]: row for row in SPECS[mill]}


def axis_labels(mill):
    rows = spec_rows(mill)
    return {key: rows[key][2] for key in AXES[mill] if key in rows}


def axis_units(mill):
    rows = spec_rows(mill)
    return {key: rows[key][3] for key in AXES[mill] if key in rows}


def axis_bounds(mill, key):
    """``(lo, hi)`` for one axis, from its SPECS row — the same window the sidebar slider uses."""
    row = spec_rows(mill)[key]
    return float(row[4]), float(row[5])


def axis_steps(mill, key):
    return float(spec_rows(mill)[key][7])


# ------------------------------------------------------------------------------- parquet read
def parse_atlas(payload, axis_order):
    """Read one stored atlas into ``(frame, grid, cube)``.

    ``frame`` is the tidy parquet table as stored (axis columns + target columns), ``grid``
    maps each axis to its sorted unique node values, and ``cube`` maps each target to a dense
    array shaped like ``grid`` in ``axis_order``. The cube is filled through the frame's own
    node positions rather than a blind reshape, so a row order change cannot silently rotate
    the response.
    """
    frame = pd.read_parquet(io.BytesIO(bytes(payload)))
    order = [str(key) for key in axis_order]
    missing = [key for key in order if key not in frame.columns]
    if missing:
        raise KeyError("atlas is missing axis column(s): " + ", ".join(missing))

    grid = {}
    for key in order:
        values = pd.to_numeric(frame[key], errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            raise ValueError(f"atlas carries no values for axis {key}")
        grid[key] = np.unique(values)

    shape = tuple(len(grid[key]) for key in order)
    positions = tuple(np.searchsorted(grid[key],
                                      pd.to_numeric(frame[key], errors="coerce").to_numpy(dtype=float))
                      for key in order)
    cube = {}
    for column in frame.columns:
        if column in order:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if values.size != len(frame) or not np.isfinite(values).any():
            continue
        dense = np.full(shape, np.nan)
        dense[positions] = values
        cube[str(column)] = dense
    if not cube:
        raise ValueError("atlas carries no scored target column")
    return frame, grid, cube


# ------------------------------------------------------------------------------ interpolation
def interpolate_slice(values, grid, axis_order, x_axis, y_axis, fixed, n=SLICE_GRID):
    """Evaluate one 2D slice of the stored cube by multilinear interpolation.

    ``values`` is the target array shaped like ``grid`` in ``axis_order``; ``grid`` maps an
    axis to its ascending node values; ``fixed`` maps each held axis to the value it is held
    at. Returns ``(xs, ys, z)`` where ``z`` has shape ``(len(ys), len(xs))`` — the orientation
    ``go.Contour`` and ``go.Surface`` both want.

    A linear response is reproduced exactly: ``RegularGridInterpolator`` is exact at the
    nodes and linear between them. ``fixed`` values outside the stored window extrapolate
    linearly instead of raising, because a held axis is a number the operator typed and the
    honest answer there is "this is what the trend says", not a blank chart.
    """
    from scipy.interpolate import RegularGridInterpolator  # noqa: PLC0415 - heavy at boot

    order = [str(key) for key in axis_order]
    x_axis, y_axis = str(x_axis), str(y_axis)
    if x_axis == y_axis:
        raise ValueError("the horizontal and vertical axes must differ")
    for key in (x_axis, y_axis):
        if key not in order:
            raise KeyError(f"{key} is not one of the atlas axes {order}")

    held = [key for key in order if key not in (x_axis, y_axis)]
    nodes = [np.asarray(grid[key], dtype=float) for key in order]
    array = np.asarray(values, dtype=float)
    shape = tuple(node.size for node in nodes)
    if array.shape != shape:
        raise ValueError(f"target array {array.shape} does not match the grid {shape}")

    # Put the two swept axes first so the interpolated result reshapes straight to (y, x);
    # the held axes follow in the order the caller supplied them.
    evaluation_order = [x_axis, y_axis] + held
    position = {key: index for index, key in enumerate(order)}
    transposed = np.transpose(array, [position[key] for key in evaluation_order])
    evaluation_nodes = [np.asarray(grid[key], dtype=float) for key in evaluation_order]
    for key, node in zip(evaluation_order, evaluation_nodes):
        if node.size < 2:
            raise ValueError(f"axis {key} carries a single node, so it cannot be sliced")

    usable = transposed
    if np.isnan(usable).any():
        # A node that failed to score must not poison the whole slice: fill it from its
        # neighbours, which is what the surrounding response already implies.
        usable = _fill_nan(usable)

    interp = RegularGridInterpolator(evaluation_nodes, usable, bounds_error=False,
                                     fill_value=None)
    xs = np.linspace(evaluation_nodes[0].min(), evaluation_nodes[0].max(), int(n))
    ys = np.linspace(evaluation_nodes[1].min(), evaluation_nodes[1].max(), int(n))
    xg, yg = np.meshgrid(xs, ys, indexing="xy")
    query = [xg.ravel(), yg.ravel()]
    query += [np.full(xg.size, float(fixed[key])) for key in held]
    z = interp(np.column_stack(query)).reshape(xg.shape)
    return xs, ys, z


def _fill_nan(array):
    """Fill NaNs in a dense grid with the mean of the finite values along each axis."""
    out = np.array(array, dtype=float, copy=True)
    if not np.isfinite(out).any():
        return np.zeros_like(out)
    for axis in range(out.ndim):
        moved = np.moveaxis(out, axis, 0)
        for index in range(moved.shape[0]):
            plane = moved[index]
            bad = ~np.isfinite(plane)
            if not bad.any() or not np.isfinite(plane).any():
                continue
            plane[bad] = float(np.nanmean(plane))
            moved[index] = plane
        out = np.moveaxis(moved, 0, axis)
    return out


