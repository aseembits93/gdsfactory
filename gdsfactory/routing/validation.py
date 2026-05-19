import math
from collections.abc import Callable
from functools import lru_cache
from warnings import warn

import numpy as np

import gdsfactory as gf
from gdsfactory.config import CONF
from gdsfactory.port import Port
from gdsfactory.routing.utils import RouteWarning


def _segment_intersects_fast_impl(
    a1x: float,
    a1y: float,
    a2x: float,
    a2y: float,
    b1x: float,
    b1y: float,
    b2x: float,
    b2y: float,
) -> bool:
    ccw1 = (b2y - a1y) * (b1x - a1x) > (b1y - a1y) * (b2x - a1x)
    ccw2 = (b2y - a2y) * (b1x - a2x) > (b1y - a2y) * (b2x - a2x)
    ccw3 = (b1y - a1y) * (a2x - a1x) > (a2y - a1y) * (b1x - a1x)
    ccw4 = (b2y - a1y) * (a2x - a1x) > (a2y - a1y) * (b2x - a1x)
    return ccw1 != ccw2 and ccw3 != ccw4


def _any_intersection_numba_impl(center_pairs: np.ndarray) -> bool:
    n = center_pairs.shape[0]
    for i in range(n):
        a1x = center_pairs[i, 0, 0]
        a1y = center_pairs[i, 0, 1]
        a2x = center_pairs[i, 1, 0]
        a2y = center_pairs[i, 1, 1]
        for j in range(i + 1, n):
            b1x = center_pairs[j, 0, 0]
            b1y = center_pairs[j, 0, 1]
            b2x = center_pairs[j, 1, 0]
            b2y = center_pairs[j, 1, 1]
            ccw1 = (b2y - a1y) * (b1x - a1x) > (b1y - a1y) * (b2x - a1x)
            ccw2 = (b2y - a2y) * (b1x - a2x) > (b1y - a2y) * (b2x - a2x)
            ccw3 = (b1y - a1y) * (a2x - a1x) > (a2y - a1y) * (b1x - a1x)
            ccw4 = (b2y - a1y) * (a2x - a1x) > (a2y - a1y) * (b2x - a1x)
            if ccw1 != ccw2 and ccw3 != ccw4:
                return True
    return False


@lru_cache(maxsize=1)
def _get_validation_numba_kernel() -> Callable[[np.ndarray], bool] | None:
    try:
        from numba import njit
    except ImportError:
        return None

    try:
        return njit(cache=True)(_any_intersection_numba_impl)
    except Exception:
        return None


def _center_pairs_to_array(
    center_pairs: list[tuple[tuple[float, float], tuple[float, float]]] | np.ndarray,
) -> np.ndarray:
    if isinstance(center_pairs, np.ndarray):
        return np.asarray(center_pairs, dtype=np.float64)

    center_pairs_array = np.empty((len(center_pairs), 2, 2), dtype=np.float64)
    for index, (c1, c2) in enumerate(center_pairs):
        center_pairs_array[index, 0, 0] = c1[0]
        center_pairs_array[index, 0, 1] = c1[1]
        center_pairs_array[index, 1, 0] = c2[0]
        center_pairs_array[index, 1, 1] = c2[1]
    return center_pairs_array


def make_error_traces(
    component: gf.Component, ports1: list[Port], ports2: list[Port], message: str
) -> None:
    """Creates a set of error traces showing the intended connectivity between ports1 and ports2.

    The specified message will be included in the RouteWarning that is raised.

    Args:
        component: the Component to add the error traces to.
        ports1: the list of starting ports.
        ports2: the list of ending ports.
        message: a message to include in the RouteWarning that is raised.

    Returns:
        A list of Routes (the error traces).
    """
    warn(message, RouteWarning, stacklevel=3)
    for port1, port2 in zip(ports1, ports2, strict=False):
        path = gf.path.Path(np.array([port1.center, port2.center]))
        error_component = gf.path.extrude(path, layer=CONF.layer_error_path, width=1)
        _ = component << error_component


def is_invalid_bundle_topology(ports1: list[Port], ports2: list[Port]) -> bool:
    """Returns True if the bundle is topologically unroutable without introducing crossings.

    Args:
        ports1: the starting ports of the bundle.
        ports2: the ending ports of the bundle.

    Returns:
        True if the bundle is unroutable. False otherwise.
    """
    angle_tolerance: float = 1e-10

    # Early exit: only one route or missing orientation, always valid
    if len(ports1) < 2:
        return False

    if any(getattr(p, "orientation", None) is None for p in ports1 + ports2):
        return False

    ports_facing: list[float] = []
    center_pairs = np.empty((len(ports1), 2, 2), dtype=np.float64)

    # Precompute all necessary quantities
    for index, (p1, p2) in enumerate(zip(ports1, ports2, strict=False)):
        c1: tuple[float, float] = p1.center
        c2: tuple[float, float] = p2.center

        dx: float = c2[0] - c1[0]
        dy: float = c2[1] - c1[1]
        o1: float = math.radians(p1.orientation)
        o2: float = math.radians(p2.orientation)
        dx_p1: float = math.cos(o1)
        dy_p1: float = math.sin(o1)
        dx_p2: float = math.cos(o2)
        dy_p2: float = math.sin(o2)

        dot1: float = dx * dx_p1 + dy * dy_p1
        dot2: float = -(dx * dx_p2 + dy * dy_p2)
        ports_facing.append(dot1 * dot2)

        center_pairs[index, 0, 0] = c1[0]
        center_pairs[index, 0, 1] = c1[1]
        center_pairs[index, 1, 0] = c2[0]
        center_pairs[index, 1, 1] = c2[1]

    has_intersections: bool = _any_intersection(center_pairs)

    if not has_intersections and all(s < -angle_tolerance for s in ports_facing):
        return True
    return bool(has_intersections and all(s > angle_tolerance for s in ports_facing))


def _segment_intersects_fast(
    a1: tuple[float, float],
    a2: tuple[float, float],
    b1: tuple[float, float],
    b2: tuple[float, float],
) -> bool:
    """Fast check if 2 segments intersect (excluding colinear cases)."""
    return _segment_intersects_fast_impl(
        a1[0], a1[1], a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]
    )


def _any_intersection_python(center_pairs: np.ndarray) -> bool:
    n: int = len(center_pairs)
    for i in range(n):
        a1 = center_pairs[i, 0]
        a2 = center_pairs[i, 1]
        for j in range(i + 1, n):
            b1 = center_pairs[j, 0]
            b2 = center_pairs[j, 1]
            if _segment_intersects_fast_impl(
                a1[0], a1[1], a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]
            ):
                return True
    return False


def _any_intersection(
    center_pairs: list[tuple[tuple[float, float], tuple[float, float]]] | np.ndarray,
    use_numba: bool | None = None,
) -> bool:
    """Returns True if any of the lines intersect (O(n^2), fast for moderate n)."""
    center_pairs_array = _center_pairs_to_array(center_pairs)

    if use_numba is not False:
        kernel = _get_validation_numba_kernel()
        if kernel is not None:
            return bool(kernel(center_pairs_array))

    return _any_intersection_python(center_pairs_array)
