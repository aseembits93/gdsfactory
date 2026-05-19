from __future__ import annotations

from shapely.geometry import LineString

from gdsfactory.routing.route_astar import _closest_node, simplify_path


def test_simplify_path_manhattan_matches_shapely() -> None:
    waypoints = [
        (-17.5, -7.75),
        (-1.751, -7.75),
        (13.998, -7.75),
        (13.998, 8.214),
        (13.998, 24.179),
        (29.747, 24.179),
        (45.497, 24.179),
        (344.73, 24.179),
        (344.73, 40.143),
        (344.73, 327.5),
    ]

    expected = list(LineString(waypoints).simplify(0.05, preserve_topology=False).coords)
    assert simplify_path(waypoints, tolerance=0.05) == expected


def test_simplify_path_non_manhattan_falls_back_to_shapely() -> None:
    waypoints = [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (3.0, 1.4), (4.0, 2.0)]

    expected = list(LineString(waypoints).simplify(0.05, preserve_topology=False).coords)
    assert simplify_path(waypoints, tolerance=0.05) == expected


def test_closest_node_uses_integer_distance() -> None:
    nodes = [(0, 0), (2, 1), (5, 5), (9, 3)]
    assert _closest_node(nodes, (4, 4)) == (5, 5)
