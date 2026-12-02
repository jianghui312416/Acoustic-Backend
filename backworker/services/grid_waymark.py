"""Grid Waymark preprocessing and interpolation.

The paper model pre-computes Bellhop arrivals on a regular range/depth grid.
At a trajectory waymark it gathers the arrivals from the surrounding grid
nodes, scales their complex amplitudes with bilinear weights and corrects the
delays using the ray launch angle.  The resulting snapshots can be consumed by
the existing :class:`WaypointChannel`, which supplies continuous retarded-time
evaluation between the reconstructed waymarks.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .waypoint_channel import build_waypoints


GRID_WAYMARK_OUTPUT_SPACING_M = 50.0
MAX_GRID_NODES = 6000
MAX_GRID_WAYMARKS = 2000

EARTH_RADIUS_M = 6_371_008.8


def destination_lonlat(lon: float, lat: float, bearing_deg: float, distance_m: float) -> tuple[float, float]:
    """Great-circle destination point from a start coordinate and bearing."""
    angular_distance = float(distance_m) / EARTH_RADIUS_M
    bearing = math.radians(float(bearing_deg))
    lat1 = math.radians(float(lat))
    lon1 = math.radians(float(lon))
    lat2 = math.asin(
        math.sin(lat1) * math.cos(angular_distance)
        + math.cos(lat1) * math.sin(angular_distance) * math.cos(bearing)
    )
    lon2 = lon1 + math.atan2(
        math.sin(bearing) * math.sin(angular_distance) * math.cos(lat1),
        math.cos(angular_distance) - math.sin(lat1) * math.sin(lat2),
    )
    return (math.degrees(lon2) + 540.0) % 360.0 - 180.0, math.degrees(lat2)


def distance_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Haversine horizontal distance in metres."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = phi2 - phi1
    delta_lambda = math.radians(lon2 - lon1)
    value = math.sin(delta_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2) ** 2
    return EARTH_RADIUS_M * 2 * math.atan2(math.sqrt(value), math.sqrt(max(0.0, 1.0 - value)))


def bearing_deg(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Initial great-circle bearing from point 1 to point 2."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_lambda = math.radians(lon2 - lon1)
    y = math.sin(delta_lambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(delta_lambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def build_relative_field_plan(
    reference_lon: float,
    reference_lat: float,
    reference_bearing_deg: float,
    range_values_m: Sequence[float],
    receiver_depth_values_m: Sequence[float],
    source_depth_values_m: Sequence[float],
    *,
    bearing_values_deg: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build a trajectory-independent range/bearing/depth field grid.

    This follows the paper's Grid Waymark idea: one spatial grid is
    pre-computed and every waymark of any trajectory later gathers its
    arrivals from the surrounding grid nodes instead of re-running Bellhop.
    The grid is expressed relative to a reference source position and a fixed
    set of bearings, so receiver trajectories inside the same region reuse it.
    """
    ranges = np.asarray(sorted({max(0.0, float(value)) for value in range_values_m if np.isfinite(float(value))}), dtype=float)
    receiver_depths = np.asarray(sorted({float(value) for value in receiver_depth_values_m if np.isfinite(float(value))}), dtype=float)
    source_depths = np.asarray(sorted({float(value) for value in source_depth_values_m if np.isfinite(float(value))}), dtype=float)
    if bearing_values_deg:
        bearings = np.asarray(sorted({float(value) % 360.0 for value in bearing_values_deg}), dtype=float)
    else:
        bearings = np.asarray([float(reference_bearing_deg) % 360.0], dtype=float)
    if not len(ranges) or not len(receiver_depths) or not len(source_depths) or not len(bearings):
        raise ValueError("Grid Waymark relative field axes must be non-empty")

    nodes: list[dict[str, Any]] = []
    for source_index, source_depth in enumerate(source_depths):
        for bearing_index, bearing in enumerate(bearings):
            for range_index, relative_range in enumerate(ranges):
                # At zero range the source and receiver coincide; nudge that node
                # slightly so Bellhop does not receive a degenerate geometry.
                node_range = float(relative_range) if relative_range > 0.5 else 0.5
                receiver_lon, receiver_lat = destination_lonlat(
                    reference_lon, reference_lat, float(bearing), node_range
                )
                for depth_index, receiver_depth in enumerate(receiver_depths):
                    nodes.append({
                        "lon": float(reference_lon),
                        "lat": float(reference_lat),
                        "depth_m": float(source_depth),
                        "receiver_lon": float(receiver_lon),
                        "receiver_lat": float(receiver_lat),
                        "receiver_depth_m": float(receiver_depth),
                        "grid_source_depth_index": int(source_index),
                        "grid_source_depth_m": float(source_depth),
                        "grid_bearing_index": int(bearing_index),
                        "grid_bearing_deg": float(bearing),
                        "grid_range_index": int(range_index),
                        "grid_range_m": float(relative_range),
                        "grid_depth_index": int(depth_index),
                        "grid_depth_m": float(receiver_depth),
                    })
    return {
        "reference_lon": float(reference_lon),
        "reference_lat": float(reference_lat),
        "reference_bearing_deg": float(bearings[0]),
        "bearing_values_deg": bearings,
        "range_values_m": ranges,
        "receiver_depth_values_m": receiver_depths,
        "source_depth_values_m": source_depths,
        "nodes": nodes,
    }


def interpolate_relative_field_waymarks(
    plan: Mapping[str, Any],
    node_snapshots: Sequence[Mapping[str, Any]],
    waymarks: Sequence[Mapping[str, Any]],
    *,
    sound_speed_m_s: float = 1500.0,
) -> list[dict[str, Any]]:
    """Gather arrivals for arbitrary source/receiver waymarks from one grid.

    Each waymark is described by its source position (``lon/lat/depth_m``),
    its receiver position (``receiver_lon/receiver_lat/receiver_depth_m``) and
    an ``emission_time_s``. Amplitudes are blended with trilinear weights and
    delays are projected from the corner to the waymark, exactly as the paper
    describes for four-point (here up to eight-point) interpolation.
    """
    sound_speed = float(sound_speed_m_s)
    if not np.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError("Sound speed must be positive")
    ranges = np.asarray(plan["range_values_m"], dtype=float)
    receiver_depths = np.asarray(plan["receiver_depth_values_m"], dtype=float)
    source_depths = np.asarray(plan["source_depth_values_m"], dtype=float)
    bearing_values = plan.get("bearing_values_deg")
    if bearing_values is None or len(bearing_values) == 0:
        bearing_values = [plan.get("reference_bearing_deg", 0.0)]
    bearings = np.asarray(bearing_values, dtype=float)
    expected = len(bearings) * len(ranges) * len(receiver_depths) * len(source_depths)
    if len(node_snapshots) != expected:
        raise ValueError(
            f"Grid snapshot count mismatch: expected {expected}, got {len(node_snapshots)}"
        )
    snapshot_by_index = {
        (
            int(snapshot.get("grid_source_depth_index", 0)),
            int(snapshot.get("grid_bearing_index", 0)),
            int(snapshot.get("grid_range_index", 0)),
            int(snapshot.get("grid_depth_index", 0)),
        ): snapshot
        for snapshot in node_snapshots
    }

    reconstructed: list[dict[str, Any]] = []
    for waymark in waymarks:
        receiver_lon = float(waymark["receiver_lon"])
        receiver_lat = float(waymark["receiver_lat"])
        receiver_depth = float(waymark["receiver_depth_m"])
        source_depth = float(waymark["depth_m"])
        source_lon = float(waymark["lon"])
        source_lat = float(waymark["lat"])
        relative_range = distance_m(source_lon, source_lat, receiver_lon, receiver_lat)
        waymark_bearing = bearing_deg(source_lon, source_lat, receiver_lon, receiver_lat)
        s0, s1, sf = _axis_bracket(source_depths, source_depth)
        b0, b1, bf = _bearing_bracket(bearings, waymark_bearing)
        r0, r1, rf = _axis_bracket(ranges, relative_range)
        z0, z1, zf = _axis_bracket(receiver_depths, receiver_depth)
        corners: dict[tuple[int, int, int, int], float] = {}
        for source_index, source_weight in ((s0, 1.0 - sf), (s1, sf)):
            for bearing_index, bearing_weight in ((b0, 1.0 - bf), (b1, bf)):
                for range_index, range_weight in ((r0, 1.0 - rf), (r1, rf)):
                    for depth_index, depth_weight in ((z0, 1.0 - zf), (z1, zf)):
                        weight = (
                            float(source_weight) * float(bearing_weight)
                            * float(range_weight) * float(depth_weight)
                        )
                        if weight <= 1e-12:
                            continue
                        key = (source_index, bearing_index, range_index, depth_index)
                        corners[key] = corners.get(key, 0.0) + weight
        arrivals: list[dict[str, Any]] = []
        for key, weight in corners.items():
            snapshot = snapshot_by_index.get(key)
            if snapshot is None:
                continue
            delta_range = relative_range - float(snapshot["grid_range_m"])
            delta_depth = (
                (receiver_depth - float(snapshot["grid_depth_m"]))
                - (source_depth - float(snapshot["grid_source_depth_m"]))
            )
            for record in snapshot.get("arrivals", []):
                gain = complex(
                    float(record.get("gain_real", 0.0)),
                    float(record.get("gain_imag", 0.0)),
                ) * weight
                angle = record.get("source_angle_deg")
                correction = 0.0
                if angle is not None and np.isfinite(float(angle)):
                    radians = math.radians(float(angle))
                    correction = (
                        delta_range * math.cos(radians)
                        + delta_depth * math.sin(radians)
                    ) / sound_speed
                delay = max(0.0, float(record["delay_s"]) + correction)
                arrivals.append({
                    **record,
                    "delay_s": delay,
                    "amplitude": abs(gain),
                    "phase_deg": math.degrees(math.atan2(gain.imag, gain.real)),
                    "gain_real": gain.real,
                    "gain_imag": gain.imag,
                    "grid_weight": weight,
                    "grid_source_depth_index": key[0],
                    "grid_bearing_index": key[1],
                    "grid_range_index": key[2],
                    "grid_depth_index": key[3],
                })
        reconstructed.append({
            **waymark,
            "arrivals": arrivals,
            "grid_field": {"corners": list(corners.keys())},
        })
    return reconstructed


def _bearing_bracket(values: np.ndarray, target: float) -> tuple[int, int, float]:
    """Circular bracket of a target bearing between sorted grid bearings."""
    count = len(values)
    if count == 1:
        return 0, 0, 0.0
    t = float(target) % 360.0
    upper = int(np.searchsorted(values, t, side="right")) % count
    lower = (upper - 1) % count
    span = (float(values[upper]) - float(values[lower])) % 360.0
    if span <= 1e-9:
        span = 360.0
    fraction = ((t - float(values[lower])) % 360.0) / span
    return lower, upper, float(np.clip(fraction, 0.0, 1.0))



def _axis_bracket(values: np.ndarray, target: float) -> tuple[int, int, float]:
    """Return lower/upper indices and the normalized interpolation fraction."""
    if len(values) == 1:
        return 0, 0, 0.0
    upper = int(np.searchsorted(values, target, side="right"))
    upper = min(max(upper, 1), len(values) - 1)
    lower = upper - 1
    span = float(values[upper] - values[lower])
    fraction = 0.0 if span <= 0 else (float(target) - float(values[lower])) / span
    return lower, upper, float(np.clip(fraction, 0.0, 1.0))


def _depth_axis(waymarks: Sequence[Mapping[str, Any]], spacing_m: float) -> np.ndarray:
    depths = np.asarray([float(point["depth_m"]) for point in waymarks], dtype=float)
    minimum = float(np.min(depths))
    maximum = float(np.max(depths))
    if maximum - minimum <= 1e-9:
        return np.asarray([minimum], dtype=float)
    spacing = max(0.01, float(spacing_m))
    intervals = max(1, int(math.ceil((maximum - minimum) / spacing)))
    return np.linspace(minimum, maximum, intervals + 1, dtype=float)


def build_grid_waymark_plan(
    route: Sequence[Mapping[str, Any]],
    speed_kn: float,
    grid_spacing_m: float,
    *,
    output_spacing_m: float = GRID_WAYMARK_OUTPUT_SPACING_M,
    depth_spacing_m: float = 50.0,
) -> dict[str, Any]:
    """Create a route-distance/source-depth grid and dense output waymarks.

    ``grid_spacing_m`` controls expensive Bellhop evaluations.  Output
    waymarks are normally denser and are reconstructed from the grid.
    Original route vertices are retained by ``build_waypoints`` on both axes.
    """
    grid_spacing = float(grid_spacing_m)
    output_spacing = min(grid_spacing, float(output_spacing_m))
    if not np.isfinite(grid_spacing) or grid_spacing <= 0:
        raise ValueError("Grid Waymark spacing must be positive")
    if not np.isfinite(output_spacing) or output_spacing <= 0:
        raise ValueError("Grid Waymark output spacing must be positive")

    distance_nodes = build_waypoints(route, speed_kn, grid_spacing)
    waymarks = build_waypoints(route, speed_kn, output_spacing)
    depth_values = _depth_axis(waymarks, depth_spacing_m)
    node_count = len(distance_nodes) * len(depth_values)
    if node_count > MAX_GRID_NODES:
        raise ValueError(
            f"Grid Waymark requires {node_count} Bellhop nodes; increase the grid spacing"
        )
    if len(waymarks) > MAX_GRID_WAYMARKS:
        raise ValueError(
            f"Grid Waymark requires {len(waymarks)} output waymarks; shorten the route"
        )

    nodes: list[dict[str, Any]] = []
    for distance_index, point in enumerate(distance_nodes):
        for depth_index, depth in enumerate(depth_values):
            nodes.append({
                **point,
                "depth_m": float(depth),
                "grid_distance_index": distance_index,
                "grid_depth_index": depth_index,
                "grid_distance_m": float(point["distance_m"]),
                "grid_depth_m": float(depth),
            })
    return {
        "waymarks": waymarks,
        "nodes": nodes,
        "distance_values_m": np.asarray(
            [float(point["distance_m"]) for point in distance_nodes], dtype=float
        ),
        "depth_values_m": depth_values,
        "grid_spacing_m": grid_spacing,
        "output_spacing_m": output_spacing,
    }


def _corner_weights(
    x0: int, x1: int, z0: int, z1: int, wx: float, wz: float
) -> dict[tuple[int, int], float]:
    weights: dict[tuple[int, int], float] = {}
    for key, weight in (
        ((x0, z0), (1.0 - wx) * (1.0 - wz)),
        ((x0, z1), (1.0 - wx) * wz),
        ((x1, z1), wx * wz),
        ((x1, z0), wx * (1.0 - wz)),
    ):
        weights[key] = weights.get(key, 0.0) + float(weight)
    return {key: weight for key, weight in weights.items() if weight > 1e-12}


def interpolate_grid_waymarks(
    plan: Mapping[str, Any],
    node_snapshots: Sequence[Mapping[str, Any]],
    *,
    sound_speed_m_s: float = 1500.0,
) -> list[dict[str, Any]]:
    """Reconstruct dense waymark arrivals from surrounding grid nodes.

    Following the paper, arrivals are gathered rather than path-wise averaged:
    every corner arrival is amplitude-weighted and its delay is projected from
    the corner to the waymark using the source ray angle.
    """
    sound_speed = float(sound_speed_m_s)
    if not np.isfinite(sound_speed) or sound_speed <= 0:
        raise ValueError("Sound speed must be positive")
    distance_values = np.asarray(plan["distance_values_m"], dtype=float)
    depth_values = np.asarray(plan["depth_values_m"], dtype=float)
    expected = len(distance_values) * len(depth_values)
    if len(node_snapshots) != expected:
        raise ValueError(
            f"Grid snapshot count mismatch: expected {expected}, got {len(node_snapshots)}"
        )
    snapshot_by_index = {
        (int(snapshot["grid_distance_index"]), int(snapshot["grid_depth_index"])): snapshot
        for snapshot in node_snapshots
    }

    reconstructed: list[dict[str, Any]] = []
    for waymark in plan["waymarks"]:
        distance = float(waymark["distance_m"])
        depth = float(waymark["depth_m"])
        x0, x1, wx = _axis_bracket(distance_values, distance)
        z0, z1, wz = _axis_bracket(depth_values, depth)
        arrivals: list[dict[str, Any]] = []
        corner_metadata = []
        for (distance_index, depth_index), weight in _corner_weights(
            x0, x1, z0, z1, wx, wz
        ).items():
            snapshot = snapshot_by_index[(distance_index, depth_index)]
            delta_distance = distance - float(snapshot["grid_distance_m"])
            delta_depth = depth - float(snapshot["grid_depth_m"])
            corner_metadata.append({
                "distance_index": distance_index,
                "depth_index": depth_index,
                "weight": weight,
            })
            for record in snapshot.get("arrivals", []):
                gain = complex(
                    float(record.get("gain_real", 0.0)),
                    float(record.get("gain_imag", 0.0)),
                ) * weight
                angle = record.get("source_angle_deg")
                correction = 0.0
                if angle is not None and np.isfinite(float(angle)):
                    radians = math.radians(float(angle))
                    correction = (
                        delta_distance * math.cos(radians)
                        + delta_depth * math.sin(radians)
                    ) / sound_speed
                delay = max(0.0, float(record["delay_s"]) + correction)
                arrivals.append({
                    **record,
                    "delay_s": delay,
                    "amplitude": abs(gain),
                    "phase_deg": math.degrees(math.atan2(gain.imag, gain.real)),
                    "gain_real": gain.real,
                    "gain_imag": gain.imag,
                    "grid_weight": weight,
                    "grid_distance_index": distance_index,
                    "grid_depth_index": depth_index,
                })
        reconstructed.append({
            **waymark,
            "arrivals": arrivals,
            "grid_waymark": {"corners": corner_metadata},
        })
    return reconstructed
