from __future__ import annotations

import unittest

import numpy as np

from backworker.services.grid_waymark import (
    build_grid_waymark_plan,
    build_relative_field_plan,
    destination_lonlat,
    distance_m,
    interpolate_grid_waymarks,
    interpolate_relative_field_waymarks,
)
from backworker.services.waypoint_channel import WaypointChannel


class GridWaymarkTests(unittest.TestCase):
    def test_plan_uses_coarse_grid_and_dense_output_waymarks(self) -> None:
        route = [
            {"lon": 0.0, "lat": 0.0, "depth_m": 20.0},
            {"lon": 0.002, "lat": 0.0, "depth_m": 20.0},
        ]
        plan = build_grid_waymark_plan(
            route, speed_kn=10.0, grid_spacing_m=200.0, output_spacing_m=50.0
        )

        self.assertGreater(len(plan["waymarks"]), len(plan["distance_values_m"]))
        self.assertEqual(len(plan["depth_values_m"]), 1)
        self.assertEqual(len(plan["nodes"]), len(plan["distance_values_m"]))

    def test_center_waymark_gathers_four_weighted_corner_arrivals(self) -> None:
        plan = {
            "distance_values_m": [0.0, 100.0],
            "depth_values_m": [10.0, 20.0],
            "waymarks": [{
                "lon": 0.0,
                "lat": 0.0,
                "depth_m": 15.0,
                "distance_m": 50.0,
                "emission_time_s": 10.0,
            }],
        }
        snapshots = []
        for distance_index, distance in enumerate((0.0, 100.0)):
            for depth_index, depth in enumerate((10.0, 20.0)):
                snapshots.append({
                    "grid_distance_index": distance_index,
                    "grid_depth_index": depth_index,
                    "grid_distance_m": distance,
                    "grid_depth_m": depth,
                    "arrivals": [{
                        "delay_s": 1.0,
                        "amplitude": 1.0,
                        "phase_deg": 0.0,
                        "gain_real": 1.0,
                        "gain_imag": 0.0,
                        "source_angle_deg": 0.0,
                        "arrival_angle_deg": 0.0,
                        "top_bounces": 0,
                        "bottom_bounces": 0,
                    }],
                })

        result = interpolate_grid_waymarks(plan, snapshots, sound_speed_m_s=100.0)
        arrivals = result[0]["arrivals"]
        self.assertEqual(len(arrivals), 4)
        self.assertAlmostEqual(sum(item["gain_real"] for item in arrivals), 1.0)
        self.assertTrue(all(abs(item["amplitude"] - 0.25) < 1e-12 for item in arrivals))
        self.assertEqual(sorted(round(item["delay_s"], 6) for item in arrivals), [0.5, 0.5, 1.5, 1.5])

    def test_reconstructed_grid_snapshots_feed_existing_continuous_channel(self) -> None:
        plan = {
            "distance_values_m": [0.0, 100.0],
            "depth_values_m": [20.0],
            "waymarks": [
                {"lon": 0.0, "lat": 0.0, "depth_m": 20.0, "distance_m": distance,
                 "emission_time_s": distance / 10.0}
                for distance in (0.0, 50.0, 100.0)
            ],
        }
        snapshots = []
        for distance_index, (distance, delay) in enumerate(((0.0, 1.0), (100.0, 2.0))):
            snapshots.append({
                "grid_distance_index": distance_index,
                "grid_depth_index": 0,
                "grid_distance_m": distance,
                "grid_depth_m": 20.0,
                "arrivals": [{
                    "delay_s": delay,
                    "amplitude": 1.0,
                    "phase_deg": 0.0,
                    "gain_real": 1.0,
                    "gain_imag": 0.0,
                    "source_angle_deg": 0.0,
                    "arrival_angle_deg": 0.0,
                    "top_bounces": 0,
                    "bottom_bounces": 0,
                }],
            })
        reconstructed = interpolate_grid_waymarks(plan, snapshots, sound_speed_m_s=100.0)
        channel = WaypointChannel(reconstructed)
        received = channel.receive(
            np.linspace(1.0, 12.0, 24),
            lambda emission_time: np.ones(np.asarray(emission_time).shape, complex),
        )
        self.assertTrue(np.all(np.isfinite(received)))
        self.assertGreater(float(np.max(np.abs(received))), 0.0)

    def test_relative_field_plan_is_trajectory_independent(self) -> None:
        plan = build_relative_field_plan(
            reference_lon=110.0,
            reference_lat=15.0,
            reference_bearing_deg=90.0,
            range_values_m=[0.0, 100.0, 200.0],
            receiver_depth_values_m=[30.0, 60.0],
            source_depth_values_m=[50.0],
        )
        self.assertEqual(len(plan["nodes"]), 3 * 2 * 1)
        # 零距离节点会轻微偏移，避免源/接收重合导致 Bellhop 退化。
        first = plan["nodes"][0]
        self.assertGreater(distance_m(first["lon"], first["lat"], first["receiver_lon"], first["receiver_lat"]), 0.0)
        # 节点只记录相对几何，不包含任何具体航迹信息。
        self.assertNotIn("emission_time_s", first)

    def test_relative_field_interpolates_waymark_from_surrounding_nodes(self) -> None:
        plan = {
            "range_values_m": np.asarray([0.0, 100.0]),
            "receiver_depth_values_m": np.asarray([10.0, 20.0]),
            "source_depth_values_m": np.asarray([5.0]),
        }
        snapshots = []
        for range_index, (relative_range, delay) in enumerate(((0.0, 1.0), (100.0, 2.0))):
            for depth_index, depth in enumerate((10.0, 20.0)):
                snapshots.append({
                    "grid_source_depth_index": 0,
                    "grid_range_index": range_index,
                    "grid_depth_index": depth_index,
                    "grid_source_depth_m": 5.0,
                    "grid_range_m": relative_range,
                    "grid_depth_m": depth,
                    "arrivals": [{
                        "delay_s": delay,
                        "amplitude": 1.0,
                        "phase_deg": 0.0,
                        "gain_real": 1.0,
                        "gain_imag": 0.0,
                        "source_angle_deg": 0.0,
                        "arrival_angle_deg": 0.0,
                        "top_bounces": 0,
                        "bottom_bounces": 0,
                    }],
                })
        receiver_lon, receiver_lat = destination_lonlat(0.0, 0.0, 90.0, 50.0)
        waymarks = [{
            "lon": 0.0,
            "lat": 0.0,
            "depth_m": 5.0,
            "receiver_lon": receiver_lon,
            "receiver_lat": receiver_lat,
            "receiver_depth_m": 15.0,
            "emission_time_s": 0.0,
        }]
        result = interpolate_relative_field_waymarks(
            plan, snapshots, waymarks, sound_speed_m_s=100.0
        )
        arrivals = result[0]["arrivals"]
        self.assertEqual(len(arrivals), 4)
        self.assertAlmostEqual(sum(item["gain_real"] for item in arrivals), 1.0)
        self.assertTrue(all(abs(item["amplitude"] - 0.25) < 1e-9 for item in arrivals))
        self.assertTrue(all(abs(item["delay_s"] - 1.5) < 1e-6 for item in arrivals))

    def test_relative_field_rejects_snapshot_count_mismatch(self) -> None:
        plan = {
            "range_values_m": np.asarray([0.0, 100.0]),
            "receiver_depth_values_m": np.asarray([10.0]),
            "source_depth_values_m": np.asarray([5.0]),
        }
        with self.assertRaises(ValueError):
            interpolate_relative_field_waymarks(plan, [], [])

    def test_relative_field_interpolates_between_fixed_bearing_planes(self) -> None:
        plan = {
            "bearing_values_deg": np.asarray([0.0, 90.0]),
            "range_values_m": np.asarray([100.0]),
            "receiver_depth_values_m": np.asarray([15.0]),
            "source_depth_values_m": np.asarray([50.0]),
        }
        snapshots = []
        for bearing_index, (bearing, delay) in enumerate(((0.0, 1.0), (90.0, 2.0))):
            snapshots.append({
                "grid_source_depth_index": 0,
                "grid_bearing_index": bearing_index,
                "grid_range_index": 0,
                "grid_depth_index": 0,
                "grid_source_depth_m": 50.0,
                "grid_bearing_deg": bearing,
                "grid_range_m": 100.0,
                "grid_depth_m": 15.0,
                "arrivals": [{
                    "delay_s": delay,
                    "amplitude": 1.0,
                    "phase_deg": 0.0,
                    "gain_real": 1.0,
                    "gain_imag": 0.0,
                    "source_angle_deg": 0.0,
                    "arrival_angle_deg": 0.0,
                    "top_bounces": 0,
                    "bottom_bounces": 0,
                }],
            })
        receiver_lon, receiver_lat = destination_lonlat(0.0, 0.0, 45.0, 100.0)
        waymarks = [{
            "lon": 0.0,
            "lat": 0.0,
            "depth_m": 50.0,
            "receiver_lon": receiver_lon,
            "receiver_lat": receiver_lat,
            "receiver_depth_m": 15.0,
            "emission_time_s": 0.0,
        }]
        result = interpolate_relative_field_waymarks(
            plan, snapshots, waymarks, sound_speed_m_s=100.0
        )
        arrivals = result[0]["arrivals"]
        self.assertEqual(len(arrivals), 2)
        self.assertAlmostEqual(sum(item["gain_real"] for item in arrivals), 1.0)
        self.assertTrue(all(abs(item["grid_weight"] - 0.5) < 1e-9 for item in arrivals))
        self.assertEqual(sorted(round(item["delay_s"], 6) for item in arrivals), [1.0, 2.0])

    def test_relative_field_waymarks_feed_existing_continuous_channel(self) -> None:
        plan = {
            "range_values_m": np.asarray([0.0, 100.0]),
            "receiver_depth_values_m": np.asarray([15.0]),
            "source_depth_values_m": np.asarray([50.0]),
        }
        snapshots = []
        for range_index, (relative_range, delay) in enumerate(((0.0, 1.0), (100.0, 2.0))):
            snapshots.append({
                "grid_source_depth_index": 0,
                "grid_range_index": range_index,
                "grid_depth_index": 0,
                "grid_source_depth_m": 50.0,
                "grid_range_m": relative_range,
                "grid_depth_m": 15.0,
                "arrivals": [{
                    "delay_s": delay,
                    "amplitude": 1.0,
                    "phase_deg": 0.0,
                    "gain_real": 1.0,
                    "gain_imag": 0.0,
                    "source_angle_deg": 0.0,
                    "arrival_angle_deg": 0.0,
                    "top_bounces": 0,
                    "bottom_bounces": 0,
                }],
            })
        waymarks = []
        for index, relative_range in enumerate((0.0, 50.0, 100.0)):
            receiver_lon, receiver_lat = destination_lonlat(0.0, 0.0, 90.0, relative_range)
            waymarks.append({
                "lon": 0.0,
                "lat": 0.0,
                "depth_m": 50.0,
                "receiver_lon": receiver_lon,
                "receiver_lat": receiver_lat,
                "receiver_depth_m": 15.0,
                "emission_time_s": index * 5.0,
            })
        reconstructed = interpolate_relative_field_waymarks(
            plan, snapshots, waymarks, sound_speed_m_s=100.0
        )
        channel = WaypointChannel(reconstructed)
        received = channel.receive(
            np.linspace(1.0, 12.0, 24),
            lambda emission_time: np.ones(np.asarray(emission_time).shape, complex),
        )
        self.assertTrue(np.all(np.isfinite(received)))
        self.assertGreater(float(np.max(np.abs(received))), 0.0)


if __name__ == "__main__":
    unittest.main()
