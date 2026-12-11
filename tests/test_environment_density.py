import unittest
from unittest import mock

import numpy as np

from backworker import backend_worker
from backworker.services import seawater_density


class EnvironmentDensityTests(unittest.TestCase):
    def test_sigma0_profiles_matches_ocean_front_surface_density_at_zero_depth(self):
        temperature = np.asarray([[10.0, 12.0], [8.0, 9.0]], dtype=np.float64)
        salinity = np.asarray([[35.0, 34.5], [35.1, 34.8]], dtype=np.float64)
        longitude = np.asarray([120.0, 121.0], dtype=np.float64)
        latitude = np.asarray([20.0, 21.0], dtype=np.float64)

        profiles = seawater_density.sigma0_profiles(
            temperature, salinity, np.asarray([0.0, 100.0]), longitude, latitude
        )
        surface = np.asarray([
            seawater_density.sigma0(
                temperature[0, index:index + 1].reshape(1, 1),
                salinity[0, index:index + 1].reshape(1, 1),
                longitude[index:index + 1],
                latitude[index:index + 1],
            )[0, 0]
            for index in range(longitude.size)
        ])

        self.assertEqual(profiles.shape, temperature.shape)
        np.testing.assert_allclose(profiles[0], surface, rtol=1e-10, atol=1e-10)
        self.assertTrue(np.all(np.isfinite(profiles)))

    def test_environment_density_reuses_temperature_and_salinity_profiles(self):
        depth = np.asarray([0.0, 50.0], dtype=np.float64)
        temperature_kelvin = np.asarray([[283.15, 285.15], [281.15, 282.15]])
        salinity = np.asarray([[35.0, 34.5], [35.2, 34.7]])
        original = backend_worker._env_read_query_profiles

        def source_profiles(lon, lat, data_type, time_value, **kwargs):
            if data_type == "DT_ENV_TEMP":
                return depth, temperature_kelvin
            if data_type == "DT_ENV_SALT":
                np.testing.assert_allclose(kwargs["target_depth"], depth)
                return depth, salinity
            raise AssertionError(f"unexpected source type: {data_type}")

        longitude = np.asarray([120.0, 121.0])
        latitude = np.asarray([20.0, 21.0])
        with mock.patch.object(backend_worker, "_env_read_query_profiles", source_profiles):
            result_depth, density = original(
                longitude, latitude, "DT_ENV_DENS", "2025-01-02 12:00:00"
            )

        expected = seawater_density.potential_density_profiles(
            temperature_kelvin - 273.15, salinity, depth, longitude, latitude
        )
        np.testing.assert_allclose(result_depth, depth)
        np.testing.assert_allclose(density, expected)
        self.assertTrue(np.all((density > 1000.0) & (density < 1100.0)))


if __name__ == "__main__":
    unittest.main()

