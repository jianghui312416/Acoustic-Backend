from __future__ import annotations

from pathlib import Path

import numpy as np

from backworker import acoustic_environment
from backworker.bellhop_model import runner


CUSTOM_SSP = [
    {"depth": 0.0, "speed": 1500.0},
    {"depth": 1000.0, "speed": 1480.0},
]


class _NoHycomData:
    requested_sea_state = 2
    wave_seed = None

    def read_hycom_cube(self, *_args, **_kwargs):
        raise AssertionError("custom SSP must not read HYCOM")


class _FlatTopography:
    def sample(self, lon, _lat):
        return np.full(np.asarray(lon).shape, -1300.0, dtype=np.float64)


def _grid():
    lon, lat = np.meshgrid(np.asarray([120.0, 120.1]), np.asarray([30.0, 30.1]))
    return {
        "lon": lon,
        "lat": lat,
        "source_lon": 120.05,
        "source_lat": 30.05,
        "x_rel_axis_km": np.asarray([-1.0, 1.0]),
        "y_rel_axis_km": np.asarray([-1.0, 1.0]),
    }


def _settings():
    return {
        "custom_ssp": CUSTOM_SSP,
        "bottom_geo_mode": "fixed",
        "bottom_fixed_source": "test",
        "bottom_fixed": {
            "compressional_speed_mps": 1700.0,
            "shear_speed_mps": 0.0,
            "density_g_cm3": 1.8,
            "compressional_attenuation": 0.5,
            "shear_attenuation": 0.0,
        },
    }


def test_custom_ssp_shared_environment_does_not_read_hycom():
    shared = runner._prepare_shared_source_environment(
        _NoHycomData(),
        _FlatTopography(),
        [_grid()],
        [0.0, 100.0, 500.0, 1000.0],
        _settings(),
    )

    environment, bathymetry, _altimetry, _bottom = shared.for_source(0, _grid(), 100.0)

    assert shared.temperature_cell_count == 0
    assert shared.salinity_cell_count == 0
    assert environment["depth_m"][-1] == 1300.0
    assert np.all(environment["sound_speed_mps"][:2, :, :] == np.asarray([1500.0, 1480.0])[:, None, None])
    assert bathymetry["source_bottom_depth_m"] == 1300.0


def test_acquire_skips_profile_validation_and_prefetch_for_custom_ssp(tmp_path):
    topography_file = tmp_path / "topography.bin"
    topography_file.write_bytes(b"test")
    calls = []

    class DataAccess:
        def validate(self, *, include_profiles=True):
            calls.append(("validate", include_profiles))

        def close(self):
            calls.append(("close",))

    class Source:
        def resolve_topography_file(self, _params, _config):
            return Path(topography_file)

        def build_source_grids(self, _points, _params, _settings):
            return [_grid()]

        def open_data_access(self, _params, _config):
            return DataAccess()

        def prefetch_environment(self, _data_access, _source_grids):
            raise AssertionError("custom SSP must not prefetch HYCOM")

        def open_topography(self, _path):
            return _FlatTopography()

        def prepare_shared_environment(self, _data_access, _topography, _grids, _settings):
            return object()

    prepared = acoustic_environment.acquire(
        {}, {}, {"custom_ssp": CUSTOM_SSP}, [{"lat": 30.0, "lon": 120.0}], Source()
    )
    try:
        assert calls == [("validate", False)]
    finally:
        prepared.close()

