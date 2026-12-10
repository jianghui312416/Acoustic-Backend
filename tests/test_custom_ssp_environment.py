from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np

from backworker import acoustic_environment, backend_worker
from backworker.bellhop_model import results, runner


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


class _IslandTopography:
    def sample(self, lon, _lat):
        elevation = np.full(np.asarray(lon).shape, -800.0, dtype=np.float64)
        if elevation.size >= 4:
            elevation[2] = 25.0
            elevation[3:] = -900.0
        return elevation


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


def test_gebco_sections_use_at_most_450_m_spacing_and_block_behind_land():
    ranges = acoustic_environment.terrain_range_samples(2.0, 0.5)
    assert ranges[-1] == 2.5
    assert 2.0 in ranges
    assert np.max(np.diff(ranges)) <= 0.45 + 1.0e-12

    grid = _grid()
    environment = {
        "depth_m": np.asarray([0.0, 2000.0]),
        "sound_speed_mps": np.full((2, 2, 2), 1500.0),
    }
    bathymetry = {
        "depth_m": np.full((2, 2), 1000.0),
        "land_mask": np.zeros((2, 2), dtype=bool),
    }
    altimetry = {"elevation_m": np.zeros((2, 2))}
    bottom_geoacoustics = {
        "mode": "fixed", "source": "test", "interpolation": "linear",
        "fields": {},
    }
    section = acoustic_environment.sample_2d_slice(
        grid, environment, bathymetry, altimetry, bottom_geoacoustics,
        90.0, 2.0, 3,
        topography=_IslandTopography(), source_lon=120.05, source_lat=30.05,
    )

    assert section["terrain_profile_source"] == "GEBCO-bilinear-450m"
    assert np.max(np.diff(section["range_km"])) <= 0.45 + 1.0e-12
    assert np.all(section["land_mask"][2:])
    assert np.all(section["bottom_depth_m"][2:] == 1.0)


def test_portal_section_exports_backend_terrain_mask():
    payload = backend_worker._build_section_sampling({
        "range_km": np.asarray([0.0, 0.45, 0.9]),
        "bottom_depth_m": np.asarray([800.0, 1.0, 1.0]),
    }, 3)

    assert payload["terrainMask"] == [0, 1, 1]
    assert payload["terrainSource"] == "GEBCO-bilinear-450m"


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


def test_tl_only_export_skips_all_ray_products(tmp_path):
    source = {"rays": [], "tl": {}}
    with (
        patch.object(results, "write_tl3d_nc") as write_tl3d,
        patch.object(results, "write_tl_section_nc") as write_tl2d,
        patch.object(results, "write_ray3d_nc") as write_ray3d,
        patch.object(results, "write_ray_section_nc") as write_ray2d,
        patch.object(results, "build_interactive_json") as build_interactive,
    ):
        exported = results.export_job_results(
            [source], {"compute_rays": False}, tmp_path, {}
        )

    write_tl3d.assert_called_once()
    write_tl2d.assert_called_once()
    write_ray3d.assert_not_called()
    write_ray2d.assert_not_called()
    build_interactive.assert_not_called()
    assert exported["ray_count"] == 0
    assert exported["files"] == ["tl3d_depth_theta_range.nc", "tl2d_section.nc"]


def test_tl_only_parser_never_reads_a_ray_file(tmp_path):
    section = {
        "range_km": np.asarray([0.0, 1.0]),
        "bottom_depth_m": np.asarray([100.0, 100.0]),
        "surface_depth_m": np.asarray([0.0, 0.0]),
        "sound_speed_mps": np.asarray([[1500.0, 1500.0]]),
    }
    shade = {
        "receiver_depth_m": np.asarray([10.0, 20.0]),
        "range_km": np.asarray([0.0, 1.0]),
        "tl": np.zeros((1, 1, 2, 2), dtype=np.float64),
    }
    with (
        patch.object(results, "parse_ray_file", side_effect=AssertionError("ray parser called")),
        patch.object(results, "read_shd_bin", return_value=shade),
        patch.object(results, "align_shd_axes_to_environment", return_value=shade),
    ):
        parsed = runner._parse_2d_bearing_outputs(
            1, 0.0, tmp_path, {}, section, 1.0, 20.0, include_rays=False
        )

    assert parsed["rays"] == []
    assert parsed["header"]["bearing_index"] == 1


def test_2d_bearing_uses_field_root_bearings_directory(tmp_path):
    jobs_root = tmp_path / "jobs"
    field_dir = jobs_root / "abcdef123456"
    field_dir.mkdir(parents=True)

    with patch.object(backend_worker, "JOBS_DIR", str(jobs_root)):
        job_id, job_dir = backend_worker._portal_job_location({
            "field_task_id": "abcdef123456",
            "calculation_mode": "2d",
            "selected_section_theta_deg": 12.5,
        })

    assert job_id == "abcdef123456"
    assert Path(job_dir) == field_dir / "bearings_2d" / "bearing_001_012p500deg"


def test_2d_bearing_reuses_existing_bearing_and_appends_next_index(tmp_path):
    jobs_root = tmp_path / "jobs"
    field_dir = jobs_root / "abcdef123456"
    existing = field_dir / "bearings_2d" / "bearing_003_045p000deg"
    existing.mkdir(parents=True)

    with patch.object(backend_worker, "JOBS_DIR", str(jobs_root)):
        _job_id, reused = backend_worker._portal_job_location({
            "field_task_id": "abcdef123456",
            "calculation_mode": "2d",
            "selected_section_theta_deg": 45.0,
        })
        _job_id, appended = backend_worker._portal_job_location({
            "field_task_id": "abcdef123456",
            "calculation_mode": "2d",
            "selected_section_theta_deg": 12.5,
        })

    assert Path(reused) == existing
    assert Path(appended) == field_dir / "bearings_2d" / "bearing_004_012p500deg"


def test_2d_bearing_uses_root_bearings_even_with_sources(tmp_path):
    jobs_root = tmp_path / "jobs"
    field_dir = jobs_root / "abcdef123456"
    for index in range(1, 3):
        (field_dir / "sources" / f"source_{index:03d}").mkdir(parents=True)

    with patch.object(backend_worker, "JOBS_DIR", str(jobs_root)):
        _job_id, job_dir = backend_worker._portal_job_location({
            "field_task_id": "abcdef123456",
            "calculation_mode": "2d",
            "selected_section_theta_deg": 90.0,
        })

    assert Path(job_dir) == field_dir / "bearings_2d" / "bearing_001_090p000deg"


def test_2d_tl_response_includes_sound_speed_profile():
    section = {
        "range_km": np.asarray([0.0, 1.0]),
        "depth_m": np.asarray([0.0, 100.0]),
        "bottom_depth_m": np.asarray([200.0, 200.0]),
        "tl_db": np.asarray([[60.0, 70.0], [65.0, 75.0]]),
        "ssp_depth_m": np.asarray([0.0, 100.0, 200.0]),
        "ssp_sound_speed_mps": np.asarray([1500.0, 1490.0, 1480.0]),
    }
    with patch.object(backend_worker, "_read_tl2d_section", return_value=section):
        response = backend_worker._build_2d_transmission_loss_response(
            "unused", row=3, col=2, calc_frequency=100.0
        )

    assert response["reconstructDataVS"]["x"] == [0.0, 100.0, 200.0]
    assert response["reconstructDataVS"]["y"] == [1500.0, 1490.0, 1480.0]


def test_source_ssp_falls_back_to_retained_tl_netcdf(tmp_path):
    path = tmp_path / "tl3d_depth_theta_range.nc"
    with backend_worker.netCDF4.Dataset(path, "w") as dataset:
        dataset.createDimension("ssp_depth", 3)
        dataset.createVariable("ssp_depth_m", "f8", ("ssp_depth",))[:] = [0.0, 50.0, 100.0]
        dataset.createVariable("ssp_sound_speed_mps", "f8", ("ssp_depth",))[:] = [1500.0, 1495.0, 1490.0]

    depth, speed = backend_worker._read_source_ssp(tmp_path)

    np.testing.assert_allclose(depth, [0.0, 50.0, 100.0])
    np.testing.assert_allclose(speed, [1500.0, 1495.0, 1490.0])

