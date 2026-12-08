"""Waypoint transmission generator. Every yielded block has absolute timestamps."""
import json
import math
import multiprocessing
import secrets
import shutil
import struct
import hashlib
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import firwin2, lfilter, fftconvolve

from ..compute_parallel import load_compute_parallel_config
from .grid_waymark import (
    GRID_WAYMARK_OUTPUT_SPACING_M,
    MAX_GRID_NODES,
    bearing_deg as grid_bearing_deg,
    build_grid_waymark_plan,
    build_relative_field_plan,
    distance_m as grid_distance_m,
    interpolate_grid_waymarks,
    interpolate_relative_field_waymarks,
)
from .channel_impulse_response import (
    _build_impulse_response,
    _find_template_environment,
    _generate_arrivals,
    _records_at_point,
)
from .waypoint_channel import WaypointChannel, build_waypoints


_COMPUTE_PARALLEL = load_compute_parallel_config()
WAYPOINT_WORKER_COUNT = _COMPUTE_PARALLEL["WAYPOINT_WORKER_COUNT"]
# 外层 spawn 进程隔离 NetCDF/HDF5 原生状态。解析三路径模型可以继续在
# 每个进程内使用线程；Bellhop 会读写 NetCDF4，因此每个进程强制单线程。
# Windows 的 netCDF4/HDF5 即使访问不同文件也不保证线程安全，否则可能报
# “NetCDF: Problem with HDF5 dimscales”。
WAYPOINT_THREADS_PER_PROCESS = _COMPUTE_PARALLEL["WAYPOINT_THREADS_PER_PROCESS"]


def _safe_waypoint_thread_count(config, requested, item_count):
    """Return a thread count that is safe for the selected propagation model."""
    count = max(1, min(int(requested or 1), max(1, int(item_count or 1))))
    if str(config.get('propagation_model', '')).strip().lower() == 'bellhop':
        return 1
    return count


class IncrementalWavWriter:
    def __init__(self, path, sample_rate):
        self._stream = open(path, 'wb')
        self._data_bytes = 0
        self._stream.write(b'RIFF')
        self._stream.write(struct.pack('<I', 0))
        self._stream.write(b'WAVEfmt ')
        self._stream.write(struct.pack('<IHHIIHH', 16, 1, 1, int(sample_rate),
                                       int(sample_rate)*2, 2, 16))
        self._stream.write(b'data')
        self._stream.write(struct.pack('<I', 0))
        self._stream.flush()

    def write(self, samples):
        pcm = np.rint(np.clip(samples, -1, 1)*32767).astype('<i2').tobytes()
        self._stream.write(pcm)
        self._data_bytes += len(pcm)
        self._update_header()

    def _update_header(self):
        self._stream.seek(4)
        self._stream.write(struct.pack('<I', 36 + self._data_bytes))
        self._stream.seek(40)
        self._stream.write(struct.pack('<I', self._data_bytes))
        self._stream.seek(0, 2)
        self._stream.flush()

    def close(self):
        if self._stream is not None:
            self._update_header()
            self._stream.close()
            self._stream = None


class StreamingFilter:
    def __init__(self, coefficients):
        self.b = coefficients
        self.state = np.zeros(len(coefficients)-1)

    def __call__(self, samples):
        output, self.state = lfilter(self.b, [1.], samples, zi=self.state)
        return output


class StreamingMonitorNormalizer:
    """Make low-level ADC samples audible without changing stored chain data.

    The ADC-normalized stream is often tens of dB below digital full scale.  If
    it is written directly to a 16-bit monitor WAV it is quantized mostly to
    zero.  This stateful gain stages only the listening copy; NPZ samples,
    spectrograms, ADC codes and calibrated pressure remain untouched.
    """

    def __init__(self, target_peak=.8, maximum_gain_db=100.):
        self.target_peak = float(target_peak)
        self.maximum_gain = 10. ** (float(maximum_gain_db) / 20.)
        self.gain = None

    @property
    def gain_db(self):
        gain = 1. if self.gain is None else max(float(self.gain), 1e-30)
        return 20. * math.log10(gain)

    def __call__(self, samples):
        values = np.asarray(samples, dtype=float)
        if not len(values):
            return values.copy()
        magnitude = np.abs(values)
        # A high percentile avoids a single impulse controlling an entire
        # two-second block while retaining the relative level within it.
        reference = float(np.percentile(magnitude, 99.9))
        desired = min(self.maximum_gain, self.target_peak / max(reference, 1e-12))
        if self.gain is None:
            start_gain = desired
        else:
            start_gain = float(self.gain)
            # Reduce gain quickly when a louder block arrives; restore it more
            # slowly to prevent audible pumping between Waypoint blocks.
            if desired < start_gain:
                desired = max(desired, start_gain / 16.)
            else:
                desired = min(desired, start_gain * 2.)
        self.gain = desired
        gain_curve = np.geomspace(max(start_gain, 1e-30), max(desired, 1e-30), len(values))
        # Soft limiting prevents a transient from hard-clipping the monitor.
        return np.tanh(values * gain_curve)


class TimedWaypointChannel:
    """A route channel placed on the shared simulation timeline."""

    def __init__(self, snapshots, offset_s=0.0):
        self.channel = WaypointChannel(snapshots)
        self.offset_s = float(offset_s)
        self.tracks = self.channel.tracks

    def receive(self, receiver_times, source):
        offset = self.offset_s
        return self.channel.receive(
            np.asarray(receiver_times, dtype=float) - offset,
            lambda emission_time: source(np.asarray(emission_time) + offset),
        )


def _calculate_waypoint(index, point, config, jobs_dir, core, output):
    """Calculate and persist one independent Bellhop/analytic snapshot."""
    from .. import signal_transmission_service as s
    station = {
        **config,
        'source_lon': point['lon'],
        'source_lat': point['lat'],
        'source_depth_m': point['depth_m'],
        # 双端运动：每个源站位可在同刻携带移动接收端的位置；缺省沿用固定接收器。
        'receiver_lon': point.get('receiver_lon', config['receiver_lon']),
        'receiver_lat': point.get('receiver_lat', config['receiver_lat']),
        'receiver_depth_m': point.get('receiver_depth_m', config['receiver_depth_m']),
        'allow_empty_arrivals': True,
    }
    response = (
        s._bellhop_multipath(station, core)
        if config['propagation_model'] == 'bellhop'
        else s._analytic_multipath(station)
    )
    records = response.get('raw_arrivals')
    taps = []
    for record in records or response['impulse_response']:
        phase = math.radians(record['phase_deg'])
        taps.append({
            **record,
            'gain_real': record['amplitude'] * math.cos(phase),
            'gain_imag': record['amplitude'] * math.sin(phase),
        })
    raw_path = response.get('raw_arrival_file')
    if raw_path:
        shutil.copy2(
            Path(jobs_dir) / response['job_id'] / raw_path,
            output / f'waypoint_{index:04d}.arr',
        )
    elif config['propagation_model'] == 'bellhop':
        raise ValueError('缺少原始.arr文件，无法建立可追溯信道。')
    snapshot = {**point, 'arrivals': taps, 'bellhop': response}
    (output / f'waypoint_{index:04d}.json').write_text(
        json.dumps(snapshot, ensure_ascii=False), encoding='utf-8'
    )
    return snapshot


def _calculate_waypoint_process(task):
    """Single-waypoint process entry (kept for compatibility)."""
    index, point, config, jobs_dir, output = task
    core = None
    if config['propagation_model'] == 'bellhop':
        # Import inside the child so netCDF4 and its C DLL are never shared by
        # concurrent Waypoint calculations in the backend process.
        from .. import backend_worker as core
    snapshot = _calculate_waypoint(
        index, point, config, jobs_dir, core, Path(output)
    )
    return index, snapshot


def _calculate_waypoint_chunk_process(task):
    """Process entry: run a chunk; Bellhop stays single-threaded per process."""
    chunk, threads_per_process = task
    if not chunk:
        return []
    config = chunk[0][2]
    core = None
    if config['propagation_model'] == 'bellhop':
        # 子进程内导入，保证 NetCDF4/HDF5 原生状态在每个进程内独立；
        # _safe_waypoint_thread_count 会禁止本进程再并发进入 HDF5。
        from .. import backend_worker as core

    def run_one(item):
        index, point, item_config, jobs_dir, output = item
        snapshot = _calculate_waypoint(
            index, point, item_config, jobs_dir, core, Path(output)
        )
        if snapshot is None:
            raise RuntimeError(f'Waypoint {index + 1} 没有返回有效结果。')
        return index, snapshot

    worker_count = _safe_waypoint_thread_count(
        config, threads_per_process, len(chunk)
    )
    if worker_count <= 1:
        return [run_one(item) for item in chunk]
    results = []
    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix='waypoint'
    ) as pool:
        futures = [pool.submit(run_one, item) for item in chunk]
        try:
            for future in as_completed(futures):
                results.append(future.result())
        except Exception:
            for future in futures:
                future.cancel()
            raise
    return results


def _waypoint_chunk_indices(total, process_count):
    """Split indices into round-robin chunks (about 2 chunks per process)."""
    total = max(0, int(total))
    if total == 0:
        return []
    processes = max(1, min(int(process_count or 1), total))
    chunk_count = max(1, min(total, processes * 2))
    chunks = [[] for _ in range(chunk_count)]
    for index in range(total):
        chunks[index % chunk_count].append(index)
    return [chunk for chunk in chunks if chunk]


def _calculate_waypoints(
    points, config, jobs_dir, core, output, progress, cancelled,
    process_worker=_calculate_waypoint_chunk_process,
    process_count=WAYPOINT_WORKER_COUNT,
    threads_per_process=WAYPOINT_THREADS_PER_PROCESS,
):
    """按模型安全策略并行计算 Waypoint，并保持原始顺序。"""
    del core  # Bellhop core is imported independently inside every child.
    total = len(points)
    if total == 0:
        return []
    snapshots = [None] * total
    processes = max(1, min(int(process_count or 1), total))
    requested_threads = max(1, int(threads_per_process or 1))
    # Enforce the safety rule here as well as in the child entry so custom
    # process workers and future call sites cannot re-enable Bellhop threads.
    threads = _safe_waypoint_thread_count(config, requested_threads, total)
    # 拆成比进程数更多的块：每个进程一次处理一块，块内再开线程。
    tasks = []
    for chunk_indices in _waypoint_chunk_indices(total, processes):
        chunk = [
            (index, points[index], config, str(jobs_dir), str(output))
            for index in chunk_indices
        ]
        tasks.append((chunk, threads))
    if not tasks:
        return []
    active_processes = min(processes, len(tasks))
    executor = ProcessPoolExecutor(
        max_workers=active_processes,
        mp_context=multiprocessing.get_context('spawn'),
    )
    futures = {executor.submit(process_worker, task): task for task in tasks}
    completed = 0
    try:
        for future in as_completed(futures):
            if cancelled.is_set():
                return None
            try:
                chunk_results = future.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f'Waypoint 并行计算失败：{exc}') from exc
            for result_index, snapshot in chunk_results:
                if snapshot is None:
                    return None
                if not (0 <= result_index < total):
                    raise RuntimeError(f'Waypoint 并行结果索引越界：{result_index}')
                snapshots[result_index] = snapshot
            completed += len(chunk_results)
            progress(
                'waypoint',
                round(50 * completed / total),
                f'已完成Waypoint {completed}/{total}'
                f'（{active_processes}进程 × 每进程最多{threads}线程'
                f'{"，HDF5安全模式" if threads == 1 and config.get("propagation_model") == "bellhop" else ""}）',
            )
    finally:
        if cancelled.is_set():
            for future in futures:
                future.cancel()
        # Running children finish their isolated job directories before the
        # pool exits; queued tasks are cancelled after a disconnect/failure.
        executor.shutdown(wait=True, cancel_futures=True)
    if any(snapshot is None for snapshot in snapshots):
        return None
    return snapshots


def _nearest_field_template(templates, bearing_deg):
    target = float(bearing_deg or 0.0) % 360.0
    return min(
        templates,
        key=lambda item: abs(((float(item['bearing']) - target + 180.0) % 360.0) - 180.0),
    )


def _prepare_field_templates(nodes, config, jobs_dir, core, output, progress=None, cancelled=None):
    """Prepare one Bellhop ENV template per fixed bearing, once per run/process.

    All Grid Waymark nodes share the same reference source position and source
    depth; only bearing/range/receiver depth change.  The expensive environment
    read + 2D TL run is therefore done once per bearing here (serial, NetCDF
    safe), and worker threads later only run Bellhop arrivals (.arr), which do
    not touch NetCDF/HDF5.
    """
    if not nodes:
        return []
    bearings = sorted({float(node.get('grid_bearing_deg', 0.0)) % 360.0 for node in nodes})
    reference_lon = float(nodes[0]['lon'])
    reference_lat = float(nodes[0]['lat'])
    source_depth = float(nodes[0]['depth_m'])
    max_range_m = max(float(node['grid_range_m']) for node in nodes)
    max_receiver_depth = max(float(node['receiver_depth_m']) for node in nodes)
    frequencies = config.get('frequencies_hz') or [1000.0]
    frequency = int(round(float(np.mean(frequencies))))
    templates = []
    total = max(1, len(bearings))
    for index, bearing in enumerate(bearings, 1):
        if cancelled is not None and cancelled.is_set():
            return templates
        if progress:
            progress(
                'grid_waymark', round(10 * (index - 1) / total),
                f'准备发射区域固定网格模板：方位 {bearing:g}°（{index}/{total}）',
            )
        portal_request = {
            'coordX': reference_lon,
            'coordY': reference_lat,
            'srcDepth': source_depth,
            'range': (max_range_m / 1000.0 + 1.0) / 1.852,
            'azimuth': float(bearing),
            'minFreq': frequency,
            'maxFreq': frequency,
            'grazingAngle': 0.0,
            'beamWidth': 180.0,
            'receiverDepthMax': max_receiver_depth,
            'dataSource': config.get('dataSource', 'EnvReanalysis'),
            'dataType': config.get('dataType', 'DT_ENV_SOUND'),
            'time': config.get('time', ''),
            'timeRes': config.get('timeRes', 0),
            'coherent': False,
            'isWaterChanged': True,
        }
        params, _row, _col = core._portal_2d_tl_params(portal_request)
        params.update({
            'n_rd': 2, 'n_range': 2,
            'tl_n_rd': 16, 'tl_n_range': 16,
        })
        # 模板阶段串行读取 NetCDF/HDF5，并与同进程其它请求共享访问锁。
        from ..netcdf_access_lock import locked as netcdf_read_locked
        with netcdf_read_locked():
            job_id, job_dir, _ = core._run_portal_job(params)
        template_path = _find_template_environment(Path(job_dir), float(bearing))
        templates.append({
            'bearing': float(bearing),
            'job_id': str(job_id),
            'job_dir': str(job_dir),
            'template_path': str(template_path),
        })
    if progress:
        progress('grid_waymark', 10, f'固定网格模板就绪：{len(templates)} 个方位')
    return templates


def _field_node_snapshot(node, template, config):
    """Run one Bellhop arrivals case (no NetCDF) for a grid node."""
    range_km = max(0.001, float(node['grid_range_m']) / 1000.0)
    receiver_depth = float(node['receiver_depth_m'])
    beam_count = int(config.get('arrival_beam_count') or 2001)
    alpha_min = -abs(float(config.get('depression_angle_deg') or 45.0))
    alpha_max = abs(float(config.get('elevation_angle_deg') or 45.0))
    arrivals = _generate_arrivals(
        Path(template['job_dir']),
        Path(template['template_path']),
        receiver_depth,
        range_km,
        beam_count,
        alpha_min,
        alpha_max,
    )
    records = _records_at_point(arrivals.get('records', []), receiver_depth, range_km)
    taps = _build_impulse_response(records)
    return {**node, 'arrivals': taps}


def _calculate_field_chunk_process(task):
    chunk, threads_per_process, templates, config = task
    if not chunk:
        return []

    def run_one(item):
        index, node = item
        template = _nearest_field_template(templates, node.get('grid_bearing_deg', 0.0))
        return index, _field_node_snapshot(node, template, config)

    worker_count = max(1, min(int(threads_per_process or 1), len(chunk)))
    if worker_count <= 1:
        return [run_one(item) for item in chunk]
    results = []
    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix='field-waypoint'
    ) as pool:
        futures = [pool.submit(run_one, item) for item in chunk]
        try:
            for future in as_completed(futures):
                results.append(future.result())
        except Exception:
            for future in futures:
                future.cancel()
            raise
    return results


def _calculate_field_waypoints(
    nodes, config, jobs_dir, core, output, progress, cancelled,
    process_count=WAYPOINT_WORKER_COUNT,
    threads_per_process=WAYPOINT_THREADS_PER_PROCESS,
):
    """Safe 4x4 Grid Waymark precompute.

    Environment/templates are prepared once (serial, NetCDF safe); worker
    threads only run Bellhop arrivals in isolated case directories.
    """
    total = len(nodes)
    if total == 0:
        return []
    templates = _prepare_field_templates(
        nodes, config, jobs_dir, core, output, progress, cancelled,
    )
    if cancelled.is_set():
        return None
    if not templates:
        raise RuntimeError('未能准备 Grid Waymark 固定网格的方位模板。')
    snapshots = [None] * total
    processes = max(1, min(int(process_count or 1), total))
    threads = max(1, int(threads_per_process or 1))
    tasks = []
    for chunk_indices in _waypoint_chunk_indices(total, processes):
        chunk = [(index, nodes[index]) for index in chunk_indices]
        tasks.append((chunk, threads, templates, config))
    if not tasks:
        return []
    active_processes = min(processes, len(tasks))
    executor = ProcessPoolExecutor(
        max_workers=active_processes,
        mp_context=multiprocessing.get_context('spawn'),
    )
    futures = {executor.submit(_calculate_field_chunk_process, task): task for task in tasks}
    completed = 0
    try:
        for future in as_completed(futures):
            if cancelled.is_set():
                return None
            try:
                chunk_results = future.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(f'Grid Waymark 并行计算失败：{exc}') from exc
            for result_index, snapshot in chunk_results:
                if snapshot is None:
                    return None
                if not (0 <= result_index < total):
                    raise RuntimeError(f'Grid Waymark 索引越界：{result_index}')
                snapshots[result_index] = snapshot
            completed += len(chunk_results)
            progress(
                'grid_waymark',
                10 + round(40 * completed / total),
                f'已完成Grid Waypoint {completed}/{total}'
                f'（{active_processes}进程 × 每进程最多{threads}线程，线程只跑Bellhop arrivals）',
            )
    finally:
        if cancelled.is_set():
            for future in futures:
                future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
    if any(snapshot is None for snapshot in snapshots):
        return None
    return snapshots


def _receiver_position_at(receiver_set, time_s):
    """Return receiver (lon, lat, depth) at a given *global* simulation time.

    ``time_s`` is on the shared timeline that starts at the earliest transmit
    time; each measurement route subtracts its own start offset so its AUV only
    begins moving at the configured measurement time.
    """
    if not receiver_set.get('moving'):
        representative = receiver_set['representative']
        return representative['lon'], representative['lat'], representative['depth_m']
    waypoints = receiver_set['waypoints']
    times = [float(point['emission_time_s']) for point in waypoints]
    t = float(time_s) - float(receiver_set.get('offset_s', 0.0) or 0.0)
    if t <= times[0]:
        point = waypoints[0]
        return point['lon'], point['lat'], point['depth_m']
    if t >= times[-1]:
        point = waypoints[-1]
        return point['lon'], point['lat'], point['depth_m']
    index = max(0, min(len(times) - 2, bisect_right(times, t) - 1))
    span = times[index + 1] - times[index]
    fraction = (t - times[index]) / span if span > 0 else 0.0
    first, second = waypoints[index], waypoints[index + 1]
    return (
        first['lon'] + (second['lon'] - first['lon']) * fraction,
        first['lat'] + (second['lat'] - first['lat']) * fraction,
        first['depth_m'] + (second['depth_m'] - first['depth_m']) * fraction,
    )


def _receiver_calculation_points(
    receiver_set, route_set, *, spacing, receiver_speed, duration_s,
):
    """Attach the moving receiver position to every Bellhop calculation point.

    Fixed source + moving receiver is sampled over the source duration so the
    channel still varies with time even when only the receiver moves.
    """
    base_points = route_set['calculation_points']
    source_offset = float(route_set.get('offset_s', 0.0) or 0.0)
    if not receiver_set.get('moving'):
        return base_points
    if route_set.get('fixed'):
        duration = max(0.0, float(duration_s))
        speed_mps = max(0.1, float(receiver_speed) * 1852 / 3600)
        step = max(float(spacing) / speed_mps, 1e-3)
        count = max(1, int(math.ceil(duration / step))) if duration > 0 else 1
        points = []
        for t in np.linspace(0.0, duration, count + 1):
            rlon, rlat, rdepth = _receiver_position_at(receiver_set, source_offset + float(t))
            points.append({
                **base_points[0],
                'emission_time_s': float(t),
                'receiver_lon': rlon,
                'receiver_lat': rlat,
                'receiver_depth_m': rdepth,
            })
        return points
    points = []
    for point in base_points:
        rlon, rlat, rdepth = _receiver_position_at(
            receiver_set, source_offset + float(point['emission_time_s'])
        )
        points.append({
            **point,
            'receiver_lon': rlon,
            'receiver_lat': rlat,
            'receiver_depth_m': rdepth,
        })
    return points


def _field_waymarks(receiver_set, route_set, *, output_spacing, receiver_speed, duration_s):
    """Waymarks (source + receiver position per time) for field-grid interpolation."""
    fixed_source = bool(route_set.get('fixed'))
    moving_receiver = bool(receiver_set.get('moving'))
    representative = receiver_set['representative']
    source_offset = float(route_set.get('offset_s', 0.0) or 0.0)
    if fixed_source:
        source_point = route_set['points'][0]
        if moving_receiver:
            duration = max(0.0, float(duration_s))
            speed_mps = max(0.1, float(receiver_speed) * 1852 / 3600)
            step = max(float(output_spacing) / speed_mps, 1e-3)
            count = max(1, int(math.ceil(duration / step))) if duration > 0 else 1
            waymarks = []
            for t in np.linspace(0.0, duration, count + 1):
                rlon, rlat, rdepth = _receiver_position_at(receiver_set, source_offset + float(t))
                waymarks.append({
                    **source_point,
                    'emission_time_s': float(t),
                    'receiver_lon': rlon,
                    'receiver_lat': rlat,
                    'receiver_depth_m': rdepth,
                })
            return waymarks
        start = {
            **source_point,
            'emission_time_s': 0.0,
            'receiver_lon': representative['lon'],
            'receiver_lat': representative['lat'],
            'receiver_depth_m': representative['depth_m'],
        }
        end = {**start, 'emission_time_s': max(0.001, float(duration_s))}
        return [start, end]
    source_points = route_set.get('public_points') or route_set.get('points') or []
    waymarks = []
    for point in source_points:
        if moving_receiver:
            rlon, rlat, rdepth = _receiver_position_at(
                receiver_set, source_offset + float(point['emission_time_s'])
            )
        else:
            rlon, rlat, rdepth = (
                representative['lon'], representative['lat'], representative['depth_m']
            )
        waymarks.append({
            **point,
            'receiver_lon': rlon,
            'receiver_lat': rlat,
            'receiver_depth_m': rdepth,
        })
    if len(waymarks) < 2:
        base = waymarks[0] if waymarks else {
            **route_set['points'][0],
            'receiver_lon': representative['lon'],
            'receiver_lat': representative['lat'],
            'receiver_depth_m': representative['depth_m'],
        }
        return [
            {**base, 'emission_time_s': 0.0},
            {**base, 'emission_time_s': max(0.001, float(duration_s))},
        ]
    return waymarks


GRID_WAYMARK_CACHE_DIRNAME = '_grid_waymark_cache'
GRID_WAYMARK_CACHE_VERSION = 3
# 论文式固定网格：每个“发射区域（1° 单元）+ 环境时次”只建一张网格。
# - 固定方位扇区（8 个，每 45°）
# - 固定最大距离（100 km，超出按 50 km 桶扩展）
# - 固定接收深度层（4 层，按水深分布）
# - 源深度取本次仿真配置的发射深度（单层）
# 区域内所有接收航迹复用；只有环境时次、发射区域或网格配置变化才重建。
GRID_WAYMARK_REGION_CELL_DEG = 1.0
GRID_WAYMARK_BEARING_VALUES_DEG = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
GRID_WAYMARK_FIXED_MAX_RANGE_M = 100_000.0
GRID_WAYMARK_RANGE_BUCKET_M = 50_000.0
GRID_WAYMARK_RECEIVER_DEPTH_LAYERS = 4


def _cap_depth_axis(values, maximum=12):
    values = sorted({round(float(value), 1) for value in values if math.isfinite(float(value))})
    if len(values) <= maximum:
        return values
    sampled = np.linspace(float(values[0]), float(values[-1]), maximum)
    return sorted({round(float(value), 1) for value in sampled})


def _fixed_field_grid_params(route_sets, receiver_sets, config, spacing):
    """Fixed region grid parameters (independent of the receiver trajectory).

    The grid is anchored to a fixed-size region cell (``GRID_WAYMARK_REGION_CELL_DEG``)
    containing the transmit route and uses a fixed bearing set, fixed maximum range
    and fixed depth layers, so all receiver trajectories in the region reuse the
    same cached grid.
    """
    source_points = [
        (float(point['lon']), float(point['lat']), float(point['depth_m']))
        for route in route_sets for point in route['points']
    ]
    receiver_points = [
        (float(point['lon']), float(point['lat']), float(point['depth_m']))
        for receiver_set in receiver_sets for point in receiver_set['points']
    ]
    if not source_points:
        raise ValueError('Grid Waymark 需要至少一个发射站位。')

    cell = GRID_WAYMARK_REGION_CELL_DEG
    mean_lon = sum(point[0] for point in source_points) / len(source_points)
    mean_lat = sum(point[1] for point in source_points) / len(source_points)
    reference_lon = (math.floor(mean_lon / cell) + 0.5) * cell
    reference_lat = (math.floor(mean_lat / cell) + 0.5) * cell

    bearings = tuple(sorted({float(value) % 360.0 for value in GRID_WAYMARK_BEARING_VALUES_DEG})) or (0.0,)

    # 实际最大相对距离只用于校验/扩展固定最大距离；区域固定值优先。
    actual_max = 0.0
    for route in route_sets:
        fixed_source = bool(route.get('fixed'))
        source_offset = float(route.get('offset_s', 0.0) or 0.0)
        for point in (route.get('public_points') or route.get('points') or []):
            time_s = float(point.get('emission_time_s') or 0.0)
            eval_times = [time_s] if not fixed_source else [0.0, float(config['duration_s'])]
            for receiver_set in receiver_sets:
                for eval_time in eval_times:
                    rlon, rlat, _ = _receiver_position_at(receiver_set, source_offset + eval_time)
                    distance = grid_distance_m(float(point['lon']), float(point['lat']), rlon, rlat)
                    if distance > actual_max:
                        actual_max = distance
    bucket = GRID_WAYMARK_RANGE_BUCKET_M
    max_range = max(
        GRID_WAYMARK_FIXED_MAX_RANGE_M,
        math.ceil((actual_max + float(spacing)) / bucket) * bucket,
    )

    # 固定深度层（按水深分布），覆盖区域内常见接收深度。
    water_depth = max(100.0, float(config.get('water_depth_m') or 1000.0))
    layer_min = 10.0
    layer_max = max(layer_min, min(water_depth * 0.9, 2000.0))
    layer_count = max(1, int(GRID_WAYMARK_RECEIVER_DEPTH_LAYERS))
    if layer_count == 1:
        receiver_depths = [round(layer_min, 1)]
    else:
        receiver_depths = sorted({
            round(layer_min + (layer_max - layer_min) * index / (layer_count - 1), 1)
            for index in range(layer_count)
        })
    source_depths = [round(float(config.get('source_depth_m') or 50.0), 1)]

    range_step = max(1.0, float(spacing))

    def make_ranges(step):
        step = max(1.0, float(step))
        if step >= max_range:
            return np.asarray([0.0, max_range], dtype=float)
        count = int(math.ceil(max_range / step))
        return np.linspace(0.0, max_range, count + 1)

    ranges = make_ranges(range_step)
    while (
        len(ranges) * len(source_depths) * len(bearings) * len(receiver_depths) > MAX_GRID_NODES
        and range_step < max_range
    ):
        range_step *= 2.0
        ranges = make_ranges(range_step)
    if len(ranges) * len(source_depths) * len(bearings) * len(receiver_depths) > MAX_GRID_NODES:
        raise ValueError(
            'Grid Waymark 预计算节点过多：请增大航迹点间距或缩小接收纵深范围。'
        )
    return {
        'reference_lon': float(reference_lon),
        'reference_lat': float(reference_lat),
        'reference_bearing': float(bearings[0]),
        'bearing_values': [float(value) for value in bearings],
        'range_step_m': float(range_step),
        'range_values': [float(value) for value in ranges],
        'source_depth_values': source_depths,
        'receiver_depth_values': receiver_depths,
    }


def _field_grid_plan_from_params(params):
    return build_relative_field_plan(
        params['reference_lon'],
        params['reference_lat'],
        params['reference_bearing'],
        params['range_values'],
        params['receiver_depth_values'],
        params['source_depth_values'],
        bearing_values_deg=params.get('bearing_values'),
    )


def _field_grid_signature(params, config):
    """Environment + fixed-axis signature; cache hit means reuse the grid."""
    return {
        'version': GRID_WAYMARK_CACHE_VERSION,
        'dataSource': str(config.get('dataSource', '')),
        'dataType': str(config.get('dataType', '')),
        'time': str(config.get('time', '')),
        'timeRes': config.get('timeRes', 0),
        'frequency_hz': round(float(np.mean(config['frequencies_hz'])), 3),
        'arrival_beam_count': int(config['arrival_beam_count']),
        'depression_angle_deg': round(float(config['depression_angle_deg']), 3),
        'elevation_angle_deg': round(float(config['elevation_angle_deg']), 3),
        'water_depth_m': round(float(config['water_depth_m']), 1),
        'sound_speed_m_s': round(float(config['sound_speed_m_s']), 1),
        'propagation_model': str(config.get('propagation_model', 'bellhop')),
        'reference_lon': round(params['reference_lon'], 4),
        'reference_lat': round(params['reference_lat'], 4),
        'reference_bearing_deg': round(params['reference_bearing'], 3),
        'bearing_values': [round(float(value), 3) for value in (params.get('bearing_values') or [])],
        'range_step_m': round(params['range_step_m'], 3),
        'max_range_m': round(params['range_values'][-1], 3),
        'source_depth_values': [round(float(value), 3) for value in params['source_depth_values']],
        'receiver_depth_values': [round(float(value), 3) for value in params['receiver_depth_values']],
    }


def _field_cache_key(signature):
    payload = json.dumps(signature, ensure_ascii=False, sort_keys=True).encode('utf-8')
    return hashlib.sha1(payload).hexdigest()


def _slim_field_snapshot(snapshot):
    keep = (
        'grid_source_depth_index', 'grid_source_depth_m',
        'grid_bearing_index', 'grid_bearing_deg',
        'grid_range_index', 'grid_range_m',
        'grid_depth_index', 'grid_depth_m',
        'arrivals',
    )
    return {key: snapshot[key] for key in keep if key in snapshot}


def _load_field_cache(cache_path):
    try:
        with Path(cache_path).open('r', encoding='utf-8') as handle:
            payload = json.load(handle)
        snapshots = payload.get('snapshots')
        return snapshots if isinstance(snapshots, list) and snapshots else None
    except (OSError, ValueError, KeyError):
        return None


def _save_field_cache(cache_path, signature, snapshots):
    try:
        path = Path(cache_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + '.tmp')
        with temp_path.open('w', encoding='utf-8') as handle:
            json.dump({'signature': signature, 'snapshots': snapshots}, handle, ensure_ascii=False)
        temp_path.replace(path)
    except (OSError, TypeError, ValueError):
        pass


def _build_relative_field_grid(route_sets, receiver_sets, config, spacing):
    """Compatibility wrapper: fixed params -> relative field grid plan."""
    params = _fixed_field_grid_params(route_sets, receiver_sets, config, spacing)
    return _field_grid_plan_from_params(params)


def run(request, jobs_dir, core, progress, cancelled):
    from .. import signal_transmission_service as s
    config = s._normalize_request(request)
    fs = config['sample_rate']
    spacing = s._number(request, ('waypoint_spacing_m',), 1852, 'Waypoint间距', minimum=1, maximum=18520)
    channel_model = str(request.get('time_varying_channel_model', 'waypoint')).strip().lower()
    if channel_model not in {'waypoint', 'grid_waymark'}:
        raise ValueError('时变信道模型只能是 waypoint 或 grid_waymark。')
    grid_output_spacing = s._number(
        request, ('grid_waymark_output_spacing_m',), GRID_WAYMARK_OUTPUT_SPACING_M,
        'Grid Waymark输出间距', minimum=1, maximum=1000,
    )
    grid_depth_spacing = s._number(
        request, ('grid_waymark_depth_spacing_m',), 50,
        'Grid Waymark深度网格间距', minimum=1, maximum=1000,
    )
    speed = s._number(request, ('vessel_speed_kn',), 4, '航速', minimum=.1, maximum=60)
    # 解析模型可使用 4×4；Bellhop 因 NetCDF/HDF5 线程安全限制自动收敛为 4×1。
    waypoint_processes = int(round(s._number(
        request, ('waypoint_process_count', 'waypointProcessCount'),
        WAYPOINT_WORKER_COUNT, 'Waypoint进程数', minimum=1, maximum=16,
    )))
    requested_waypoint_threads = int(round(s._number(
        request, ('waypoint_threads_per_process', 'waypointThreadsPerProcess'),
        WAYPOINT_THREADS_PER_PROCESS, 'Waypoint每进程线程数', minimum=1, maximum=16,
    )))
    # Grid Waymark 的固定场网格使用安全 4×4（线程只跑 arrivals）；
    # 通用 Waypoint 路径仍由 _calculate_waypoints 内部按模型强制安全线程数。
    waypoint_threads = requested_waypoint_threads
    route_specs = config['source_routes']
    receiver_specs = config['receivers']
    parsed_times = [s._parse_utc_time(route.get('transmit_time')) for route in route_specs]
    valid_times = [value for value in parsed_times if value is not None]
    time_origin = min(valid_times) if valid_times else None
    route_sets = []
    for route_index, route in enumerate(route_specs):
        route_points = route['points']
        fixed = len(route_points) == 1
        if fixed:
            start = {**route_points[0], 'emission_time_s': 0.0}
            points = [start, {**start, 'emission_time_s': config['duration_s']}]
            calculation_points = points[:1]
            public_points = points[:1]
            grid_plan = None
        elif channel_model == 'grid_waymark':
            # 论文式 Grid Waymark：不再沿该航线建源位置网格，而是使用一张
            # 与航迹无关的相对距离/深度场网格，输出航迹点仅做插值。
            grid_plan = None
            output_spacing = min(float(spacing), float(grid_output_spacing))
            points = build_waypoints(route_points, speed, output_spacing)
            calculation_points = []
            public_points = points
        else:
            grid_plan = None
            points = build_waypoints(route_points, speed, spacing)
            calculation_points = points
            public_points = points
        offset = 0.0
        if time_origin is not None and parsed_times[route_index] is not None:
            offset = max(0.0, (parsed_times[route_index] - time_origin).total_seconds())
        route_sets.append(dict(
            id=route['id'], points=points, calculation_points=calculation_points,
            public_points=public_points, fixed=fixed, offset_s=offset,
            grid_plan=grid_plan,
            field_grid=channel_model == 'grid_waymark',
            # 每条航线是独立目标，保留自己的发射频率与声源级。
            frequencies_hz=route.get('frequencies_hz') or config['frequencies_hz'],
            source_band_levels_db=route.get('source_band_levels_db'),
            source_level_db=route.get('source_level_db', config['source_level_db']),
            signal_type=route.get('signal_type', config['signal_type']),
            bandwidth_hz=route.get('bandwidth_hz', config.get('bandwidth_hz', 0.0)),
            pulse_width_ms=route.get('pulse_width_ms', config['pulse_width_ms']),
            pulse_repetition_s=route.get('pulse_repetition_s', config['pulse_repetition_s']),
            chirp_direction=route.get('chirp_direction', 'up'),
        ))
    receiver_speed = s._number(
        request, ('receiver_speed_kn', 'receiverSpeedKn'), speed,
        '接收端航速', minimum=.1, maximum=60,
    )
    receiver_route_specs = config.get('receiver_routes') or []
    receiver_parsed_times = [
        s._parse_utc_time(route.get('transmit_time'))
        for route in receiver_route_specs
    ]
    receiver_time_origin = time_origin
    if receiver_time_origin is None:
        valid_receiver_times = [value for value in receiver_parsed_times if value is not None]
        receiver_time_origin = min(valid_receiver_times) if valid_receiver_times else None
    receiver_sets = []
    if receiver_route_specs:
        for receiver_index, receiver_route in enumerate(receiver_route_specs):
            points = receiver_route['points']
            route_speed = float(receiver_route.get('speed_kn') or receiver_speed)
            moving = len(points) >= 2
            waypoints = build_waypoints(points, route_speed, spacing) if moving else None
            representative = points[0]
            receiver_offset = 0.0
            if receiver_time_origin is not None and receiver_parsed_times[receiver_index] is not None:
                receiver_offset = max(
                    0.0,
                    (receiver_parsed_times[receiver_index] - receiver_time_origin).total_seconds(),
                )
            receiver_sets.append({
                'id': receiver_route['id'],
                'moving': moving,
                'waypoints': waypoints,
                'points': points,
                'offset_s': receiver_offset,
                'representative': {
                    'id': receiver_route['id'],
                    'lon': representative['lon'],
                    'lat': representative['lat'],
                    'depth_m': representative['depth_m'],
                },
            })
    else:
        for receiver in receiver_specs:
            receiver_sets.append({
                'id': receiver['id'],
                'moving': False,
                'waypoints': None,
                'points': [receiver],
                'offset_s': 0.0,
                'representative': dict(receiver),
            })
    receiver_specs = [dict(receiver_set['representative']) for receiver_set in receiver_sets]
    job_id = secrets.token_hex(6)
    output = Path(jobs_dir)/job_id/'continuous'
    output.mkdir(parents=True, exist_ok=True)
    # 保存原始请求，工作区恢复时可按同一参数重放连续链路结果。
    try:
        (output/'request.json').write_text(
            json.dumps(request, ensure_ascii=False), encoding='utf-8'
        )
    except (TypeError, ValueError):
        pass
    output_spacing = min(float(spacing), float(grid_output_spacing))
    field_plan = None
    field_snapshots = None
    if channel_model == 'grid_waymark':
        # 论文式固定网格：参考区域/方位扇区/最大距离桶固定，按环境时次做磁盘缓存。
        # 同一环境时次下重画航迹，只要仍落在同一参考单元/方位扇区/距离桶，
        # 就直接复用缓存，不再跑 Bellhop。
        grid_params = _fixed_field_grid_params(route_sets, receiver_sets, config, spacing)
        field_plan = _field_grid_plan_from_params(grid_params)
        signature = _field_grid_signature(grid_params, config)
        cache_dir = Path(jobs_dir) / GRID_WAYMARK_CACHE_DIRNAME
        cache_path = cache_dir / f'{_field_cache_key(signature)}.json'
        field_snapshots = _load_field_cache(cache_path)
        if field_snapshots is None:
            field_output = output / 'grid_field'
            field_output.mkdir(parents=True, exist_ok=True)
            plan_meta = {
                key: (value.tolist() if hasattr(value, 'tolist') else value)
                for key, value in field_plan.items() if key != 'nodes'
            }
            (field_output / 'grid_plan.json').write_text(
                json.dumps(plan_meta, ensure_ascii=False), encoding='utf-8'
            )
            field_config = {
                **config,
                'receiver_lon': field_plan['reference_lon'],
                'receiver_lat': field_plan['reference_lat'],
                'receiver_depth_m': config['receiver_depth_m'],
                'source_route': route_sets[0]['points'],
            }
            if str(config.get('propagation_model', 'bellhop')).strip().lower() == 'bellhop':
                # 安全 4×4：环境/方位模板只准备一次（串行，NetCDF 安全），
                # 线程只跑 Bellhop arrivals（.arr），不并发访问 NetCDF/HDF5。
                raw_snapshots = _calculate_field_waypoints(
                    field_plan['nodes'], field_config, jobs_dir, core, field_output,
                    lambda phase, percent, message: progress(
                        'grid_waymark', percent, f'预计算Grid Waymark场网格：{message}'
                    ),
                    cancelled,
                    process_count=waypoint_processes,
                    threads_per_process=waypoint_threads,
                )
            else:
                raw_snapshots = _calculate_waypoints(
                    field_plan['nodes'], field_config, jobs_dir, core, field_output,
                    lambda phase, percent, message: progress(
                        'grid_waymark', percent, f'预计算Grid Waymark场网格：{message}'
                    ),
                    cancelled,
                    process_count=waypoint_processes,
                    threads_per_process=waypoint_threads,
                )
            if raw_snapshots is None or cancelled.is_set():
                return
            field_snapshots = [_slim_field_snapshot(snapshot) for snapshot in raw_snapshots]
            _save_field_cache(cache_path, signature, field_snapshots)
            progress('grid_waymark', 50, f'Grid Waymark场网格预计算完成（{len(field_snapshots)} 个计算点）')
        else:
            progress('grid_waymark', 50, f'复用Grid Waymark场网格缓存（{len(field_snapshots)} 个计算点）')
    total_station_sets = len(receiver_specs) * len(route_sets)
    completed_station_sets = 0
    receiver_channels = []
    all_snapshots = []
    path_manifest = {}
    for receiver_index, receiver_set in enumerate(receiver_sets):
        receiver = receiver_set['representative']
        receiver_config = {
            **config,
            'receiver_lon': receiver['lon'], 'receiver_lat': receiver['lat'],
            'receiver_depth_m': receiver['depth_m'],
        }
        channels = []
        for route_index, route_set in enumerate(route_sets):
            combo_output = output / f"receiver_{receiver_index + 1}" / f"route_{route_index + 1}"
            combo_output.mkdir(parents=True, exist_ok=True)
            receiver_config['source_route'] = route_set['points']
            is_field_grid = channel_model == 'grid_waymark'
            phase_name = 'grid_waymark' if is_field_grid else 'waypoint'
            model_label = 'Grid Waymark场网格插值' if is_field_grid else 'Waypoint'
            progress(phase_name, round(50 * completed_station_sets / max(1, total_station_sets)),
                     f"计算接收器 {receiver_index + 1}/{len(receiver_sets)} · 航线 {route_index + 1}/{len(route_sets)} · {model_label}")
            if is_field_grid:
                waymarks = _field_waymarks(
                    receiver_set, route_set,
                    output_spacing=output_spacing,
                    receiver_speed=receiver_speed,
                    duration_s=config['duration_s'],
                )
                snapshots = interpolate_relative_field_waymarks(
                    field_plan, field_snapshots, waymarks,
                    sound_speed_m_s=config['sound_speed_m_s'],
                )
                (combo_output/'grid_waymarks.json').write_text(
                    json.dumps(snapshots, ensure_ascii=False), encoding='utf-8'
                )
            else:
                calculation_points = _receiver_calculation_points(
                    receiver_set, route_set,
                    spacing=spacing,
                    receiver_speed=receiver_speed,
                    duration_s=config['duration_s'],
                )
                snapshots = _calculate_waypoints(
                    calculation_points, receiver_config, jobs_dir, core,
                    combo_output, lambda *_: None, cancelled,
                    process_count=waypoint_processes,
                    threads_per_process=waypoint_threads,
                )
                if snapshots is None or cancelled.is_set():
                    return
                if route_set['fixed'] and not receiver_set['moving']:
                    snapshots = [snapshots[0], {
                        **snapshots[0], 'emission_time_s': config['duration_s'],
                    }]
            timed_channel = TimedWaypointChannel(snapshots, route_set['offset_s'])
            channels.append(timed_channel)
            all_snapshots.extend(snapshots)
            path_manifest[f"{receiver['id']}:{route_set['id']}"] = timed_channel.tracks
            completed_station_sets += 1
        receiver_channels.append(channels)
    progress(
        'waypoint_match', 52,
        ('全部Grid Waymark网格完成，正在匹配并插值传播路径'
         if channel_model == 'grid_waymark'
         else '全部接收器与航线Waypoint完成，正在匹配并插值传播路径')
    )
    end = max(route['offset_s'] + route['points'][-1]['emission_time_s'] for route in route_sets)
    tail = max((float(a['delay_s']) for w in all_snapshots for a in w['arrivals']), default=0)
    (output/'paths.json').write_text(json.dumps(path_manifest, ensure_ascii=False), encoding='utf-8')
    config['source_route'] = route_sets[0]['points']
    s._resolve_wenz_noise_spectra(config, core, progress)
    # 多目标：每条航线都要有自己声源位置处的 Wenz 噪声谱；route 0 已由
    # 上面的公共配置解析，其余航线用独立配置补充。
    for route in route_sets[1:]:
        route_noise_config = {**config, 'source_route': route['points']}
        s._resolve_wenz_noise_spectra(route_noise_config, core, None)
    receiver_noise_spectra = []
    for receiver_index, receiver in enumerate(receiver_specs):
        if receiver_index == 0:
            receiver_noise_spectra.append(config.get('receiver_noise_spectrum'))
            continue
        noise_config = {
            **config,
            'receiver_lon': receiver['lon'], 'receiver_lat': receiver['lat'],
            'receiver_depth_m': receiver['depth_m'],
            'source_route': route_sets[0]['points'],
        }
        s._resolve_wenz_noise_spectra(noise_config, core, None)
        receiver_noise_spectra.append(noise_config.get('receiver_noise_spectrum'))
    # Persistent FIR states prevent block resets. This is a causal finite-length
    # approximation to the configured frequency responses, with explicit latency.
    taps_count = 1025
    frequency = np.linspace(0, fs/2, 2049)
    def noise_filter(spectrum):
        if spectrum:
            db = np.interp(np.log(np.maximum(frequency, 10)), np.log(spectrum['frequency_hz']), spectrum['psd_db'])
        else:
            db = np.full(frequency.shape, config['noise_level_db'])
        response = np.sqrt(fs/2 * 1e-12 * 10**(db/10))
        return StreamingFilter(firwin2(taps_count, frequency, response, fs=fs))
    receiver_noise = [noise_filter(spectrum) for spectrum in receiver_noise_spectra]
    route_noise_coefficients = [
        [noise_filter(point.get('noise_spectrum')).b for point in route['points']]
        for route in route_sets
    ]
    route_white_histories = [np.zeros(taps_count-1) for _ in route_sets]
    route_tx_rngs = [
        np.random.default_rng(config['random_seed'] + 1 + route_index * 7919)
        for route_index in range(len(route_sets))
    ]
    rng_rx = [np.random.default_rng(config['random_seed'] + index * 1009) for index in range(len(receiver_specs))]
    sensitivity = s._hydrophone_sensitivity_response_db(frequency, config)
    response = np.where(np.isfinite(sensitivity), 1e6*10**(sensitivity/20)*10**(config['preamp_gain_db']/20), 0)
    hydrophones = [StreamingFilter(firwin2(taps_count, frequency, response, fs=fs)) for _ in receiver_specs]
    inverse = np.divide(1., response, out=np.zeros_like(response), where=response > 0)
    calibrations = [StreamingFilter(firwin2(taps_count, frequency, inverse, fs=fs)) for _ in receiver_specs]
    def route_peaks(route):
        frequencies = np.asarray(route.get('frequencies_hz') or config['frequencies_hz'], dtype=float)
        levels = route.get('source_band_levels_db')
        weights = np.ones(len(frequencies)) if levels is None else 10**((np.asarray(levels)-max(levels))/20)
        norm = float(np.linalg.norm(weights)) or 1.0
        amplitude = math.sqrt(2)*1e-6*10**(float(route.get('source_level_db', config['source_level_db']))/20)/norm
        return frequencies, weights*amplitude

    def make_route_source(route, frequencies, peaks):
        route_start = float(route['offset_s'])
        route_end = route_start + float(route['points'][-1]['emission_time_s'])
        signal_type = str(route.get('signal_type') or 'CW').upper()
        if signal_type == 'LFM':
            center = float(frequencies[0])
            # 保证扫频范围不越过 0 / Nyquist。
            bandwidth = min(
                max(0.0, float(route.get('bandwidth_hz') or 0.0)),
                1.8 * center,
                max(0.0, fs - 2.0 * center) if center > fs / 2 else 2.0 * center,
            )
            pulse_width = max(1.0 / fs, float(route.get('pulse_width_ms') or 100.0) / 1000.0)
            repetition = max(pulse_width, float(route.get('pulse_repetition_s') or pulse_width))
            direction = str(route.get('chirp_direction') or 'up').lower()
            f0 = center + bandwidth / 2.0 if direction == 'down' else center - bandwidth / 2.0
            slope = (-1.0 if direction == 'down' else 1.0) * bandwidth / pulse_width
            amplitude = float(peaks[0]) if len(peaks) else 0.0
            def lfm_source(times):
                local = times - route_start
                pulse_time = np.mod(local, repetition)
                phase = 2.0 * np.pi * (f0 * pulse_time + 0.5 * slope * pulse_time * pulse_time)
                envelope = np.sin(np.pi * np.clip(pulse_time / pulse_width, 0.0, 1.0)) ** 2
                active = (times >= route_start) & (times <= route_end) & (pulse_time < pulse_width)
                return -1j * amplitude * envelope * np.exp(1j * phase) * active
            return lfm_source
        def route_source(times):
            values = np.zeros(times.shape, complex)
            for frequency, amplitude in zip(frequencies, peaks):
                values += -1j*amplitude*np.exp(2j*np.pi*frequency*times)
            active = (times >= route_start) & (times <= route_end)
            return values * active
        return route_source

    route_sources = []
    route_peak_norm = 0.0
    for route in route_sets:
        frequencies, peaks = route_peaks(route)
        route_peak_norm += float(np.sum(np.abs(peaks)))
        route_sources.append(make_route_source(route, frequencies, peaks))

    def source(times):
        """多目标声源叠加；每个接收器随后用各航线自己的 source 计算通道。"""
        values = np.zeros(times.shape, complex)
        for route_source in route_sources:
            values += route_source(times)
        return values
    if str(config['signal_type']).upper() not in {'CW', 'LFM'}:
        raise ValueError('连续Waypoint链路当前仅支持CW/LFM信号。')
    block_size = min(fs*2, s.MAX_SAMPLE_COUNT)
    count = math.ceil((end+tail+2*(taps_count-1)/fs)*fs)
    manifest = dict(job_id=job_id, request_id=config['request_id'], duration_s=count/fs,
                    waypoints=[{k: v for k, v in p.items() if k != 'noise_spectrum'} for p in route_sets[0]['public_points']],
                    routes=[dict(id=route['id'], offset_s=route['offset_s'], waypoints=[
                        {k: v for k, v in point.items() if k != 'noise_spectrum'}
                        for point in route['public_points']]) for route in route_sets],
                    receivers=receiver_specs,
                    spacing_m=spacing, filter_latency_s=(taps_count-1)/fs,
                    path_count=sum(len(channel.tracks) for channels in receiver_channels for channel in channels), blocks=[],
                    waypoint_worker_count=waypoint_processes,
                    waypoint_threads_per_process=waypoint_threads,
                    waypoint_threads_requested=requested_waypoint_threads,
                    fixed_source=all(route['fixed'] for route in route_sets))
    manifest.update(channel_model=(
                        'grid-waymark gathered arrivals with delay projection and local PCHIP'
                        if channel_model == 'grid_waymark'
                        else 'emission-time matched paths with local PCHIP'
                    ),
                    time_varying_channel_model=channel_model,
                    grid_spacing_m=spacing if channel_model == 'grid_waymark' else None,
                    grid_waymark_output_spacing_m=(
                        grid_output_spacing if channel_model == 'grid_waymark' else None
                    ),
                    grid_node_count=(
                        len(field_plan['nodes']) if field_plan is not None else None
                    ),
                    reference_frequency_hz=float(np.mean(config['frequencies_hz'])),
                    route_frequencies_hz=[float(np.mean(route.get('frequencies_hz') or config['frequencies_hz']))
                                          for route in route_sets],
                    gain_model='single-frequency Bellhop gain applied to transmitted band',
                    delay_gate_s=0.1, angle_gate_deg=20., fir_taps=taps_count,
                    sample_rate=fs, source_duration_s=end,
                    config={k: v for k, v in config.items() if k not in ('source_route', 'source_routes', 'receiver_noise_spectrum')})
    source_wav = IncrementalWavWriter(output/'source.wav', fs)
    receiver_wavs = [
        IncrementalWavWriter(output/('receiver.wav' if index == 0 else f"receiver_{index + 1}.wav"), fs)
        for index in range(len(receiver_specs))
    ]
    receiver_monitors = [StreamingMonitorNormalizer() for _ in receiver_specs]

    def spectrum_payload(values, start_sample):
        spec = s._spectrogram_payload(values*1e6, fs, 'dB re 1 µPa²/Hz')
        spec['time_s'] = [value + start_sample/fs for value in spec['time_s']]
        spec['continuous'] = True
        keep = np.linspace(0, len(spec['time_s'])-1, min(32, len(spec['time_s'])), dtype=int)
        spec['time_s'] = [spec['time_s'][index] for index in keep]
        spec['psd_db'] = [[row[index] for index in keep] for row in spec['psd_db']]
        spec.pop('dbfs_per_hz', None)
        return spec

    try:
        for start in range(0, count, block_size):
            if cancelled.is_set():
                return
            t = np.arange(start, min(count, start+block_size))/fs
            tx = source(t).real
            if config['noise_enabled']:
                # 每个目标声源分别叠加自身航迹位置的环境噪声。
                for route_index, route in enumerate(route_sets):
                    white = np.r_[
                        route_white_histories[route_index],
                        route_tx_rngs[route_index].normal(size=len(t)),
                    ]
                    route_white_histories[route_index] = white[-(taps_count-1):].copy()
                    knots = np.asarray([p['emission_time_s'] for p in route['points']])
                    left = np.clip(np.searchsorted(knots, t, side='right')-1, 0, len(knots)-2)
                    fraction = np.clip((t-knots[left])/(knots[left+1]-knots[left]), 0, 1)
                    for i in np.unique(np.r_[left, left+1]):
                        shaped = fftconvolve(white, route_noise_coefficients[route_index][i], mode='valid')
                        weight = np.where(left == i, 1-fraction, 0) + np.where(left+1 == i, fraction, 0)
                        tx += weight*shaped
            scale = config['adc_full_scale_v']
            max_code = (1 << (config['adc_bits']-1))-1
            source_wav.write(tx/max(route_peak_norm, 1e-30))
            filename = f'block_{start:012d}.npz'
            receiver_results = []
            stored = {'source_pressure_pa': tx, 'sample_start': start, 'sample_rate': fs}
            for receiver_index, receiver in enumerate(receiver_specs):
                # 每个接收器分别叠加各目标（航线）的到达结构；各通道使用
                # 对应航线的独立声源频率，而不是全局单一 source。
                rx = np.zeros(t.shape, complex)
                for route_index, channel in enumerate(receiver_channels[receiver_index]):
                    rx += channel.receive(t, route_sources[route_index])
                rx = rx.real
                if config['noise_enabled']:
                    rx += receiver_noise[receiver_index](rng_rx[receiver_index].normal(size=len(t)))
                voltage = hydrophones[receiver_index](rx)
                codes = np.rint(np.clip(voltage/scale, -1, 1)*max_code).astype(np.int64)
                pressure = calibrations[receiver_index](codes/max_code*scale)
                receiver_wavs[receiver_index].write(receiver_monitors[receiver_index](codes/max_code))
                stored[f'received_pressure_pa_{receiver_index + 1}'] = rx
                stored[f'adc_codes_{receiver_index + 1}'] = codes
                stored[f'adc_calibrated_pressure_pa_{receiver_index + 1}'] = pressure
                receiver_results.append({
                    'receiver_id': receiver['id'], 'receiver': receiver,
                    'waveforms': {'adc_calibrated_pressure_pa': s._decimate_waveform(t, pressure)},
                    'spectrograms': {'adc_calibrated_pressure': spectrum_payload(pressure, start)},
                    'metrics': {'adc_peak_code': int(np.max(np.abs(codes))),
                                'adc_clipping_percent': float(np.mean(np.abs(voltage) > scale)*100)},
                    'files': {'receiver_monitor_wav': f"/file/{job_id}/continuous/{'receiver.wav' if receiver_index == 0 else f'receiver_{receiver_index + 1}.wav'}?v={start+len(t)}"},
                })
                receiver_results[-1]['waveforms']['adc_calibrated_pressure_pa']['continuous'] = True
            np.savez(output/filename, **stored)
            source_spectrogram = spectrum_payload(tx, start)
            primary = receiver_results[0]
            result = dict(type='chunk', continuous=True, request_id=config['request_id'], job_id=job_id,
                          sample_start=start, sample_end=start+len(t), available_until_s=(start+len(t))/fs,
                          duration_s=count/fs, source_duration_s=end,
                          fixed_source=all(route['fixed'] for route in route_sets),
                          config={k: v for k, v in config.items() if k not in ('source_route', 'source_routes', 'receiver_noise_spectrum')},
                          waveforms={'source_pressure_pa': s._decimate_waveform(t, tx),
                                     'adc_calibrated_pressure_pa': primary['waveforms']['adc_calibrated_pressure_pa']},
                          spectrograms={'source_pressure': source_spectrogram,
                                        'adc_calibrated_pressure': primary['spectrograms']['adc_calibrated_pressure']},
                          metrics=primary['metrics'], receiver_results=receiver_results,
                          waypoints=manifest['waypoints'],
                          files={'source_monitor_wav': f'/file/{job_id}/continuous/source.wav?v={start+len(t)}',
                                 'receiver_monitor_wav': primary['files']['receiver_monitor_wav']})
            for waveform in result['waveforms'].values():
                waveform['continuous'] = True
            manifest['blocks'].append(filename)
            yield result
        (output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
        yield dict(type='stream_complete', request_id=config['request_id'], job_id=job_id,
                   duration_s=count/fs, manifest=f'/file/{job_id}/continuous/manifest.json',
                   files={'source_monitor_wav': f'/file/{job_id}/continuous/source.wav',
                          'receiver_monitor_wav': f'/file/{job_id}/continuous/receiver.wav'},
                   receiver_files=[{'receiver_id': receiver['id'],
                                    'receiver_monitor_wav': f"/file/{job_id}/continuous/{'receiver.wav' if index == 0 else f'receiver_{index + 1}.wav'}"}
                                   for index, receiver in enumerate(receiver_specs)])
    finally:
        source_wav.close()
        for receiver_wav in receiver_wavs:
            receiver_wav.close()
