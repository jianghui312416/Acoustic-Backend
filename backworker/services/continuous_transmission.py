"""Waypoint transmission generator. Every yielded block has absolute timestamps."""
import json
import math
import multiprocessing
import secrets
import shutil
import struct
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.signal import firwin2, lfilter, fftconvolve

from .waypoint_channel import WaypointChannel, build_waypoints


WAYPOINT_WORKER_COUNT = 4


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
    """Process entry point; each worker owns an isolated NetCDF native state."""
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


def _calculate_waypoints(
    points, config, jobs_dir, core, output, progress, cancelled,
    process_worker=_calculate_waypoint_process,
):
    """Run at most four isolated Waypoint processes, preserving route order."""
    del core  # Bellhop core is imported independently inside every child.
    snapshots = [None] * len(points)
    worker_count = min(WAYPOINT_WORKER_COUNT, len(points))
    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=multiprocessing.get_context('spawn'),
    )
    futures = {
        executor.submit(
            process_worker,
            (index, point, config, str(jobs_dir), str(output)),
        ): index
        for index, point in enumerate(points)
    }
    completed = 0
    try:
        for future in as_completed(futures):
            index = futures[future]
            if cancelled.is_set():
                return None
            try:
                result_index, snapshot = future.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(
                    f'Waypoint {index + 1}/{len(points)} 计算失败：{exc}'
                ) from exc
            if result_index != index:
                raise RuntimeError(
                    f'Waypoint并行结果索引异常：期望 {index}，实际 {result_index}'
                )
            if snapshot is None:
                return None
            snapshots[index] = snapshot
            completed += 1
            progress(
                'waypoint',
                round(50 * completed / len(points)),
                f'已完成Waypoint {completed}/{len(points)}（最多{worker_count}路并发）',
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


def run(request, jobs_dir, core, progress, cancelled):
    from .. import signal_transmission_service as s
    config = s._normalize_request(request)
    fs = config['sample_rate']
    spacing = s._number(request, ('waypoint_spacing_m',), 1852, 'Waypoint间距', minimum=1, maximum=18520)
    speed = s._number(request, ('vessel_speed_kn',), 4, '航速', minimum=.1, maximum=60)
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
        else:
            points = build_waypoints(route_points, speed, spacing)
            calculation_points = points
            public_points = points
        offset = 0.0
        if time_origin is not None and parsed_times[route_index] is not None:
            offset = max(0.0, (parsed_times[route_index] - time_origin).total_seconds())
        route_sets.append(dict(
            id=route['id'], points=points, calculation_points=calculation_points,
            public_points=public_points, fixed=fixed, offset_s=offset,
        ))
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
    total_station_sets = len(receiver_specs) * len(route_sets)
    completed_station_sets = 0
    receiver_channels = []
    all_snapshots = []
    path_manifest = {}
    for receiver_index, receiver in enumerate(receiver_specs):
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
            progress('waypoint', round(50 * completed_station_sets / max(1, total_station_sets)),
                     f"计算接收器 {receiver_index + 1}/{len(receiver_specs)} · 航线 {route_index + 1}/{len(route_sets)}")
            snapshots = _calculate_waypoints(
                route_set['calculation_points'], receiver_config, jobs_dir, core,
                combo_output, lambda *_: None, cancelled,
            )
            if snapshots is None or cancelled.is_set():
                return
            if route_set['fixed']:
                snapshots = [snapshots[0], {
                    **snapshots[0], 'emission_time_s': config['duration_s'],
                }]
            timed_channel = TimedWaypointChannel(snapshots, route_set['offset_s'])
            channels.append(timed_channel)
            all_snapshots.extend(snapshots)
            path_manifest[f"{receiver['id']}:{route_set['id']}"] = timed_channel.tracks
            completed_station_sets += 1
        receiver_channels.append(channels)
    progress('waypoint_match', 52, '全部接收器与航线Waypoint完成，正在匹配并插值传播路径')
    end = max(route['offset_s'] + route['points'][-1]['emission_time_s'] for route in route_sets)
    tail = max((float(a['delay_s']) for w in all_snapshots for a in w['arrivals']), default=0)
    (output/'paths.json').write_text(json.dumps(path_manifest, ensure_ascii=False), encoding='utf-8')
    config['source_route'] = route_sets[0]['points']
    s._resolve_wenz_noise_spectra(config, core, progress)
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
    source_points = route_sets[0]['points']
    source_noise_coefficients = [noise_filter(p.get('noise_spectrum')).b for p in source_points]
    source_white_history = np.zeros(taps_count-1)
    rng_rx = [np.random.default_rng(config['random_seed'] + index * 1009) for index in range(len(receiver_specs))]
    rng_tx = np.random.default_rng(config['random_seed']+1)
    sensitivity = s._hydrophone_sensitivity_response_db(frequency, config)
    response = np.where(np.isfinite(sensitivity), 1e6*10**(sensitivity/20)*10**(config['preamp_gain_db']/20), 0)
    hydrophones = [StreamingFilter(firwin2(taps_count, frequency, response, fs=fs)) for _ in receiver_specs]
    inverse = np.divide(1., response, out=np.zeros_like(response), where=response > 0)
    calibrations = [StreamingFilter(firwin2(taps_count, frequency, inverse, fs=fs)) for _ in receiver_specs]
    frequencies = np.asarray(config['frequencies_hz'])
    levels = config.get('source_band_levels_db')
    weights = np.ones(len(frequencies)) if levels is None else 10**((np.asarray(levels)-max(levels))/20)
    peaks = math.sqrt(2)*1e-6*10**(config['source_level_db']/20)*weights/np.linalg.norm(weights)
    def source(times):
        values = np.zeros(times.shape, complex)
        for f, amplitude in zip(frequencies, peaks):
            values += -1j*amplitude*np.exp(2j*np.pi*f*times)
        active_routes = np.zeros(times.shape, float)
        for route in route_sets:
            route_start = route['offset_s']
            route_end = route_start + route['points'][-1]['emission_time_s']
            active_routes += ((times >= route_start) & (times <= route_end))
        return values * active_routes
    if config['signal_type'] != 'CW':
        raise ValueError('连续Waypoint链路当前仅支持CW/多频信号。')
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
                    waypoint_worker_count=WAYPOINT_WORKER_COUNT,
                    fixed_source=all(route['fixed'] for route in route_sets))
    manifest.update(channel_model='emission-time matched paths with local PCHIP',
                    reference_frequency_hz=float(np.mean(frequencies)),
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
                white = np.r_[source_white_history, rng_tx.normal(size=len(t))]
                source_white_history = white[-(taps_count-1):].copy()
                knots = np.asarray([p['emission_time_s'] for p in source_points])
                left = np.clip(np.searchsorted(knots, t, side='right')-1, 0, len(knots)-2)
                fraction = np.clip((t-knots[left])/(knots[left+1]-knots[left]), 0, 1)
                for i in np.unique(np.r_[left, left+1]):
                    shaped = fftconvolve(white, source_noise_coefficients[i], mode='valid')
                    weight = np.where(left == i, 1-fraction, 0) + np.where(left+1 == i, fraction, 0)
                    tx += weight*shaped
            scale = config['adc_full_scale_v']
            max_code = (1 << (config['adc_bits']-1))-1
            source_wav.write(tx/max(float(np.sum(peaks)), 1e-30))
            filename = f'block_{start:012d}.npz'
            receiver_results = []
            stored = {'source_pressure_pa': tx, 'sample_start': start, 'sample_rate': fs}
            for receiver_index, receiver in enumerate(receiver_specs):
                rx = sum((channel.receive(t, source) for channel in receiver_channels[receiver_index]),
                         np.zeros(t.shape, complex)).real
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
