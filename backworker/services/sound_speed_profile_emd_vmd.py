"""从温盐剖面计算声速，并用 EMD/Hilbert/Otsu 自适应确定 VMD 层数。

CSV 输入列：depth_m, temperature_c, salinity_psu。
示例：python backworker/services/sound_speed_profile_emd_vmd.py --csv profile.csv --output profile_result.csv
HYCOM 示例：python backworker/services/sound_speed_profile_emd_vmd.py --temperature-nc t3z.nc
    --salinity-nc s3z.nc --lat 0 --lon 150 --output profile_result.csv

所有频率均为深度方向的空间频率（cycles/m），不是时间频率。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft, fftfreq, fftshift, ifft, ifftshift
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks, hilbert


FULL_DECOMPOSITION_MIN_POINTS = 16
SPARSE_SMOOTHING_MIN_POINTS = 8
PRE_RECONSTRUCTION_MIN_POINTS = 64
CHANNEL_AXIS_MIN_PROMINENCE_MPS = 0.1
CHANNEL_AXIS_RELATIVE_PROMINENCE = 0.01


def mackenzie_sound_speed(temperature_c, salinity_psu, depth_m):
    """Mackenzie 九项经验公式；输入温度 °C、实用盐度、深度 m。"""
    t = np.asarray(temperature_c, dtype=float)
    s = np.asarray(salinity_psu, dtype=float)
    d = np.asarray(depth_m, dtype=float)
    return (1448.96 + 4.591*t - 5.304e-2*t**2 + 2.374e-4*t**3
            + 1.340*(s-35) + 1.630e-2*d + 1.675e-7*d**2
            - 1.025e-2*t*(s-35) - 7.139e-13*t*d**3)


def _validated_profile(depth, temperature, salinity):
    d, t, s = (np.asarray(x, dtype=float).ravel() for x in (depth, temperature, salinity))
    if not (len(d) == len(t) == len(s)):
        raise ValueError("深度、温度和盐度数组长度必须相同")
    valid = (np.isfinite(d) & np.isfinite(t) & np.isfinite(s) & (d >= 0)
             & (t >= -3) & (t <= 40) & (s >= 0) & (s <= 45))
    d, t, s = d[valid], t[valid], s[valid]
    if len(d) == 0:
        raise ValueError("没有有效的温盐采样点")
    order = np.argsort(d)
    d, t, s = d[order], t[order], s[order]
    if np.any(np.diff(d) <= 0):
        raise ValueError("有效深度必须互不重复")
    return d, t, s


def empirical_mode_decomposition(signal, max_imfs=8, max_sift=50, sift_tolerance=0.05):
    """三次样条包络 EMD；返回高频到低频 IMF 及残差。"""
    x = np.asarray(signal, dtype=float)
    residue = x.copy()
    modes = []
    grid = np.arange(len(x))
    for _ in range(max_imfs):
        if len(find_peaks(residue)[0]) + len(find_peaks(-residue)[0]) < 3:
            break
        h = residue.copy()
        for _ in range(max_sift):
            peaks = find_peaks(h)[0]
            troughs = find_peaks(-h)[0]
            if len(peaks) < 2 or len(troughs) < 2:
                break
            # 将端点纳入包络，避免样条在边界外推。
            upper_idx = np.r_[0, peaks, len(h)-1]
            lower_idx = np.r_[0, troughs, len(h)-1]
            upper = CubicSpline(upper_idx, h[upper_idx], bc_type="natural")(grid)
            lower = CubicSpline(lower_idx, h[lower_idx], bc_type="natural")(grid)
            h_next = h - (upper + lower) / 2
            change = np.sum((h-h_next)**2) / (np.sum(h*h) + 1e-12)
            h = h_next
            extrema = len(find_peaks(h)[0]) + len(find_peaks(-h)[0])
            crossings = np.count_nonzero(np.diff(np.signbit(h)))
            if change < sift_tolerance and abs(extrema-crossings) <= 1:
                break
        if np.linalg.norm(h) < 1e-10 * max(np.linalg.norm(x), 1):
            break
        modes.append(h)
        residue = residue - h
        if len(find_peaks(residue)[0]) + len(find_peaks(-residue)[0]) < 3:
            break
    return np.asarray(modes).reshape((-1, len(x))), residue


def marginal_spectrum(imf, spacing_m, n_bins=128):
    """按瞬时频率累积 Hilbert 振幅，输出正频率边际谱。"""
    analytic = hilbert(imf)
    phase = np.unwrap(np.angle(analytic))
    frequency = np.gradient(phase, spacing_m) / (2*np.pi)
    amplitude = np.abs(analytic)
    nyquist = 0.5 / spacing_m
    edges = np.linspace(0, nyquist, n_bins+1)
    valid = np.isfinite(frequency) & (frequency >= 0) & (frequency <= nyquist)
    weights, _ = np.histogram(frequency[valid], bins=edges, weights=amplitude[valid])
    return (edges[:-1]+edges[1:])/2, weights.astype(float)


def otsu_main_band(spectrum):
    """对谱强度做 Otsu 二分类，取包含最大谱峰的连续频段。"""
    values = np.asarray(spectrum, dtype=float)
    if not np.any(values > 0):
        return None
    scale = values.max()
    levels = np.clip(np.floor(values / scale * 255).astype(int), 0, 255)
    counts = np.bincount(levels, minlength=256).astype(float)
    probability = counts / counts.sum()
    omega = np.cumsum(probability)
    mu = np.cumsum(probability * np.arange(256))
    total = mu[-1]
    between = (total*omega-mu)**2 / np.maximum(omega*(1-omega), 1e-15)
    between[(omega <= 0) | (omega >= 1)] = -1
    threshold = int(np.argmax(between))
    active = levels > threshold
    peak = int(np.argmax(values))
    active[peak] = True
    left = peak
    right = peak
    while left > 0 and active[left-1]:
        left -= 1
    while right+1 < len(active) and active[right+1]:
        right += 1
    return left, right


def _band_overlap(left, right):
    """离散频率区间交并比；0 表示不重合。"""
    if left is None or right is None:
        return 0.0
    intersection = max(0, min(left[1], right[1])-max(left[0], right[0])+1)
    union = max(left[1], right[1])-min(left[0], right[0])+1
    return intersection / union


def _mode_count(bands, overlap_threshold):
    """合并主频带明显重合的 IMF，并另计一个低频残余趋势模式。"""
    parent = list(range(len(bands)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(bands)):
        for j in range(i+1, len(bands)):
            if _band_overlap(bands[i], bands[j]) >= overlap_threshold:
                parent[root(j)] = root(i)
    return 1 + len({root(i) for i in range(len(bands))})


def _spectral_complexity(spectra):
    """归一化谱熵 H/log(N)，范围 0–1；接近 1 表示频率分布近乎均匀。"""
    if not spectra:
        return 0.0
    power = np.sum(np.square(spectra), axis=0)
    if power.sum() <= 0:
        return 0.0
    p = power / power.sum()
    p = p[p > 0]
    return float(max(0.0, -np.sum(p*np.log(p)) / np.log(len(power))))


def variational_mode_decomposition(signal, k, alpha=2000.0, tolerance=1e-6,
                                   max_iterations=500):
    """VMD 频域 ADMM；固定首个 DC 模式，镜像边界，返回 modes/中心频率/收敛标志。"""
    x = np.asarray(signal, dtype=float)
    n = len(x)
    if n % 2:
        raise ValueError("VMD 输入点数必须为偶数")
    mirrored = np.r_[x[:n//2][::-1], x, x[-n//2:][::-1]]
    size = len(mirrored)
    frequencies = fftshift(fftfreq(size))
    target = fftshift(fft(mirrored))
    target[:size//2] = 0
    modes_hat = np.zeros((k, size), dtype=complex)
    centers = np.linspace(0, 0.5, k+1)[:-1]
    centers[0] = 0
    positive = frequencies >= 0
    converged = False
    for _ in range(max_iterations):
        old = modes_hat.copy()
        for j in range(k):
            others = modes_hat.sum(axis=0) - modes_hat[j]
            modes_hat[j] = ((target-others)
                            / (1+alpha*(frequencies-centers[j])**2))
            modes_hat[j, ~positive] = 0
            if j > 0:
                power = np.abs(modes_hat[j, positive])**2
                if power.sum() > 1e-20:
                    centers[j] = np.sum(frequencies[positive]*power) / power.sum()
        # tau=0：采用 VMD 的噪声容忍设置，避免强制拟合高频测量噪声。
        delta = np.linalg.norm(modes_hat-old)**2 / (np.linalg.norm(old)**2+1e-12)
        if delta < tolerance:
            converged = True
            break
    result = []
    for spectrum in modes_hat:
        full = np.zeros(size, dtype=complex)
        full[size//2:] = spectrum[size//2:]
        full[1:size//2] = np.conj(full[:size//2:-1])
        full[0] = 0
        mode = np.real(ifft(ifftshift(full)))
        result.append(mode[n//2:n//2+n])
    return np.asarray(result), centers, converged


def _reconstruct_sound_speed(
    depth,
    original,
    *,
    grid_points=256,
    max_modes=8,
    overlap_threshold=0.5,
    complexity_threshold=0.995,
    min_trend_wavelength_m=None,
    vmd_alpha=None,
):
    """对不少于 16 层的声速剖面执行 EMD 选阶和 VMD 慢变重构。"""
    if grid_points < 32 or grid_points % 2:
        raise ValueError("grid_points 必须是至少 32 的偶数")
    if not 1 <= max_modes <= grid_points//8:
        raise ValueError("max_modes 超出允许范围")
    if not 0 < overlap_threshold <= 1 or not 0 < complexity_threshold <= 1:
        raise ValueError("重合度和复杂性阈值必须位于 (0, 1]")
    grid = np.linspace(depth[0], depth[-1], grid_points)
    spacing = grid[1]-grid[0]
    uniform = PchipInterpolator(depth, original)(grid)
    wavelength = (min_trend_wavelength_m if min_trend_wavelength_m is not None
                  else 0.1*(grid[-1]-grid[0]))
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("min_trend_wavelength_m 必须大于 0")
    alpha = float(vmd_alpha if vmd_alpha is not None else (0.35*wavelength/spacing)**2)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("vmd_alpha 必须大于 0")
    imfs, residue = empirical_mode_decomposition(uniform, max_imfs=max_modes)
    spectra = []
    bands = []
    frequency_axis = None
    for imf in imfs:
        frequency_axis, spectrum = marginal_spectrum(imf, spacing)
        spectra.append(spectrum)
        bands.append(otsu_main_band(spectrum))
    cnt = min(max_modes, _mode_count(bands, overlap_threshold))
    complexity = _spectral_complexity(spectra)
    k = max_modes if complexity > complexity_threshold else cnt
    # 先剔除一阶大尺度背景，避免 VMD 把深度引起的整体声速梯度当作高频边界误差。
    baseline = np.polyval(np.polyfit(grid, uniform, 1), grid)
    modes, centers, converged = variational_mode_decomposition(uniform-baseline, k,
                                                              alpha=alpha)
    # 首模式为 DC；其他模式按物理波长而非模态序号选择。
    centers_per_m = centers / spacing
    selected = np.flatnonzero(centers_per_m <= 1/wavelength)
    if 0 not in selected:
        selected = np.r_[0, selected]
    reconstructed_grid = baseline + modes[selected].sum(axis=0)
    reconstructed = PchipInterpolator(grid, reconstructed_grid)(depth)
    minimum = int(np.argmin(reconstructed_grid))
    original_minimum = int(np.argmin(original))
    band_records = []
    for band in bands:
        band_records.append(None if band is None else [float(frequency_axis[band[0]]),
                                                       float(frequency_axis[band[1]])])
    overlap_matrix = [[_band_overlap(left, right) for right in bands]
                      for left in bands]
    return {
        "depth_m": depth.tolist(),
        "original_sound_speed_mps": original.tolist(),
        "reconstructed_sound_speed_mps": reconstructed.tolist(),
        "reconstruction_method": "emd_hilbert_otsu_vmd",
        "input_sample_count": int(len(depth)),
        "quality_warning": None,
        "global_minimum": {"depth_m": float(grid[minimum]),
                           "sound_speed_mps": float(reconstructed_grid[minimum]),
                           "index": minimum},
        "original_sample_minimum": {"depth_m": float(depth[original_minimum]),
                                    "sound_speed_mps": float(original[original_minimum])},
        "sample_reconstruction_rms_difference_mps": float(
            np.sqrt(np.mean((original-reconstructed)**2))),
        "emd_imf_count": len(imfs), "emd_residual_rms_mps": float(np.sqrt(np.mean(residue**2))),
        "main_frequency_bands_cycles_per_m": band_records,
        "frequency_band_overlap_iou": overlap_matrix,
        "overlap_threshold": overlap_threshold,
        "cnt": cnt, "spectral_complexity": complexity,
        "vmd_k": k, "vmd_converged": converged,
        "vmd_alpha": alpha,
        "vmd_center_frequencies_cycles_per_m": centers_per_m.tolist(),
        "selected_trend_mode_indices": selected.tolist(),
        "trend_min_wavelength_m": float(wavelength),
        "uniform_depth_grid_m": grid.tolist(),
        "uniform_original_sound_speed_mps": uniform.tolist(),
        "uniform_reconstructed_sound_speed_mps": reconstructed_grid.tolist(),
    }


def _fallback_reconstruction_result(depth, original, grid, uniform_original,
                                    reconstructed_grid, method, warning,
                                    smoothing_sigma=None):
    """为稀疏剖面生成与完整分解分支一致的结果结构。"""
    if len(grid) == 1:
        reconstructed = np.asarray(reconstructed_grid, dtype=float)
    else:
        reconstructed = PchipInterpolator(grid, reconstructed_grid)(depth)
    minimum = int(np.argmin(reconstructed_grid))
    original_minimum = int(np.argmin(original))
    return {
        "depth_m": depth.tolist(),
        "original_sound_speed_mps": original.tolist(),
        "reconstructed_sound_speed_mps": reconstructed.tolist(),
        "reconstruction_method": method,
        "input_sample_count": int(len(depth)),
        "quality_warning": warning,
        "global_minimum": {
            "depth_m": float(grid[minimum]),
            "sound_speed_mps": float(reconstructed_grid[minimum]),
            "index": minimum,
        },
        "original_sample_minimum": {
            "depth_m": float(depth[original_minimum]),
            "sound_speed_mps": float(original[original_minimum]),
        },
        "sample_reconstruction_rms_difference_mps": float(
            np.sqrt(np.mean((original-reconstructed)**2))
        ),
        "emd_imf_count": 0,
        "emd_residual_rms_mps": 0.0,
        "main_frequency_bands_cycles_per_m": [],
        "frequency_band_overlap_iou": [],
        "overlap_threshold": None,
        "cnt": 0,
        "spectral_complexity": 0.0,
        "vmd_k": 0,
        "vmd_converged": None,
        "vmd_alpha": None,
        "vmd_center_frequencies_cycles_per_m": [],
        "selected_trend_mode_indices": [],
        "trend_min_wavelength_m": None,
        "smoothing_sigma_grid_points": smoothing_sigma,
        "uniform_depth_grid_m": np.asarray(grid, dtype=float).tolist(),
        "uniform_original_sound_speed_mps": np.asarray(
            uniform_original, dtype=float
        ).tolist(),
        "uniform_reconstructed_sound_speed_mps": np.asarray(
            reconstructed_grid, dtype=float
        ).tolist(),
    }


def _reconstruct_sparse_profile(depth, original, grid_points):
    """对 8～15 层剖面做形状保持插值和轻度高斯平滑。"""
    if grid_points < 32 or grid_points % 2:
        raise ValueError("grid_points 必须是至少 32 的偶数")
    grid = np.linspace(depth[0], depth[-1], grid_points)
    uniform = PchipInterpolator(depth, original)(grid)
    # 半个原始采样间距量级的平滑，不把重采样得到的点误当成新观测。
    sigma = max(1.0, grid_points / (2.0 * len(depth)))
    reconstructed = gaussian_filter1d(uniform, sigma=sigma, mode="nearest")
    return _fallback_reconstruction_result(
        depth,
        original,
        grid,
        uniform,
        reconstructed,
        "pchip_gaussian_smoothing",
        "有效采样层少于 16，已跳过 EMD/Hilbert/Otsu/VMD，采用保守平滑。",
        smoothing_sigma=float(sigma),
    )


def _use_original_profile(depth, original):
    """少于 8 层时不制造额外分辨率，直接使用原始声速剖面。"""
    return _fallback_reconstruction_result(
        depth,
        original,
        depth,
        original,
        original,
        "direct_original",
        "有效采样层少于 8，未进行插值分解，声道轴取原始采样最低点。",
    )


def _reconstruct_with_sample_policy(depth, original, *, grid_points=256,
                                    max_modes=8, overlap_threshold=0.5,
                                    complexity_threshold=0.995,
                                    min_trend_wavelength_m=None,
                                    vmd_alpha=None,
                                    observed_sample_count=None):
    """先补足稀疏剖面，再执行完整分解；原始观测数量单独保留。"""
    sample_count = int(
        len(depth) if observed_sample_count is None else observed_sample_count
    )
    raw_depth = np.asarray(depth, dtype=float)
    raw_speed = np.asarray(original, dtype=float)
    if len(raw_depth) < 2:
        result = _use_original_profile(raw_depth, raw_speed)
        result["input_sample_count"] = sample_count
        result["prepared_sample_count"] = int(len(raw_depth))
        result["resampled_before_reconstruction"] = False
        return result

    prepared_depth = raw_depth
    prepared_speed = raw_speed
    was_resampled = len(raw_depth) < PRE_RECONSTRUCTION_MIN_POINTS
    if was_resampled:
        prepared_depth = np.linspace(
            float(raw_depth[0]), float(raw_depth[-1]), PRE_RECONSTRUCTION_MIN_POINTS
        )
        prepared_speed = PchipInterpolator(raw_depth, raw_speed)(prepared_depth)

    result = _reconstruct_sound_speed(
        prepared_depth,
        prepared_speed,
        grid_points=grid_points,
        max_modes=max_modes,
        overlap_threshold=overlap_threshold,
        complexity_threshold=complexity_threshold,
        min_trend_wavelength_m=min_trend_wavelength_m,
        vmd_alpha=vmd_alpha,
    )
    uniform_depth = np.asarray(result["uniform_depth_grid_m"], dtype=float)
    uniform_trend = np.asarray(
        result["uniform_reconstructed_sound_speed_mps"], dtype=float
    )
    reconstructed_at_observations = PchipInterpolator(
        uniform_depth, uniform_trend
    )(raw_depth)
    original_minimum = int(np.argmin(raw_speed))
    result.update({
        "depth_m": raw_depth.tolist(),
        "original_sound_speed_mps": raw_speed.tolist(),
        "reconstructed_sound_speed_mps": reconstructed_at_observations.tolist(),
        "input_sample_count": sample_count,
        "prepared_sample_count": int(len(prepared_depth)),
        "resampled_before_reconstruction": bool(was_resampled),
        "original_sample_minimum": {
            "depth_m": float(raw_depth[original_minimum]),
            "sound_speed_mps": float(raw_speed[original_minimum]),
        },
        "sample_reconstruction_rms_difference_mps": float(np.sqrt(np.mean(
            (raw_speed - reconstructed_at_observations) ** 2
        ))),
    })
    if was_resampled:
        result["quality_warning"] = (
            f"原始有效采样层为 {sample_count}，已用 PCHIP 形状保持插值补足至 "
            f"{len(prepared_depth)} 点后执行 EMD/Hilbert/Otsu/VMD；插值点不代表新增观测。"
        )
    return result


def reconstruct_sound_speed_profile(
    depth_m,
    sound_speed_mps,
    *,
    grid_points=256,
    max_modes=8,
    overlap_threshold=0.5,
    complexity_threshold=0.995,
    min_trend_wavelength_m=None,
    vmd_alpha=None,
):
    """重构现有声速剖面；不足 64 点时先以 PCHIP 补足分析采样。"""
    depth = np.asarray(depth_m, dtype=float).ravel()
    speed = np.asarray(sound_speed_mps, dtype=float).ravel()
    if depth.size != speed.size:
        raise ValueError("深度与声速数组长度必须相同")
    valid = (
        np.isfinite(depth)
        & np.isfinite(speed)
        & (depth >= 0.0)
        & (speed >= 1300.0)
        & (speed <= 1800.0)
    )
    depth, speed = depth[valid], speed[valid]
    if depth.size == 0:
        raise ValueError("没有有效的声速剖面采样点")
    order = np.argsort(depth)
    depth, speed = depth[order], speed[order]
    if np.any(np.diff(depth) <= 0.0):
        raise ValueError("声速剖面的有效深度必须互不重复")
    return _reconstruct_with_sample_policy(
        depth,
        speed,
        grid_points=grid_points,
        max_modes=max_modes,
        overlap_threshold=overlap_threshold,
        complexity_threshold=complexity_threshold,
        min_trend_wavelength_m=min_trend_wavelength_m,
        vmd_alpha=vmd_alpha,
    )


def _process_validated_temperature_profile(
    depth,
    temperature,
    salinity,
    *,
    grid_points=256,
    max_modes=8,
    overlap_threshold=0.5,
    complexity_threshold=0.995,
    min_trend_wavelength_m=None,
    vmd_alpha=None,
    observed_sample_count=None,
):
    original = mackenzie_sound_speed(temperature, salinity, depth)
    result = _reconstruct_with_sample_policy(
        depth,
        original,
        grid_points=grid_points,
        max_modes=max_modes,
        overlap_threshold=overlap_threshold,
        complexity_threshold=complexity_threshold,
        min_trend_wavelength_m=min_trend_wavelength_m,
        vmd_alpha=vmd_alpha,
        observed_sample_count=observed_sample_count,
    )
    result["input_sample_count"] = int(
        len(depth) if observed_sample_count is None else observed_sample_count
    )
    result["temperature_c"] = temperature.tolist()
    result["salinity_psu"] = salinity.tolist()
    return result


def process_profile(depth_m, temperature_c, salinity_psu, *, grid_points=256,
                    max_modes=8, overlap_threshold=0.5, complexity_threshold=0.995,
                    min_trend_wavelength_m=None, vmd_alpha=None):
    """从温盐计算声速，稀疏剖面先重采样，再执行完整分解。"""
    depth, temperature, salinity = _validated_profile(depth_m, temperature_c, salinity_psu)
    return _process_validated_temperature_profile(
        depth,
        temperature,
        salinity,
        grid_points=grid_points,
        max_modes=max_modes,
        overlap_threshold=overlap_threshold,
        complexity_threshold=complexity_threshold,
        min_trend_wavelength_m=min_trend_wavelength_m,
        vmd_alpha=vmd_alpha,
    )


def _select_internal_channel_axis(trend):
    """选择等声速两侧约束下最显著的内部局部声速极小值。"""
    speed = np.asarray(trend, dtype=float).reshape(-1)
    if speed.size < 3 or not np.all(np.isfinite(speed)):
        return None, 0.0
    prominence_threshold = max(
        CHANNEL_AXIS_MIN_PROMINENCE_MPS,
        CHANNEL_AXIS_RELATIVE_PROMINENCE * float(np.ptp(speed)),
    )
    indices, properties = find_peaks(
        -speed,
        prominence=prominence_threshold,
        plateau_size=True,
    )
    if not len(indices):
        return None, 0.0
    prominences = np.asarray(properties["prominences"], dtype=float)
    candidates = [
        (int(index), float(prominence))
        for index, prominence in zip(indices, prominences)
        if 0 < int(index) < speed.size - 1
    ]
    if not candidates:
        return None, 0.0
    # 优先选等声速有效强度最大的轴；强度相同时选轴声速更低、深度更浅者。
    index, effective_strength = max(
        candidates,
        key=lambda item: (item[1], -float(speed[item[0]]), -item[0]),
    )
    return index, effective_strength


def analyse_channel_axis(depth_m, temperature_c, salinity_psu, water_bottom_m,
                         source_depth_m):
    """把温盐处理结果转换为 AnalyseChannelAxis 的 profiles 响应。

    axisStrengthMS 定义为重构剖面表层声速减去声道轴最小声速，单位 m/s。
    声道轴按重构剖面的内部局部极小值判断，不要求它是全局最小值；
    多个候选轴中选择等声速有效强度最大的一个。
    """
    bottom = float(water_bottom_m)
    # 参数为兼容门户请求保留；当前声道轴始终在完整有效水深内提取。
    _ = source_depth_m
    if not np.isfinite(bottom) or bottom <= 0:
        raise ValueError("查询位置位于陆地或缺少有效水深数据")

    depth, temperature, salinity = _validated_profile(
        depth_m, temperature_c, salinity_psu
    )
    observed_sample_count = int(np.count_nonzero(depth <= bottom))
    inside = depth <= bottom
    clipped_depth = depth[inside]
    clipped_temperature = temperature[inside]
    clipped_salinity = salinity[inside]
    if (
        observed_sample_count >= SPARSE_SMOOTHING_MIN_POINTS
        and depth[0] < bottom < depth[-1]
        and clipped_depth[-1] < bottom
    ):
        clipped_depth = np.r_[clipped_depth, bottom]
        clipped_temperature = np.r_[
            clipped_temperature, np.interp(bottom, depth, temperature)
        ]
        clipped_salinity = np.r_[
            clipped_salinity, np.interp(bottom, depth, salinity)
        ]
    elif depth[-1] <= bottom:
        clipped_depth, clipped_temperature, clipped_salinity = depth, temperature, salinity

    result = _process_validated_temperature_profile(
        clipped_depth,
        clipped_temperature,
        clipped_salinity,
        observed_sample_count=observed_sample_count,
    )
    grid = np.asarray(result["uniform_depth_grid_m"], dtype=float)
    trend = np.asarray(result["uniform_reconstructed_sound_speed_mps"], dtype=float)
    axis_index, _effective_strength = _select_internal_channel_axis(trend)
    has_axis = axis_index is not None
    axis_depth = float(grid[axis_index]) if has_axis else 0.0
    axis_speed = float(trend[axis_index]) if has_axis else 0.0
    axis_strength = float(trend[0] - axis_speed) if has_axis else 0.0
    return {"profiles": [{
        "axisDepthM": axis_depth,
        "axisSoundSpeedMS": axis_speed,
        "axisStrengthMS": axis_strength,
        "depthM": grid.tolist(),
        "soundSpeedMS": trend.tolist(),
    }]}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = ("depth_m", "temperature_c", "salinity_psu")
    if not rows or any(name not in rows[0] for name in required):
        raise ValueError("CSV 必须包含 depth_m,temperature_c,salinity_psu 三列")
    return tuple([float(row[name]) for row in rows] for name in required)


def read_hycom_profile(temperature_path, salinity_path, latitude, longitude):
    from netCDF4 import Dataset

    with Dataset(temperature_path) as td, Dataset(salinity_path) as sd:
        lat = np.asarray(td.variables["lat"][:], dtype=float)
        lon = np.asarray(td.variables["lon"][:], dtype=float)
        i = int(np.argmin(np.abs(lat-latitude)))
        j = int(np.argmin(np.abs((lon-longitude+180)%360-180)))
        depth = np.asarray(td.variables["depth"][:], dtype=float)
        temp = np.ma.filled(td.variables["water_temp"][0, :, i, j], np.nan)
        salt = np.ma.filled(sd.variables["salinity"][0, :, i, j], np.nan)
        return depth, temp, salt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--temperature-nc", type=Path)
    parser.add_argument("--salinity-nc", type=Path)
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--output", required=True, type=Path, help="输出重构声速 CSV")
    parser.add_argument("--grid-points", type=int, default=256)
    parser.add_argument("--max-modes", type=int, default=8)
    parser.add_argument("--overlap-threshold", type=float, default=0.5)
    parser.add_argument("--complexity-threshold", type=float, default=0.995)
    parser.add_argument("--min-trend-wavelength-m", type=float)
    parser.add_argument("--vmd-alpha", type=float,
                        help="VMD 惩罚系数；默认随深度网格间距自动换算")
    args = parser.parse_args()
    if args.csv:
        profile = read_csv(args.csv)
    else:
        if args.salinity_nc is None or args.lat is None or args.lon is None:
            parser.error("NetCDF 输入需要 --salinity-nc、--lat 和 --lon")
        profile = read_hycom_profile(args.temperature_nc, args.salinity_nc,
                                     args.lat, args.lon)
    result = process_profile(*profile, grid_points=args.grid_points,
                             max_modes=args.max_modes,
                             overlap_threshold=args.overlap_threshold,
                             complexity_threshold=args.complexity_threshold,
                             min_trend_wavelength_m=args.min_trend_wavelength_m,
                             vmd_alpha=args.vmd_alpha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grid = np.asarray(result["uniform_depth_grid_m"])
    original_on_grid = np.asarray(result["uniform_original_sound_speed_mps"])
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("depth_m", "original_sound_speed_mps",
                         "reconstructed_sound_speed_mps"))
        writer.writerows(zip(grid, original_on_grid,
                             result["uniform_reconstructed_sound_speed_mps"]))
    diagnostics = args.output.with_suffix(".json")
    diagnostics.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_csv": str(args.output), "diagnostics_json": str(diagnostics),
                      "cnt": result["cnt"], "complexity": result["spectral_complexity"],
                      "k": result["vmd_k"], "minimum": result["global_minimum"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
