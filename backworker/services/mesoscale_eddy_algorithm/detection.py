# -*- coding: utf-8 -*-
"""
中尺度涡单帧识别 —— SLA 闭合等值线法（海面拓扑法）

严格对应王萌等（2019）识别所用七项条件：
    ① 1°×1° 滑动窗口局地极值，且 |SLA| > 4 cm
    ② 同类极值相距 ≤25 km 时合并，反气旋保留最高值、气旋保留最低值
    ③ 水深 <200 m 的陆架极值忽略（需提供 depth，否则跳过）
    ④ 影响范围 ≥9 个像素
    ⑤ 以 0.5 cm 步长从极值向外搜索闭合等值线
    ⑥ 等效半径 >50 km
    ⑦ 涡心与最外层闭合等值线振幅差 ≥3 cm

工程实现说明：
    不显式绘制等高线，而是用“逐阈值二值化 + 连通域标记”逼近闭合等值线：
    连通域不触及网格外边界即视为该等值线闭合；连通域一旦触及边界或与
    其他候选涡连通，上一个闭合层级即最外层闭合等值线。
    仅依赖 numpy、scipy.ndimage。

默认返回结果中的标量与列表均为 Python 原生类型，可直接 json.dumps。
"""

import numpy as np
from scipy.ndimage import (
    maximum_filter,
    minimum_filter,
    uniform_filter,
    label as ndi_label,
)

from .config import EddyConfig
from . import geometry as geo
from . import dynamics as dyn

_STRUCT8 = np.ones((3, 3), dtype=int)
_POLARITY_NAME = {1: "anticyclonic", -1: "cyclonic"}


# ==========================================================================
# 内部工具
# ==========================================================================
def _odd_px(deg, resolution):
    """度数尺度换算为奇数个像素，下限 1。"""
    px = int(round(deg / resolution))
    return max(1, px if px % 2 == 1 else px + 1)


def _find_extrema(sla_filled, valid_mask, win_px, threshold):
    """条件①：返回两类候选极值中心 [(r, c, value, polarity), ...]。

    threshold 为振幅门槛，可传标量（固定口径）或同形状数组（自适应）。
    先用最大/最小滤波器找窗口极值，再对相邻的平顶极值点用连通域归并，
    每组只保留一个最极端的代表点，且代表点必须是有效像素。
    """
    maxf = maximum_filter(sla_filled, size=win_px, mode="nearest")
    minf = minimum_filter(sla_filled, size=win_px, mode="nearest")

    high_mask = (sla_filled >= maxf) & valid_mask & \
        (sla_filled > threshold)
    low_mask = (sla_filled <= minf) & valid_mask & \
        (sla_filled < -threshold)

    candidates = []
    for mask, polarity in ((high_mask, 1), (low_mask, -1)):
        if not mask.any():
            continue
        lab, n = ndi_label(mask, structure=_STRUCT8)
        for gid in range(1, n + 1):
            rr, cc = np.where(lab == gid)
            values = sla_filled[rr, cc]
            if polarity == 1:
                idx = int(np.argmax(values))      # 反气旋取最高
            else:
                idx = int(np.argmin(values))      # 气旋取最低
            r, c = int(rr[idx]), int(cc[idx])
            candidates.append((r, c, float(sla_filled[r, c]), polarity))
    return candidates


def _merge_close(candidates, lon2d, lat2d, earth_radius, merge_km):
    """条件②：同极性内按强度贪心保留，距已保留中心过近者丢弃。"""
    kept = []
    # 强度排序：反气旋值大者优先，气旋值小（更负）者优先
    ordered = sorted(
        candidates,
        key=lambda item: -item[2] if item[3] == 1 else item[2],
    )
    for r, c, v, pol in ordered:
        too_close = False
        for kr, kc, _, kpol in kept:
            if kpol != pol:
                continue
            dist = geo.haversine_km(
                lon2d[r, c], lat2d[r, c],
                lon2d[kr, kc], lat2d[kr, kc], earth_radius)
            if dist <= merge_km:
                too_close = True
                break
        if not too_close:
            kept.append((r, c, v, pol))
    return kept


def _apply_shelf_mask(candidates, depth, shelf_depth_m):
    """条件③：剔除落在浅水陆架上的候选中心。"""
    if depth is None:
        return candidates
    kept = []
    for r, c, v, pol in candidates:
        d = depth[r, c]
        if np.isfinite(d) and d < shelf_depth_m:
            continue
        kept.append((r, c, v, pol))
    return kept


def _outer_contour(sla_filled, valid_mask, center, all_centers,
                   cfg, max_iters):
    """条件⑤：逐阈值搜索最外层闭合等值线。

    返回 (region_bool, outer_level_cm)；不存在任何闭合层级时返回 (None, None)。
    """
    r0, c0, v0, polarity = center
    h, w = sla_filled.shape
    best_region = None
    best_level = None
    level = v0

    for _ in range(max_iters):
        if polarity == 1:
            cond = (sla_filled >= level) & valid_mask
        else:
            cond = (sla_filled <= level) & valid_mask

        lab, n = ndi_label(cond, structure=_STRUCT8)
        cid = lab[r0, c0]
        if cid == 0:
            break
        region = lab == cid
        rr, cc = np.where(region)

        # 等值线开放：连通域触及网格外边界
        touches_border = (
            rr.min() == 0 or rr.max() == h - 1
            or cc.min() == 0 or cc.max() == w - 1
        )
        # 与其他候选涡连通：停止吞并，上一层级为边界
        merges_other = any(
            (rx, cx) != (r0, c0) and lab[rx, cx] == cid
            for rx, cx in all_centers
        )
        if touches_border or merges_other:
            break

        best_region = region
        best_level = level
        level = level - cfg.contour_step_cm if polarity == 1 \
            else level + cfg.contour_step_cm

    return best_region, best_level


def _subpixel_peak(field, r0, c0, h, w, valid_mask=None):
    """
    三点抛物线亚像素峰值定位（P1）。

    在极值点 3×3 邻域分别沿行、列方向拟合二次曲线，取顶点相对格点的
    偏移 (dr, dc)，钳制在 [-0.5, 0.5]；边缘、平顶（分母趋零）时回退为 0。
    对峰（反气旋）与谷（气旋）公式通用。
    """
    if valid_mask is not None:
        row0, row1 = max(0, r0 - 1), min(h, r0 + 2)
        col0, col1 = max(0, c0 - 1), min(w, c0 + 2)
        if not np.all(np.asarray(valid_mask, dtype=bool)[row0:row1, col0:col1]):
            # 海岸附近不做亚格点外推，避免有限海洋格点中心偏移到陆地。
            return 0.0, 0.0
    dr = 0.0
    if 1 <= r0 <= h - 2:
        up, mid, lo = field[r0 - 1, c0], field[r0, c0], field[r0 + 1, c0]
        denom = up - 2.0 * mid + lo
        if abs(denom) > 1e-9:
            dr = float(np.clip(0.5 * (up - lo) / denom, -0.5, 0.5))

    dc = 0.0
    if 1 <= c0 <= w - 2:
        le, mid, ri = field[r0, c0 - 1], field[r0, c0], field[r0, c0 + 1]
        denom = le - 2.0 * mid + ri
        if abs(denom) > 1e-9:
            dc = float(np.clip(0.5 * (le - ri) / denom, -0.5, 0.5))

    return dr, dc


def _adaptive_threshold_map(sla_filled, valid_mask, win_px, k, floor_thr):
    """R2：局部 SLA 标准差 k*std 阈值图，平坦区用 floor_thr 下限保护。"""
    frac = np.maximum(uniform_filter(valid_mask.astype(float), size=win_px),
                      1e-12)
    xf = np.where(valid_mask, sla_filled, 0.0)
    x2 = np.where(valid_mask, sla_filled * sla_filled, 0.0)
    mean = uniform_filter(xf, size=win_px) / frac
    mean2 = uniform_filter(x2, size=win_px) / frac
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    return np.maximum(k * std, floor_thr)


def _quality_score(lnam, ow_core, shape_error, amplitude, radius, cfg):
    """R4：各裕量分量按 cfg 权重加权，缺失项自动重归一化，返回 [0,1]。"""
    items = []
    if lnam is not None:
        items.append((cfg.quality_weight_lnam,
                      float(np.clip(abs(lnam), 0.0, 1.0))))
    if ow_core is not None and np.isfinite(ow_core):
        items.append((cfg.quality_weight_ow,
                      float(np.clip(-ow_core / 0.5, 0.0, 1.0))))
    if shape_error is not None:
        items.append((cfg.quality_weight_circ,
                      float(np.clip(1.0 - shape_error, 0.0, 1.0))))
    items.append((cfg.quality_weight_amp,
                  float(np.clip(amplitude / 10.0, 0.0, 1.0))))
    items.append((cfg.quality_weight_rad,
                  float(np.clip((radius - cfg.min_radius_km)
                                / cfg.min_radius_km, 0.0, 1.0))))
    wsum = float(sum(w for w, _ in items))
    if wsum <= 0.0:
        return None
    return float(sum(w * v for w, v in items) / wsum)


# ==========================================================================
# 主入口
# ==========================================================================
def detect_eddies(sla, lon, lat, depth=None, time=None, config=None,
                  return_raster=False, u=None, v=None):
    """
    从单帧 SLA 场提取中尺度涡。

    参数
    ----
    sla : 2-D ndarray，海面高度异常；单位由 config.sla_unit 声明（cm/m）
    lon : 1-D/2-D ndarray，经度（°）
    lat : 1-D/2-D ndarray，纬度（°）
    depth : 可选 2-D ndarray，水深（m，正值）；用于陆架剔除
    time : 可选帧标签（int/str 等可序列化对象），原样透传到结果
    config : EddyConfig
    return_raster : bool，是否额外返回涡区栅格（ndarray，默认不返回）

    返回
    ----
    dict。默认仅含原生类型，可直接 json.dumps；
    return_raster=True 时额外含 "eddy_raster"（int 2-D ndarray）。
    """
    cfg = config or EddyConfig()
    sla = np.asarray(sla, dtype=float)

    # ---- fail-fast 输入校验 ----
    if sla.ndim != 2:
        raise ValueError("sla 必须为二维数组，当前为 %d 维" % sla.ndim)
    h, w = sla.shape
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)

    if lon.ndim == 1:
        if lon.size != w:
            raise ValueError("lon 长度 %d 与 sla 列数 %d 不一致"
                             % (lon.size, w))
        if not np.all(np.diff(lon) > 0):
            raise ValueError("lon 必须严格递增")
    elif lon.shape != sla.shape:
        raise ValueError("二维 lon 形状 %s 与 sla 形状 %s 不一致"
                         % (lon.shape, sla.shape))
    if lat.ndim == 1:
        if lat.size != h:
            raise ValueError("lat 长度 %d 与 sla 行数 %d 不一致"
                             % (lat.size, h))
        if not np.all(np.diff(lat) > 0):
            raise ValueError("lat 必须严格递增")
    elif lat.shape != sla.shape:
        raise ValueError("二维 lat 形状 %s 与 sla 形状 %s 不一致"
                         % (lat.shape, sla.shape))

    if depth is not None:
        depth = np.asarray(depth, dtype=float)
        if depth.shape != sla.shape:
            raise ValueError("depth 形状 %s 与 sla 形状 %s 不一致"
                             % (depth.shape, sla.shape))

    if (u is None) != (v is None):
        raise ValueError("地转流 u 与 v 必须同时提供")
    if u is not None:
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        if u.shape != sla.shape or v.shape != sla.shape:
            raise ValueError("u/v 形状须与 sla 一致")

    valid_mask = np.isfinite(sla)
    if not valid_mask.any():
        raise ValueError("sla 全部为 NaN/Inf，无法识别涡旋")

    # ---- 单位统一为 cm ----
    sla_cm = sla * 100.0 if cfg.sla_unit == "m" else sla.copy()

    # ---- 坐标与几何量 ----
    lon2d, lat2d = geo.to_2d_coords(lon, lat, sla_cm.shape)
    res_lon, res_lat = geo.infer_resolution(lon, lat)
    res_mean = (res_lon + res_lat) / 2.0
    area_grid = geo.pixel_area_km2(lon2d, lat2d, cfg.earth_radius_km)

    # 本地平面米坐标（区域平均纬度基准，规则等距），供圆拟合/OW 求导
    lat_ref = float(np.mean(lat))
    r_m = cfg.earth_radius_km * 1000.0
    plane_x = np.radians(lon2d - lon[0]) * r_m * np.cos(np.radians(lat_ref))
    plane_y = np.radians(lat2d - lat[0]) * r_m

    # 缺失值临时填充（中位数），仅用于滤波与逐阈值判断
    fill_value = float(np.nanmedian(sla_cm[valid_mask]))
    sla_filled = sla_cm.copy()
    sla_filled[~valid_mask] = fill_value

    # ---- 条件① 局地极值（R2：固定/自适应门槛）----
    win_px = _odd_px(cfg.extrema_window_deg, res_mean)
    win_px = max(3, win_px)
    if cfg.threshold_mode == "adaptive":
        # 平坦区下限：保证自适应阈值不低于固定口径，避免噪声全进来
        threshold = _adaptive_threshold_map(
            sla_filled, valid_mask, win_px, cfg.adaptive_std_k,
            cfg.min_abs_sla_cm)
    else:
        threshold = cfg.min_abs_sla_cm
    candidates = _find_extrema(sla_filled, valid_mask, win_px, threshold)

    # ---- 条件② 近邻合并 ----
    candidates = _merge_close(
        candidates, lon2d, lat2d, cfg.earth_radius_km,
        cfg.merge_distance_km)

    # ---- 条件③ 陆架剔除 ----
    candidates = _apply_shelf_mask(candidates, depth, cfg.shelf_depth_m)

    if not candidates:
        return _assemble([], time, res_lon, res_lat, valid_mask,
                         sla_cm.shape, return_raster)

    all_centers = [(r, c) for r, c, _, _ in candidates]
    data_range = float(np.nanmax(sla_cm) - np.nanmin(sla_cm))
    max_iters = int(data_range / cfg.contour_step_cm) + 2

    # R3：OW/相对涡度场（需 u/v），逐涡在核心区统计
    ow_grid, zf_grid = None, None
    if u is not None and cfg.ow_enabled:
        ow_grid, zf_grid = dyn.ow_field(u, v, plane_x, plane_y, lat2d)

    # ---- 条件⑤ 逐涡搜索闭合等值线，并应用条件④⑥⑦ ----
    eddies = []
    for center in candidates:
        r0, c0, v0, polarity = center
        region, outer_level = _outer_contour(
            sla_filled, valid_mask, center, all_centers, cfg, max_iters)
        if region is None:
            continue

        n_pixels = int(region.sum())
        if n_pixels < cfg.min_area_pixels:                  # 条件④
            continue

        # 面积：闭合连通域整像素物理面积（亚阈值方案经真实数据验证后再定）
        area_km2 = float(area_grid[region].sum())
        radius_km = geo.equivalent_radius_km(area_km2)
        if radius_km < cfg.min_radius_km:                   # 条件⑥
            continue

        if polarity == 1:
            amplitude = v0 - outer_level
        else:
            amplitude = outer_level - v0
        if amplitude < cfg.min_amplitude_cm:                # 条件⑦
            continue

        # LNAM 动力约束（提供 u/v 且启用时）：反气旋期望负、气旋期望正
        lnam_value = None
        if u is not None and cfg.lnam_enabled:
            lnam_value = dyn.compute_lnam(
                u, v, r0, c0, lon2d, lat2d,
                cfg.lnam_radius_px, cfg.earth_radius_km)
            # 期望符号随半球反转：北半球 -polarity，南半球 +polarity；
            # 赤道 f≈0 时旋转方向不稳定，跳过符号检查
            if cfg.lnam_sign_check:
                f_sign = float(np.sign(np.sin(np.radians(lat2d[r0, c0]))))
                expected_sign = -polarity * f_sign
                if f_sign != 0.0 and lnam_value * expected_sign < 0:
                    continue
            if abs(lnam_value) < cfg.lnam_min_abs:
                continue

        # R1：边界圆拟合，仅取形状误差/圆度（主半径保留整像素）
        shape_error = None
        if cfg.circle_fit_enabled:
            fc = geo.fit_circle(region, plane_x, plane_y)
            if fc is not None:
                shape_error = fc["shape_error"]

        # R3：核心区 OW/涡度（软指标，不硬剔除）
        ow_core, zf_core = None, None
        if ow_grid is not None:
            core = geo.core_mask(r0, c0, region.shape,
                                 cfg.ow_core_half) & region
            ow_core = float(np.nanmean(ow_grid[core]))
            zf_core = float(np.nanmean(zf_grid[core]))

        # P1：亚网格连续中心（整数行列号保留用于栅格/水深/匹配）
        dr, dc = _subpixel_peak(sla_filled, r0, c0, h, w, valid_mask)

        # R4：复合质量分（不强制剔除，缺失分量自动降级）
        quality = None
        if cfg.quality_enabled:
            quality = _quality_score(lnam_value, ow_core, shape_error,
                                     amplitude, radius_km, cfg)

        # 能量参数（对齐论文表2，需 u/v；否则三项为 None）
        energy = {"eke_cm2_s2": None, "ei": None,
                  "rotation_speed_m_s": None}
        if u is not None:
            energy = dyn.eddy_energy(u, v, region, area_km2)

        eddies.append({
            "polarity": _POLARITY_NAME[polarity],
            "center_lon": float(lon2d[r0, c0] + dc * res_lon),
            "center_lat": float(lat2d[r0, c0] + dr * res_lat),
            "center_row": int(r0),
            "center_col": int(c0),
            "center_row_sub": float(r0 + dr),
            "center_col_sub": float(c0 + dc),
            "lnam": lnam_value,
            "shape_error": shape_error,
            "circularity": (float(np.clip(1.0 - shape_error, 0.0, 1.0))
                            if shape_error is not None else None),
            "ow_norm": ow_core,
            "vorticity_norm": zf_core,
            "quality_score": quality,
            "eke_cm2_s2": energy["eke_cm2_s2"],
            "ei": energy["ei"],
            "rotation_speed_m_s": energy["rotation_speed_m_s"],
            "radius_km": float(radius_km),
            "amplitude_cm": float(amplitude),
            "area_km2": float(area_km2),
            "n_pixels": n_pixels,
            "outer_level_cm": float(outer_level),
            "center_sla_cm": float(v0),
            "time": time,
            "_region": region,
        })

    return _assemble(eddies, time, res_lon, res_lat, valid_mask,
                     sla_cm.shape, return_raster)


def _assemble(eddies, time, res_lon, res_lat, valid_mask,
              shape, return_raster):
    """统一排序、编号并组装为可序列化结果。"""
    eddies.sort(key=lambda e: (e["center_row"], e["center_col"]))

    raster = None
    if return_raster:
        raster = np.zeros(shape, dtype=int)

    for idx, eddy in enumerate(eddies, start=1):
        region = eddy.pop("_region")
        if return_raster:
            raster[region] = idx
        # 重建字典，使 eddy_id 稳定位于首位
        ordered = {"eddy_id": idx}
        ordered.update(eddy)
        eddies[idx - 1] = ordered

    result = {
        "time": time,
        "n_eddies": len(eddies),
        "resolution_lon_deg": float(res_lon),
        "resolution_lat_deg": float(res_lat),
        "n_valid_pixels": int(valid_mask.sum()),
        "eddies": eddies,
    }
    if return_raster:
        result["eddy_raster"] = raster
    return result


