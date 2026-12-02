# -*- coding: utf-8 -*-
"""
中尺度涡多帧追踪（P2+P3 优化版）

对应王萌等（2019）追踪三条件：
    ① 相邻时刻涡心移动不超过 1 个网格（约 28 km/天）；跨空缺帧按
       天数线性放大允许距离
    ② 连续消失超过 3 天，或连续 3 帧半径 <45 km，判定轨迹结束
    ③ 仅保留寿命 >28 天的轨迹

相对初版的工程改进（不改变上述物理阈值）：
    P2 运动预测：用近期亚像素中心估计速度，对下一帧做线性外推，在
        “预测位置”的搜索门限内匹配；gap 期沿预测路径继续搜索，而非
        在最后已知位置原地等待。
    P3 全局最优：同极性候选构建代价矩阵（位置偏差 + 半径/振幅相似度），
        用 scipy.optimize.linear_sum_assignment 做全局最小代价分配，
        替代逐帧最近邻贪心。

输出全部为 Python 原生类型，可直接 json.dumps。
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import EddyConfig
from . import geometry as geo

_BIG_COST = 1.0e6


def _observation(eddy, frame_index, time):
    """从单帧涡对象抽取轨迹点位（原生类型）。"""
    return {
        "frame": int(frame_index),
        "time": time,
        "eddy_id": int(eddy["eddy_id"]),
        "lon": float(eddy["center_lon"]),
        "lat": float(eddy["center_lat"]),
        "radius_km": float(eddy["radius_km"]),
        "amplitude_cm": float(eddy["amplitude_cm"]),
        "eke_cm2_s2": eddy.get("eke_cm2_s2"),
        "ei": eddy.get("ei"),
        "rotation_speed_m_s": eddy.get("rotation_speed_m_s"),
    }


def _local_xy_km(lon, lat, ref_lat, cfg):
    """以 ref_lat 为基准的本地平面投影（x=东向, y=北向，km）。"""
    radius = cfg.earth_radius_km
    x = np.radians(lon) * radius * np.cos(np.radians(ref_lat))
    y = np.radians(lat) * radius
    return x, y


def _estimate_velocity_km(obs, cfg):
    """近期加权速度估计，返回 (vx, vy) km/天；单点轨迹返回 (0,0)。"""
    segments = list(zip(obs[:-1], obs[1:]))
    if not segments:
        return 0.0, 0.0
    segments = segments[-cfg.velocity_window:]
    ref_lat = obs[-1]["lat"]

    vxs, vys, weights = [], [], []
    for weight, (a, b) in enumerate(segments, start=1):
        dt = max(b["frame"] - a["frame"], 1)
        xa, ya = _local_xy_km(a["lon"], a["lat"], ref_lat, cfg)
        xb, yb = _local_xy_km(b["lon"], b["lat"], ref_lat, cfg)
        vxs.append((xb - xa) / dt)
        vys.append((yb - ya) / dt)
        weights.append(weight)

    w = np.asarray(weights, dtype=float)
    vx = float(np.sum(np.asarray(vxs) * w) / np.sum(w))
    vy = float(np.sum(np.asarray(vys) * w) / np.sum(w))
    return vx, vy


def _predict_lonlat(obs, gap, cfg):
    """按近期速度外推 gap 天后的预测位置 (lon, lat)。"""
    last = obs[-1]
    ref_lat = last["lat"]
    vx, vy = _estimate_velocity_km(obs, cfg)

    x0, y0 = _local_xy_km(last["lon"], last["lat"], ref_lat, cfg)
    xp, yp = x0 + vx * gap, y0 + vy * gap
    radius = cfg.earth_radius_km
    pred_lat = float(np.degrees(yp / radius))
    pred_lon = float(np.degrees(xp / (radius * np.cos(np.radians(ref_lat)))))
    return pred_lon, pred_lat


def _pair_cost(tr, eddy, fi, pred_lon, pred_lat, cfg):
    """返回 (是否通过门限, 代价)。"""
    gap = fi - tr["last_frame"]
    gate = gap * cfg.max_move_km
    dist = geo.haversine_km(
        pred_lon, pred_lat, eddy["center_lon"], eddy["center_lat"],
        cfg.earth_radius_km)
    if dist > gate:
        return False, None

    last_o = tr["observations"][-1]
    pos_term = dist / cfg.max_move_km
    rad_term = abs(eddy["radius_km"] - last_o["radius_km"]) \
        / max(last_o["radius_km"], 1e-9)
    amp_term = abs(eddy["amplitude_cm"] - last_o["amplitude_cm"]) \
        / max(last_o["amplitude_cm"], 1e-9)
    cost = (cfg.cost_weight_position * pos_term
            + cfg.cost_weight_radius * rad_term
            + cfg.cost_weight_amplitude * amp_term)
    return True, float(cost)


def track_eddies(frames, config=None):
    """
    对逐日识别结果做轨迹关联（预测 + 全局最优分配）。

    参数
    ----
    frames : list[dict]，每个元素为 detect_eddies 的返回（须含 "eddies"、
             "time"），按时间先后排列
    config : EddyConfig

    返回
    ----
    dict，含 n_tracks、极性计数与 tracks 列表；全部可 JSON 序列化。
    """
    cfg = config or EddyConfig()
    frames = list(frames)
    if not frames:
        raise ValueError("frames 为空，至少需要一帧")

    active = []
    finished = []
    next_id = 1

    for fi, frame in enumerate(frames):
        frame_time = frame.get("time")
        current = list(frame.get("eddies", []))

        # ---- 条件②：连续消失超过 gap 阈值的轨迹结束 ----
        survivors = []
        for tr in active:
            if fi - tr["last_frame"] > cfg.max_gap_days:
                tr["end_reason"] = "gap"
                finished.append(tr)
            else:
                survivors.append(tr)
        active = survivors

        matched_gi = set()
        ended_now = []

        # ---- 按极性分别做预测 + 全局最优分配 ----
        for pol_name in ("anticyclonic", "cyclonic"):
            tracks_p = [tr for tr in active if tr["polarity"] == pol_name]
            eddies_p = [(gi, ed) for gi, ed in enumerate(current)
                        if ed["polarity"] == pol_name]
            if not tracks_p or not eddies_p:
                continue

            cost_mat = np.full((len(tracks_p), len(eddies_p)), _BIG_COST)
            for i, tr in enumerate(tracks_p):
                gap = fi - tr["last_frame"]
                pred_lon, pred_lat = _predict_lonlat(
                    tr["observations"], gap, cfg)
                for j, (_, ed) in enumerate(eddies_p):
                    ok, c = _pair_cost(tr, ed, fi, pred_lon, pred_lat, cfg)
                    if ok:
                        cost_mat[i, j] = c

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for i, j in zip(row_ind, col_ind):
                if cost_mat[i, j] >= _BIG_COST / 2.0:
                    continue
                tr = tracks_p[i]
                gi, ed = eddies_p[j]
                matched_gi.add(gi)

                tr["observations"].append(_observation(ed, fi, frame_time))
                tr["last_frame"] = fi

                if ed["radius_km"] < cfg.small_radius_km:
                    tr["small_count"] += 1
                else:
                    tr["small_count"] = 0
                if tr["small_count"] >= cfg.small_radius_frames:
                    tr["end_reason"] = "small_radius"
                    ended_now.append(tr)

        # 小半径结束的轨迹移出活跃池
        if ended_now:
            end_ids = {id(tr) for tr in ended_now}
            finished.extend(ended_now)
            active = [tr for tr in active if id(tr) not in end_ids]

        # ---- 未匹配涡开启新轨迹 ----
        for gi, ed in enumerate(current):
            if gi in matched_gi:
                continue
            active.append({
                "track_id": next_id,
                "polarity": ed["polarity"],
                "observations": [_observation(ed, fi, frame_time)],
                "last_frame": fi,
                "small_count": 1
                if ed["radius_km"] < cfg.small_radius_km else 0,
                "end_reason": None,
            })
            next_id += 1

    finished.extend(active)
    return _build_tracks(finished, cfg)


def _build_tracks(raw_tracks, cfg):
    """组装轨迹输出，应用条件③寿命过滤，并重新连续编号。"""
    tracks_out = []
    for tr in raw_tracks:
        obs = tr["observations"]
        first_frame, last_frame = obs[0]["frame"], obs[-1]["frame"]
        lifetime = last_frame - first_frame + 1
        # 条件③：论文口径“持续活动超过28天”，严格大于（不含28天本身）
        if lifetime <= cfg.min_lifetime_days:
            continue

        radii = [o["radius_km"] for o in obs]
        amps = [o["amplitude_cm"] for o in obs]

        total_distance = 0.0
        for a, b in zip(obs[:-1], obs[1:]):
            total_distance += float(geo.haversine_km(
                a["lon"], a["lat"], b["lon"], b["lat"],
                cfg.earth_radius_km))
        mean_speed = total_distance / max(lifetime - 1, 1)

        # 能量聚合（沿路径各帧，忽略 None）
        ekes = [o["eke_cm2_s2"] for o in obs if o["eke_cm2_s2"] is not None]
        eis = [o["ei"] for o in obs if o["ei"] is not None]
        rots = [o["rotation_speed_m_s"] for o in obs
                if o["rotation_speed_m_s"] is not None]
        mean_eke = sum(ekes) / len(ekes) if ekes else None
        mean_ei = sum(eis) / len(eis) if eis else None
        mean_rot = sum(rots) / len(rots) if rots else None
        # 传播速度 c（km/天 -> cm/s）与非线性度 U/c
        c_cm_s = float(mean_speed) * (100000.0 / 86400.0)
        if mean_rot is not None and c_cm_s > 1e-9:
            nonlinearity = float(mean_rot * 100.0 / c_cm_s)
        else:
            nonlinearity = None

        tracks_out.append({
            "track_id": None,
            "polarity": tr["polarity"],
            "start_frame": int(first_frame),
            "end_frame": int(last_frame),
            "start_time": obs[0]["time"],
            "end_time": obs[-1]["time"],
            "lifetime_days": int(lifetime),
            "n_observations": int(len(obs)),
            "mean_radius_km": float(sum(radii) / len(radii)),
            "max_radius_km": float(max(radii)),
            "mean_amplitude_cm": float(sum(amps) / len(amps)),
            "total_distance_km": float(total_distance),
            "mean_speed_km_per_day": float(mean_speed),
            "mean_eke_cm2_s2": mean_eke,
            "mean_ei": mean_ei,
            "rotation_speed_m_s": mean_rot,
            "propagation_speed_cm_s": c_cm_s,
            "nonlinearity": nonlinearity,
            "end_reason": tr.get("end_reason") or "end_of_data",
            "path": obs,
        })

    for idx, t in enumerate(tracks_out, start=1):
        t["track_id"] = idx

    n_anti = sum(1 for t in tracks_out
                 if t["polarity"] == "anticyclonic")
    n_cyc = len(tracks_out) - n_anti
    return {
        "n_tracks": len(tracks_out),
        "n_anticyclonic": n_anti,
        "n_cyclonic": n_cyc,
        "tracks": tracks_out,
    }


