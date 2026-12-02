# -*- coding: utf-8 -*-
"""
动力参数：LNAM 角动量、Okubo-Weiss 与涡能量

- 局地归一化角动量 LNAM（AMEDA 思路）：用地转流在候选中心邻域计算，
  取值 [-1,1]，符号反映实际旋转方向，半球处理由 detection 层结合科氏参数完成。
- Okubo-Weiss 场 ow_field：应变与涡度的归一化量，旋转主导为负。
- 单涡能量 eddy_energy（对齐论文表2）：涡动动能 EKE、涡旋强度 EI、
  旋转速度，供 detection/tracking 直接输出。

仅依赖 numpy。
"""

import numpy as np

_OMEGA = 7.292115e-5          # 地球自转角速度（rad/s）


def compute_lnam(u, v, r0, c0, lon2d, lat2d, radius_px,
                 earth_radius_km):
    """
    计算单个中心的 LNAM。

    参数
    ----
    u, v : 2-D 地转流（m/s），可含 NaN（陆地/缺测自动跳过）
    r0, c0 : 中心整数行列号
    lon2d, lat2d : 二维坐标网格（度）
    radius_px : 邻域半径（像素）
    earth_radius_km : 地球半径（km）

    返回
    ----
    float，[-1,1]；无有效邻域或速度趋零时返回 0.0。
    """
    h, w = u.shape
    rmin = max(0, r0 - radius_px)
    rmax = min(h, r0 + radius_px + 1)
    cmin = max(0, c0 - radius_px)
    cmax = min(w, c0 + radius_px + 1)

    lon0, lat0 = lon2d[r0, c0], lat2d[r0, c0]
    coslat = np.cos(np.radians(lat0))
    r_m = earth_radius_km * 1000.0

    dx = np.radians(lon2d[rmin:rmax, cmin:cmax] - lon0) * r_m * coslat
    dy = np.radians(lat2d[rmin:rmax, cmin:cmax] - lat0) * r_m
    uu = u[rmin:rmax, cmin:cmax]
    vv = v[rmin:rmax, cmin:cmax]

    at_center = (np.abs(dx) < 1e-6) & (np.abs(dy) < 1e-6)
    valid = (~at_center) & np.isfinite(uu) & np.isfinite(vv)
    if not valid.any():
        return 0.0

    cross = dx * vv - dy * uu                       # 角动量 z 分量
    norm = np.sqrt(dx * dx + dy * dy) \
        * np.sqrt(uu * uu + vv * vv)

    l_sum = float(np.sum(cross[valid]))
    s_sum = float(np.sum(norm[valid]))
    if s_sum <= 1e-12:
        return 0.0
    return float(np.clip(l_sum / s_sum, -1.0, 1.0))


def _fill_nan(z):
    """NaN 用本场中位数填充（全 NaN 填 0），避免梯度传播 NaN。"""
    z = np.asarray(z, dtype=float)
    finite = np.isfinite(z)
    if finite.all():
        return z
    med = float(np.nanmedian(z[finite])) if finite.any() else 0.0
    out = z.copy()
    out[~finite] = med
    return out


def ow_field(u, v, x, y, lat2d):
    """计算 Okubo-Weiss 参数与相对涡度，均以科氏参数归一化。

        正常应变 Sn = du/dx - dv/dy
        剪切应变 Ss = dv/dx + du/dy
        相对涡度 zeta = dv/dx - du/dy
        W = Sn^2 + Ss^2 - zeta^2

    返回 (W/f^2, zeta/f)，f=2*Omega*sin(lat)；低纬 |f| 过小时置 NaN。
    旋转主导 W<0；北半球反气旋 zeta/f<0、气旋 zeta/f>0。
    """
    uf, vf = _fill_nan(u), _fill_nan(v)
    x1, y1 = np.asarray(x)[0, :], np.asarray(y)[:, 0]
    dudx = np.gradient(uf, x1, axis=1)
    dudy = np.gradient(uf, y1, axis=0)
    dvdx = np.gradient(vf, x1, axis=1)
    dvdy = np.gradient(vf, y1, axis=0)
    sn = dudx - dvdy
    ss = dvdx + dudy
    zeta = dvdx - dudy
    w = sn * sn + ss * ss - zeta * zeta

    f = 2.0 * _OMEGA * np.sin(np.radians(lat2d))
    safe = np.abs(f) > 1e-8
    wn = np.where(safe, w / np.where(safe, f * f, 1.0), np.nan)
    zf = np.where(safe, zeta / np.where(safe, f, 1.0), np.nan)
    return wn, zf


def eddy_energy(u, v, region, area_km2):
    """单涡能量参数（对齐论文表2）。

    参数
    ----
    u, v : 2-D 地转流（m/s），可含 NaN（区域内自动跳过）
    region : 2-D 布尔，该涡闭合区域
    area_km2 : 该涡物理面积（km²）

    返回
    ----
    dict：
        eke_cm2_s2         区域平均涡动动能 ½(u²+v²)，换算为 cm²/s²
        ei                 涡旋强度 EKE/面积（论文口径，单位 cm³/(s²·km)）
        rotation_speed_m_s 区域内最大地转转速 sqrt(u²+v²)（m/s）
    区域内无有效速度时三项均返回 None。
    """
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    m = np.asarray(region, dtype=bool) & np.isfinite(u) & np.isfinite(v)
    if not m.any():
        return {"eke_cm2_s2": None, "ei": None, "rotation_speed_m_s": None}
    u2v2 = u[m] ** 2 + v[m] ** 2
    eke = float(0.5 * np.mean(u2v2) * 1.0e4)       # m²/s² -> cm²/s²
    return {
        "eke_cm2_s2": eke,
        "ei": float(eke / float(area_km2)),
        "rotation_speed_m_s": float(np.sqrt(np.max(u2v2))),
    }


