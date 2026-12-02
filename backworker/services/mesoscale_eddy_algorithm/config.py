# -*- coding: utf-8 -*-
"""
中尺度涡提取算法 —— 配置参数

所有阈值集中管理，默认值严格对应王萌等（2019）南海北部中尺度涡研究采用的
闭合等值线法。后端可按项目区域与数据分辨率实例化 EddyConfig 覆盖，
算法内部不出现硬编码魔数。

长度/高度类阈值统一以厘米(cm)、千米(km)、米(m)标注，与输入单位解耦：
SLA 输入支持 cm 或 m，由 sla_unit 声明，进入算法前统一换算为 cm。
"""

from dataclasses import dataclass


@dataclass
class EddyConfig:
    # ------------------------------------------------------------------
    # 输入与单位
    # ------------------------------------------------------------------
    sla_unit: str = "cm"          # 输入 SLA 单位，可选 "cm" 或 "m"
    earth_radius_km: float = 6371.0088

    # ------------------------------------------------------------------
    # 单帧识别（闭合等值线法七条件）
    # ------------------------------------------------------------------
    # 条件①：1°×1° 滑动窗口内局地极值，且 |SLA| 超过阈值
    extrema_window_deg: float = 1.0     # 局地极值滑动窗口尺度（度）
    min_abs_sla_cm: float = 4.0         # 极值振幅下限（cm）

    # 条件②：多个同类极值距离过近时合并，反气旋保留最高值、气旋保留最低值
    merge_distance_km: float = 25.0     # 极值合并距离（km）

    # 条件③：浅水陆架上的极值忽略（depth < 阈值）；未提供 depth 时跳过
    shelf_depth_m: float = 200.0        # 陆架水深阈值（m）

    # 条件④：涡旋影响范围最小像素数
    min_area_pixels: int = 9

    # 条件⑤：从极值向外以固定步长搜索闭合等值线
    # 论文口径 0.5 cm；短期优化借鉴 PET 2mm 切片，默认细化到 0.2 cm
    contour_step_cm: float = 0.2        # 等值线搜索步长（cm）

    # 条件⑥：等效半径下限（罗斯贝第一斜压变形半径约 45–55 km）
    min_radius_km: float = 50.0         # 涡旋最小半径（km）

    # 条件⑦：涡心与最外层闭合等值线的振幅差下限
    min_amplitude_cm: float = 3.0       # 最小闭合振幅（cm）

    # 短期优化：AMEDA 局地归一化角动量（LNAM）动力约束，需传入地转流 u/v
    lnam_enabled: bool = True           # 提供 u/v 时是否做角动量判别
    lnam_radius_px: int = 2             # 邻域半径（像素），2 即 5×5
    lnam_sign_check: bool = True        # 是否要求 LNAM 符号与 SLA 极性一致
    lnam_min_abs: float = 0.05          # 归一化角动量有效下限（弱旋转剔除）

    # ------------------------------------------------------------------
    # 识别层增强（R1-R4，均可回退论文口径，不强制硬剔除）
    # ------------------------------------------------------------------
    # R1：边界圆拟合，输出形状误差/圆度；主半径仍为整像素等效半径
    circle_fit_enabled: bool = True

    # R2：极值振幅门槛模式。"fixed" 用 min_abs_sla_cm；
    #     "adaptive" 用 k×局部 SLA 标准差，平坦区有下限保护
    threshold_mode: str = "fixed"
    adaptive_std_k: float = 1.0

    # R3：Okubo-Weiss 物理判据（需 u/v，核心区统计，软指标不硬剔除）
    ow_enabled: bool = True
    ow_core_half: int = 1               # 核心区半边长（像素），1 即 3×3

    # R4：复合质量分，各分量权重（非负，缺失分量自动重归一化）
    quality_enabled: bool = True
    quality_weight_lnam: float = 1.0
    quality_weight_ow: float = 1.0
    quality_weight_circ: float = 1.0
    quality_weight_amp: float = 1.0
    quality_weight_rad: float = 1.0

    # ------------------------------------------------------------------
    # 层次结构合格判定（对齐 Tian & Kong, ESSD 2026，可回退）
    # ------------------------------------------------------------------
    # 单种子闭合区同时满足像素/形状/振幅才判为 eddy；不达标则该种子保留为
    # 裸种子（seed）。多种子闭合区内部无合格 eddy 时为 multicore，否则为
    # eddygroup（group）。关闭开关则回到“单种子即 eddy、多种子即 group”。
    hierarchy_qualification: bool = True
    hierarchy_min_pixels: int = 20
    hierarchy_max_pixels: int = 4000
    hierarchy_max_shape_error: float = 0.55
    hierarchy_min_amplitude_cm: float = 1.0

    # ------------------------------------------------------------------
    # 多帧追踪（三条件）
    # ------------------------------------------------------------------
    # 条件①：相邻时刻涡心移动不超过 1 个网格（约 28 km/天）
    max_move_km: float = 28.0           # 相邻帧最大匹配距离（km）

    # 条件②：允许的短期缺测/消失天数；超过则轨迹结束
    max_gap_days: int = 3               # 最大允许空缺帧数

    # 条件②：连续若干帧半径小于阈值则判定涡旋结束
    small_radius_km: float = 45.0       # 小半径阈值（km）
    small_radius_frames: int = 3        # 连续小半径判结束的帧数

    # 条件③：仅保留寿命“严格超过”该门槛的轨迹（论文口径 lifetime > 28，
    # 即从29天起算，不含28天本身）
    min_lifetime_days: int = 1         # 寿命门槛（天）

    # P2/P3：运动预测匹配的代价权重（各项为归一化无量纲代价）
    cost_weight_position: float = 1.0    # 预测位置偏差权重
    cost_weight_radius: float = 0.5      # 半径相似度权重
    cost_weight_amplitude: float = 0.5   # 振幅相似度权重
    velocity_window: int = 5             # 速度估计使用的最近观测段数

    # ------------------------------------------------------------------
    # 工程选项
    # ------------------------------------------------------------------
    # 边界像素裕量：连通域触及网格外边界即视为等值线不闭合
    touch_border_open: bool = True

    def __post_init__(self):
        self._validate()

    def _validate(self):
        """参数级 fail-fast 校验，避免非法阈值进入计算。"""
        if self.sla_unit not in ("cm", "m"):
            raise ValueError("sla_unit 仅支持 'cm' 或 'm'，当前 %r"
                             % self.sla_unit)
        positive_fields = [
            "extrema_window_deg", "min_abs_sla_cm", "merge_distance_km",
            "shelf_depth_m", "contour_step_cm", "min_radius_km",
            "min_amplitude_cm", "max_move_km", "earth_radius_km",
        ]
        for name in positive_fields:
            if float(getattr(self, name)) <= 0:
                raise ValueError("参数 %s 必须为正数，当前 %r"
                                 % (name, getattr(self, name)))
        if self.min_area_pixels < 1:
            raise ValueError("min_area_pixels 至少为 1，当前 %d"
                             % self.min_area_pixels)
        if self.max_gap_days < 0 or self.small_radius_frames < 1:
            raise ValueError("追踪帧数参数非法")
        if self.min_lifetime_days < 1:
            raise ValueError("min_lifetime_days 至少为 1")
        for name in ("cost_weight_position", "cost_weight_radius",
                     "cost_weight_amplitude"):
            if float(getattr(self, name)) < 0:
                raise ValueError("代价权重 %s 不能为负" % name)
        if self.velocity_window < 1:
            raise ValueError("velocity_window 至少为 1")
        if self.lnam_radius_px < 1:
            raise ValueError("lnam_radius_px 至少为 1")
        if not 0.0 <= self.lnam_min_abs <= 1.0:
            raise ValueError("lnam_min_abs 必须落在 [0,1]")
        if self.threshold_mode not in ("fixed", "adaptive"):
            raise ValueError("threshold_mode 仅支持 'fixed'/'adaptive'，当前 %r"
                             % self.threshold_mode)
        if float(self.adaptive_std_k) <= 0:
            raise ValueError("adaptive_std_k 必须为正")
        if self.ow_core_half < 1:
            raise ValueError("ow_core_half 至少为 1")
        q_weights = [
            self.quality_weight_lnam, self.quality_weight_ow,
            self.quality_weight_circ, self.quality_weight_amp,
            self.quality_weight_rad,
        ]
        for w in q_weights:
            if float(w) < 0:
                raise ValueError("质量分权重不能为负")
        if float(sum(q_weights)) <= 0:
            raise ValueError("质量分权重至少有一个为正")
        if self.hierarchy_min_pixels < 1 \
                or self.hierarchy_max_pixels < self.hierarchy_min_pixels:
            raise ValueError("hierarchy 像素上下限非法（须 1 ≤ min ≤ max）")
        if not 0.0 < float(self.hierarchy_max_shape_error) <= 1.0:
            raise ValueError("hierarchy_max_shape_error 须落在 (0,1]")
        if float(self.hierarchy_min_amplitude_cm) < 0.0:
            raise ValueError("hierarchy_min_amplitude_cm 不能为负")


