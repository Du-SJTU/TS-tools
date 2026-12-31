from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass
import math
from typing import Any
Array = NDArray[np.float64]

@dataclass(slots=True)

# 一维 Gaussian basin-filling 偏置势。
# 每个 Gaussian 只沿加入时的 mode 方向起作用，用于将结构从正曲率势阱中推出。
class GaussianBias:
    center: Array
    mode: Array
    width: float
    height: float

    # 在给定 q/结构上评价能量、力或偏置势。
    # 同名函数在不同类中含义略有不同：GaussianBias.evaluate 评价偏置；GeneralizedCoordinates.evaluate 评价 Calculator。
    def evaluate(self, q: Array) -> tuple[float, Array]:
        # Gaussian 偏置只关心当前点相对 Gaussian 中心的位移。
        dq = np.asarray(q, dtype=float).ravel() - self.center
        # 把位移投影到加入 Gaussian 时保存的 mode 上，得到一维反应坐标 s。
        s = float(np.dot(dq, self.mode))
        # 标准 Gaussian 指数项：宽度越小，偏置越局域。
        exponent = -0.5 * (s / self.width) ** 2
        # Avoid underflow warnings while retaining a physically negligible tail.
        if exponent < -745.0:
            return 0.0, np.zeros_like(dq)
        value = float(self.height * math.exp(exponent))
        # 偏置力为 -dV/dq；这里的符号与 ASE force = -gradient 的约定一致。
        force = value * (s / (self.width * self.width)) * self.mode
        return value, force

    
    # 把对象转换成可 JSON 序列化的字典，用于输出日志或 result.json。
    def to_dict(self) -> dict[str, Any]:
        return {
            "center": self.center.tolist(),
            "mode": self.mode.tolist(),
            "width_A": self.width,
            "height_eV": self.height,
        }