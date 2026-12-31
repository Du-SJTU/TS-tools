from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from dataclasses import dataclass, field
from typing import Any
from ase import Atoms
from .gaussian_bias import GaussianBias
Array = NDArray[np.float64]

@dataclass(slots=True)
# 一次 dimer rotation 阶段的摘要。
# 包含最终模式、真实曲率、有效曲率、旋转力残差、是否收敛和偏置信息。
class RotationResult:
    mode: Array
    real_curvature: float
    effective_curvature: float
    rotation_force_norm: float
    steps: int
    converged: bool
    used_bias: bool
    bias_a: float
    bias_angle_deg: float = 0.0
    bias_energy: float = 0.0
    bias_curvature_shift: float = 0.0
    bias_released: bool = False
    bias_initial_real_curvature: float = 0.0

    @property
    
    # 兼容旧接口的属性。
    # v7 中字段名保留 rms，但实际返回的是配置的 rotation_force_metric。
    def rotation_force_rms(self) -> float:
        """Backward-compatible alias for pre-v5 callers.

        The stored value is now the configured convergence measure (Euclidean
        norm by default), not the component RMS used by the faulty older
        implementation.
        """
        return self.rotation_force_norm


@dataclass(slots=True)
# 一次平移/松弛阶段的摘要。
# q 和 evaluation 是阶段结束点；reason 说明结束原因，例如收敛、达到步数、力反转等。
class TranslationResult:
    q: Array
    evaluation: Evaluation
    converged: bool
    steps: int
    reason: str


@dataclass(slots=True)
# 整个 BP-CBD 搜索的最终返回对象。
# 其中 atoms 是最终结构，mode 是最终模式，history 是写入日志的结构化记录。
class BPCBDResult:
    converged: bool
    atoms: Atoms
    cycles: int
    force_evaluations: int
    curvature: float
    max_force: float
    max_stress: float | None
    message: str
    mode: Array
    gaussians: list[GaussianBias] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

CBDResult = BPCBDResult


@dataclass(slots=True)
# 一次势能面评价的返回结果。
# energy 是真实 PES 能量；generalized_force 是用于优化的广义力；atomic_forces 是常规原子力；stress 可选。
class Evaluation:
    energy: float
    generalized_force: Array
    atomic_forces: Array
    stress: Array | None


@dataclass(slots=True)
# 二次函数模式偏置的即时贡献。
# 用于 biased rotation 阶段把 dimer 模式限制在初始反应模式附近。
class ModeBiasTerms:
    active: bool
    cosine: float
    angle_deg: float
    energy: float
    image_force: Array
    curvature_shift: float