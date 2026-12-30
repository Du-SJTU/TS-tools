"""
ASE implementation of the BP-CBD/CBD transition-state algorithm.
The implementation follows the published algorithmic ingredients in:
* Shang and Liu, JCTC 2010: constrained modified-Broyden dimer rotation
  and multi-step constrained-Broyden translation.
* Shang and Liu, JCTC 2012: quadratic mode-preserving bias for rotation in
  positive-curvature basins and one-dimensional Gaussian basin filling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence
import json
import math
import warnings

import numpy as np
from numpy.typing import NDArray

from ase import Atoms
from ase.calculators.calculator import Calculator, PropertyNotImplementedError
from ase.filters import FrechetCellFilter
from ase.geometry import find_mic
from ase.io import read, write
from ase.io.trajectory import Trajectory
from ase.stress import full_3x3_to_voigt_6_stress

Array = NDArray[np.float64]
GPA_PER_EV_A3 = 160.21766208
# =============================================================================
# BP-CBD 主流程可以概括为：
#   1. 从 input.arc 和 uncm.arc 构造初始反应模式 N。
#   2. 对 dimer 做预旋转，估计真实曲率 C。
#   3. 若 C>0，则加入二次模式偏置，防止模式滑向无关软模。
#   4. 若确认 C<0，则沿负曲率模式执行 constrained-Broyden translation。
#   5. 若仍在正曲率 basin，则加入 Gaussian basin-filling 偏置并松弛。
#   6. 力和最终负模式检查都满足后输出 TS。
#
# 代码中的 q 是“广义坐标”：固定晶胞时为原子坐标，relax_cell=True 时还包含晶胞自由度。
# mode/N 均指归一化后的广义坐标方向；force 均采用 ASE force=-dE/dq 的符号。
# =============================================================================



@dataclass(slots=True)
# 参数集合：保存 LASP/CBD 输入关键字以及本 ASE 实现需要的数值安全控制。
# 注意：这里的默认值就是 v7 的默认值；本注释版不改变任何默认参数。
# 用户调参时通常优先关注 maxstep/maxcycle/maxdist/fact/PerNdist/PerVdist/Rotftol/TSftol。
class BPCBDParameters:
    """Parameters for the BP-CBD search.

    The first block keeps the names and default values supplied in the request.
    The second block contains implementation controls that are not LASP CBD
    keywords.  Gaussian basin-filling controls are explicit because the 2012
    paper needs them, while they are not included in the supplied CBD keyword
    list.
    """
    # -------------------------------------------------------------------------
    # 参数说明
    # -------------------------------------------------------------------------
    # 主参数：
    #   maxstep      : 每个负曲率 CBD translation block 的最大 Broyden 微步数。
    #   maxcycle     : 外层 BP-CBD 循环次数；每个 cycle 都会重新做 dimer
    #                  rotation，然后根据曲率选择负模式平移或正曲率填谷。
    #   NTS_repeat   : 保留 LASP 关键词；当前实现只做一次 TS 搜索，不在内部
    #                  自动重复多条 TS。
    #   maxdist      : 单个 translation block 中沿反应模式累计位移上限，
    #                  对应 LASP 的 reaction-direction dist。
    #   fact         : 原子自由度 Broyden 初始逆 Jacobian 缩放，越大步子越激进。
    #   cellfact     : 晶胞自由度缩放；relax_cell=False 时不会影响坐标更新。
    #   TSftol       : TS 收敛的最大原子力分量阈值，单位 eV/Å。
    #   TSstrtol     : 可变晶胞时的最大应力阈值；relax_cell=False 时只记录，
    #                  不参与收敛。
    #   Rotftol_preRot : 宽松预旋转阈值，用于判断是否需要二次偏置。
    #   Rotftol      : 最终/无偏 dimer rotation 的严格阈值。
    #   PerNdist     : 单个 Broyden 微步沿模式 N 的最大位移。
    #   PerVdist     : 单个 Broyden 微步沿垂直 N 的最大位移。
    #   RotMaxStep_preRot / RotMaxStep : 预旋转/正式旋转的最大更新次数。
    #   extrapodist/extraponum : 最终沿负模式导出 TSmode.arc 的外推距离/帧数。
    #   rot_sd       : 是否用 steepest-descent 旋转替代 Broyden 旋转，主要调试用。
    #   rot_sd_stepsize : rot_sd=True 时的旋转步长。
    #
    # 实现控制参数：
    #   dimer_distance : dimer 半长度 d。越小越接近 Hessian，但对 ML 势能面噪声
    #                    更敏感；默认与常用 dimer 设置一致。
    #   broyden_history / broyden_regularization : limited-memory multisecant
    #                    Broyden 的历史长度和正则项，控制稳定性。
    #   negative_mode_solver : v7 新增；进入负曲率后如何精修负模式。
    #                    davidson=直接局部 Davidson，fallback=先 Broyden 失败后Davision，
    #                    broyden=保留旧行为。
    #   rotation_force_metric : dimer 旋转力收敛度量，默认 norm；不要在大体系
    #                    上使用 rms，否则会被 sqrt(3N) 人为缩小。
    #   positive_curvature_bias_* : 2012 年二次模式偏置 V_N 的控制参数，默认
    #                    第一 biased-rotation 评价点令 a=C_e。
    #   gaussian_*    : 2012 年一维 Gaussian basin-filling 参数；对当前已给的
    #                    闭源正确输出，通常应当不触发 Gaussian。
    # -------------------------------------------------------------------------
    maxstep: int = 20
    maxcycle: int = 200
    NTS_repeat: int = 1
    maxdist: float = 0.1000
    fact: float = 0.0500
    cellfact: float = 0.5000
    TSftol: float = 0.0500
    TSstrtol: float = 0.1000
    Rotftol_preRot: float = 0.5000
    Rotftol: float = 0.0300
    PerNdist: float = 0.0100
    PerVdist: float = 0.0500
    RotMaxStep_preRot: int = 8
    RotMaxStep: int = 18
    extrapodist: float = 0.0200
    extraponum: int = 8
    rot_sd: bool = False
    rot_sd_stepsize: float = 0.1000
    # Dimer/Broyden numerical controls.
    dimer_distance: float = 0.0050
    broyden_history: int = 8
    broyden_regularization: float = 1.0e-3
    # The 2010 constrained-Broyden rotation applies the full Broyden
    # displacement to the dimer endpoint and then renormalizes it back to
    # the dimer sphere (paper eq. 12).  LASP exposes no per-rotation angle
    # cap.  A finite cap is retained only as an optional ASE safety control.
    max_rotation_angle_deg: float | None = None
    # Once biased rotation has entered a real negative-curvature sector, a
    # pure residual-minimizing Broyden rotation can still drift to a nearby
    # positive soft mode because every Hessian eigenvector is a zero of the
    # rotational residual.  Use a local Rayleigh-Ritz/Davidson refinement to
    # target the negative eigenpair while retaining the supplied reaction mode.
    negative_mode_solver: str = "davidson"  # "davidson", "broyden", "fallback"
    negative_mode_subspace_max: int = 18
    negative_mode_overlap_min: float = 0.05
    max_atom_step_safety: float | None = 0.25
    max_cell_strain_step: float = 0.02
    minimum_negative_curvature: float = 1.0e-5
    max_backtracks: int = 8
    stress_unit: str = "GPa"
    # LASP-style vector diagnostics use the Euclidean magnitude of the
    # generalized force.  The old implementation used component RMS, which
    # shrinks a 3N-vector by sqrt(3N) and can falsely declare dimer rotation
    # converged in large systems.
    rotation_force_metric: str = "norm"  # "norm", "max", or legacy "rms"
    lambda_force_rms: bool = False
    # The 2010 paper defines N_ini = R_GS - R_IS directly.  Removing the
    # average Cartesian displacement is optional, not the default.
    project_translation_mode: bool = False
    # Exact 2012 quadratic mode-bias controls.
    positive_curvature_bias: bool = True
    positive_curvature_bias_factor: float = 1.0
    positive_curvature_bias_margin: float = 0.0
    positive_curvature_bias_release: float = 0.0
    # 2012 Gaussian basin-filling controls.  The paper and the
    # supplied LASP trace use ds = 0.1 A; this is independent of CBD.maxdist.
    gaussian_width: float | None = 0.1000
    gaussian_target_force: float = 0.10
    gaussian_relax_fmax: float = 0.15
    gaussian_relax_maxstep: int = 20
    gaussian_min_height: float = 1.0e-4
    gaussian_max_height: float = 10.0
    max_gaussians: int = 10
    stop_gaussian_on_real_force_reversal: bool = True

    # Optional 2010 stopping checks.  The supplied LASP trace normally ran a
    # full translation block, so these are disabled by default.
    translation_turning_stop: bool = False  # 这个参数要设置为F，否则可能会导致平移时不断失败，后期要去除
    break_on_nonpositive_secant: bool = False # 这个参数要设置为F，否则会导致broyden失败，后期要去除
    # LASP evaluates one final trial after the printed maxstep-th point.
    # If that trial is not converged, the next cycle restarts from the
    # preceding point rather than committing the final trial.
    rollback_last_unconverged_translation: bool = False

    # Final saddle validation.
    final_mode_double_check: bool = True
#    mode_check_require_tolerance: bool = False

    
    # 参数合法性检查和字符串选项规范化。
    # 只检查取值范围，不改变算法流程。
    def __post_init__(self) -> None:
        positive_names = (
            "maxstep",
            "maxcycle",
            "NTS_repeat",
            "maxdist",
            "fact",
            "cellfact",
            "TSftol",
            "Rotftol_preRot",
            "Rotftol",
            "PerNdist",
            "PerVdist",
            "RotMaxStep_preRot",
            "RotMaxStep",
            "extrapodist",
            "extraponum",
            "dimer_distance",
            "broyden_history",
            "negative_mode_subspace_max",
            "max_cell_strain_step",
            "gaussian_target_force",
            "gaussian_relax_fmax",
            "gaussian_relax_maxstep",
            "gaussian_min_height",
            "gaussian_max_height",
            "max_gaussians",
        )
        for name in positive_names:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.TSstrtol < 0:
            raise ValueError("TSstrtol must be non-negative")
        if self.broyden_regularization < 0:
            raise ValueError("broyden_regularization must be non-negative")
        if self.positive_curvature_bias_factor <= 0:
            raise ValueError("positive_curvature_bias_factor must be positive")
        if self.positive_curvature_bias_margin < 0:
            raise ValueError("positive_curvature_bias_margin must be non-negative")
        if self.gaussian_width is not None and self.gaussian_width <= 0:
            raise ValueError("gaussian_width must be positive or None")
        if self.max_rotation_angle_deg is not None:
            if not (0.0 < self.max_rotation_angle_deg < 90.0):
                raise ValueError("max_rotation_angle_deg must be in (0, 90) or None")
        if self.max_atom_step_safety is not None and self.max_atom_step_safety <= 0:
            raise ValueError("max_atom_step_safety must be positive or None")
        if self.stress_unit.lower() not in {"gpa", "ev/a^3", "ev/ang^3", "ase"}:
            raise ValueError("stress_unit must be 'GPa' or 'eV/A^3'")
        metric = self.rotation_force_metric.lower()
        if metric not in {"norm", "max", "rms"}:
            raise ValueError("rotation_force_metric must be 'norm', 'max', or 'rms'")
        self.rotation_force_metric = metric
        solver = self.negative_mode_solver.lower()
        if solver not in {"davidson", "broyden", "fallback"}:
            raise ValueError(
                "negative_mode_solver must be 'davidson', 'broyden', or 'fallback'"
            )
        self.negative_mode_solver = solver
        if not (0.0 <= self.negative_mode_overlap_min <= 1.0):
            raise ValueError("negative_mode_overlap_min must be in [0, 1]")


# Backwards-friendly name.
CBDParameters = BPCBDParameters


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

# 有限记忆 modified-Broyden 近似逆 Jacobian。
# rotation 中用它从旋转残差得到端点位移；translation 中用它从平移残差得到几何步长。
# 该类只保存最近若干个 dx/dr 割线对，不显式构造完整 3N×3N 矩阵。
class ModifiedBroyden:
    """Regularized limited-memory multisecant inverse-Jacobian update.
    This is the compact multisecant form of a modified-Broyden update.  It
    satisfies all retained secant equations in a regularized least-squares
    sense without materializing a dense 3N x 3N matrix.
    """
    
    # 构造对象并保存运行所需状态。
    # 对于优化器类，这一步还会复制 Atoms、绑定 Calculator、初始化日志和轨迹文件。
    def __init__(
        self,
        alpha: float | Array,
        max_history: int = 8,
        regularization: float = 1.0e-3,
        tiny: float = 1.0e-14,
    ) -> None:
        a = np.asarray(alpha, dtype=float)
        self.alpha: float | Array = float(a) if a.ndim == 0 else a.ravel().copy()
        self.max_history = int(max_history)
        self.regularization = float(regularization)
        self.tiny = float(tiny)
        self._dx: list[Array] = []
        self._dr: list[Array] = []

    
    # 清空 Broyden 历史。
    # 当偏置状态切换或历史不可靠时，需要重新开始割线累积。
    def reset(self) -> None:
        self._dx.clear()
        self._dr.clear()

    
    # 初始逆 Jacobian 作用。
    # 标量 alpha 表示统一步长；向量 alpha 允许原子和晶胞自由度使用不同尺度。
    def _g0(self, v: Array) -> Array:
        x = np.asarray(v, dtype=float).ravel()
        if np.isscalar(self.alpha):
            return float(self.alpha) * x
        if self.alpha.shape != x.shape:
            raise ValueError("Broyden alpha vector has incompatible shape")
        return self.alpha * x

    
    # 加入一个新的 Broyden 割线对 dx/dr。
    # 返回值 positive 用于判断割线是否保持正定方向，便于 translation 保护。
    def update(self, dx: Array, dr: Array) -> bool:
        dxv = np.asarray(dx, dtype=float).ravel().copy()
        drv = np.asarray(dr, dtype=float).ravel().copy()
        ndx = float(np.linalg.norm(dxv))
        ndr = float(np.linalg.norm(drv))
        if ndx <= self.tiny or ndr <= self.tiny:
            return True
        # dx·dr > 0 表示割线方向近似正定；若非正，translation 可选择中断并重新旋转。
        positive = bool(float(np.dot(dxv, drv)) > self.tiny * ndx * ndr)
        self._dx.append(dxv)
        self._dr.append(drv)
        if len(self._dx) > self.max_history:
            self._dx.pop(0)
            self._dr.pop(0)
        return positive

    
    # 把近似逆 Jacobian 作用到给定向量。
    # 实现的是有限记忆多割线最小二乘形式。
    def apply(self, v: Array) -> Array:
        vec = np.asarray(v, dtype=float).ravel()
        g0v = self._g0(vec)
        if not self._dx:
            return g0v
        # D_R 保存残差变化列向量，是多割线方程中的右侧基。
        d_r = np.column_stack(self._dr)
        d_x = np.column_stack(self._dx)
        # U = D_X - G0 D_R，表示有限记忆修正相对初始逆 Jacobian 的增量。
        u = d_x - np.column_stack([self._g0(d_r[:, i]) for i in range(d_r.shape[1])])
        # Gram 矩阵用于把当前向量投影到历史残差变化张成的子空间。
        gram = d_r.T @ d_r
        # 小的 Tikhonov 正则项可以避免历史向量近线性相关时矩阵奇异。
        reg = self.regularization**2
        try:
            coeff = np.linalg.solve(
                gram + reg * np.eye(gram.shape[0]), d_r.T @ vec
            )
        except np.linalg.LinAlgError:
            coeff = np.linalg.pinv(gram + reg * np.eye(gram.shape[0])) @ (d_r.T @ vec)
        # 返回 Gv：初始近似贡献加上历史割线修正贡献。
        return g0v + u @ coeff

    
    # 把优化残差转换成一步几何/模式更新。
    # 符号约定为 step = -G * residual。
    def step_from_residual(self, residual: Array) -> Array:
        return -self.apply(residual)



# 把 ASE Atoms 包装成 BP-CBD 使用的广义坐标。
# 固定晶胞时 q 只包含原子坐标；可变晶胞时 q 还包含 FrechetCellFilter 的 3×3 晶胞自由度。
class GeneralizedCoordinates:
    """Atomic coordinates plus optional logarithmic cell degrees of freedom."""
    # 构造对象并保存运行所需状态。
    # 对于优化器类，这一步还会复制 Atoms、绑定 Calculator、初始化日志和轨迹文件。
    def __init__(
        self,
        atoms: Atoms,
        relax_cell: bool,
        cell_mask: Sequence[bool] | None = None,
        scalar_pressure: float = 0.0,
    ) -> None:
        self.atoms = atoms
        self.relax_cell = bool(relax_cell)
        self.natoms = len(atoms)
        self.filter: FrechetCellFilter | None = None
        if self.relax_cell:
            if not np.any(atoms.pbc):
                raise ValueError("relax_cell=True requires a periodic structure")
            # FrechetCellFilter 将晶胞自由度转换为与原子坐标类似的优化变量。
            self.filter = FrechetCellFilter(
                atoms,
                mask=cell_mask,
                exp_cell_factor=float(max(self.natoms, 1)),
                scalar_pressure=scalar_pressure,
            )
            self.shape = (self.natoms + 3, 3)
        else:
            self.shape = (self.natoms, 3)

    @property
    # 返回广义坐标总自由度数。
    def ndof(self) -> int:
        return int(np.prod(self.shape))

    # 读取当前结构的广义坐标 q。
    def get(self) -> Array:
        if self.filter is None:
            return np.asarray(self.atoms.get_positions(), dtype=float).ravel().copy()
        return np.asarray(self.filter.get_positions(), dtype=float).ravel().copy()

    # 把广义坐标 q 写回 ASE Atoms 或 FrechetCellFilter。
    def set(self, q: Array) -> None:
        arr = np.asarray(q, dtype=float).reshape(self.shape)
        if self.filter is None:
            self.atoms.set_positions(arr)
        else:
            self.filter.set_positions(arr)

    
    # 读取当前结构的广义力。
    # 固定晶胞时就是原子力；可变晶胞时还包含晶胞相关力。
    def generalized_force(self) -> Array:
        if self.filter is None:
            return np.asarray(self.atoms.get_forces(), dtype=float).ravel().copy()
        return np.asarray(self.filter.get_forces(), dtype=float).ravel().copy()

    @staticmethod
    # 将 ASE 约束投影到力上。
    # 这保证被冻结自由度不会被 BP-CBD 误推动。
    def _apply_force_constraints(atoms: Atoms, forces: Array) -> Array:
        constrained = np.asarray(forces, dtype=float).copy()
        for constraint in atoms.constraints:
            constraint.adjust_forces(atoms, constrained)
        return constrained

    @staticmethod
    # 把 Calculator 返回的 stress 统一为 ASE Voigt 六分量格式。
    def _stress_to_voigt(stress: Any) -> Array:
        arr = np.asarray(stress, dtype=float)
        if arr.shape == (3, 3):
            return np.asarray(full_3x3_to_voigt_6_stress(arr), dtype=float)
        if arr.size == 6:
            return arr.reshape(6).copy()
        raise ValueError(f"Calculator returned stress with unsupported shape {arr.shape}")

    
    # 在给定 q/结构上评价能量、力或偏置势。
    # 同名函数在不同类中含义略有不同：GaussianBias.evaluate 评价偏置；GeneralizedCoordinates.evaluate 评价 Calculator。
    def evaluate(self, q: Array, need_stress: bool = True) -> Evaluation:
        """Evaluate one geometry without repeating an expensive ML forward pass.

        A well-behaved ASE Calculator calls ``super().calculate(...)`` and ASE
        then reuses all properties written to ``results``.  Some custom ML
        calculators do not set ``calculator.atoms``; in that case every call to
        ``get_potential_energy()``, ``get_forces()`` and ``get_stress()`` is
        treated as a new geometry and launches another model evaluation.

        We first request energy, then consume forces/stress already present in
        ``results``.  When a non-standard calculator omitted ``self.atoms``, a
        snapshot is installed so subsequent ASE getters see the same geometry.
        """
        self.set(q)
        calc = self.atoms.calc
        if calc is None:
            raise RuntimeError("Atoms object has no Calculator")

        # 先请求 energy，ASE Calculator 通常会一次性填充 energy/forces/stress 到 results。
        energy = float(self.atoms.get_potential_energy())
        if getattr(calc, "atoms", None) is None and getattr(calc, "results", None):
            # Compatibility repair for custom calculators that forgot
            # ``super().calculate``.  This also prevents energy/force/stress
            # from being taken from three independent noisy GPU evaluations.
            calc.atoms = self.atoms.copy()

        # 优先从 results 读取力，避免对昂贵 ML/DFT Calculator 进行重复 evaluate。
        raw_forces = calc.results.get("forces")
        if raw_forces is None:
            forces = np.asarray(self.atoms.get_forces(), dtype=float).copy()
        else:
            # Calculator 原始力需要再经过 ASE constraints 投影，保证固定原子力为约束兼容形式。
            forces = self._apply_force_constraints(self.atoms, raw_forces)

        stress: Array | None = None
        if need_stress and np.any(self.atoms.pbc):
            raw_stress = calc.results.get("stress")
            if raw_stress is not None:
                stress = self._stress_to_voigt(raw_stress)
            else:
                try:
                    stress = np.asarray(
                        self.atoms.get_stress(voigt=True), dtype=float
                    ).copy()
                except PropertyNotImplementedError:
                    if self.relax_cell:
                        raise

        if self.filter is None:
            gf = forces.ravel().copy()
        else:
            # With calc.atoms/results now synchronized this normally reuses the
            # same force/stress evaluation rather than calling the model again.
            # 可变晶胞时广义力包含原子力和晶胞力；该力由 Filter 根据 stress 组合得到。
            gf = np.asarray(self.filter.get_forces(), dtype=float).ravel().copy()
        return Evaluation(energy, gf, forces, stress)

    
    # 生成 Broyden 初始步长尺度向量。
    # 原子坐标用 fact；晶胞自由度用 cellfact。
    def scale_vector(self, fact: float, cellfact: float) -> Array:
        scale = np.full(self.ndof, float(fact), dtype=float)
        if self.relax_cell:
            # 广义坐标中前 3N 个是原子坐标，其后是 3×3 晶胞自由度。
            scale[3 * self.natoms :] = float(cellfact)
        return scale

    
    # 限制单步中任意原子的最大位移，避免 ML 势或电子结构计算越界。
    def limit_atom_step(self, step: Array, max_step: float | None) -> Array:
        out = np.asarray(step, dtype=float).ravel().copy()
        if max_step is None or self.natoms == 0:
            return out
        shaped = out.reshape(self.shape)
        atom_part = shaped[: self.natoms]
        norms = np.linalg.norm(atom_part, axis=1)
        largest = float(norms.max(initial=0.0))
        if largest > max_step:
            # 所有原子步长按同一比例缩放，保持方向不变，只限制最大原子位移。
            atom_part *= max_step / largest
        return out

    
    # 限制可变晶胞计算中的单步晶胞应变。
    def limit_cell_step(self, step: Array, max_strain: float) -> Array:
        out = np.asarray(step, dtype=float).ravel().copy()
        if not self.relax_cell:
            return out
        shaped = out.reshape(self.shape)
        cell_part = shaped[self.natoms :]
        norm = float(np.linalg.norm(cell_part)) / float(max(self.natoms, 1))
        if norm > max_strain:
            # 晶胞步按比例缩放，避免一次产生过大应变。
            cell_part *= max_strain / norm
        return out

    
    # 临时把 q 写入结构并复制一帧用于轨迹/ARC 输出，随后恢复原 q。
    def snapshot(self, q: Array) -> Atoms:
        old = self.get()
        try:
            self.set(q)
            image = self.atoms.copy()
            image.calc = None
            return image
        finally:
            self.set(old)



# BP-CBD 优化器主体。
# 内部流程是：初始化反应模式 → rotation → 根据曲率选择负模式平移或 Gaussian basin filling → 终止检查。
class BPCBD:
    """One BP-CBD transition-state optimization pass."""
    # 构造对象并保存运行所需状态。
    # 对于优化器类，这一步还会复制 Atoms、绑定 Calculator、初始化日志和轨迹文件。
    def __init__(
        self,
        atoms: Atoms,
        calculator: Calculator,
        initial: Atoms,
        final: Atoms,
        params: BPCBDParameters | None = None,
        *,
        relax_cell: bool = False,
        cell_mask: Sequence[bool] | None = None,
        scalar_pressure: float = 0.0,
        output_dir: str | Path = "bpcbd_run",
        callback: Callable[[Atoms, dict[str, Any]], None] | None = None,
    ) -> None:
        self.params = params or BPCBDParameters()
        self.calculator = calculator
        self.atoms = atoms.copy()
        self.atoms.calc = calculator
        self.initial = initial.copy()
        self.final = final.copy()
        self._validate_structures()

        self.relax_cell = bool(relax_cell)
        self.coords = GeneralizedCoordinates(
            self.atoms,
            relax_cell=self.relax_cell,
            cell_mask=cell_mask,
            scalar_pressure=scalar_pressure,
        )
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "bpcbd.log"
        self.callback = callback
        self.force_evaluations = 0
        self.history: list[dict[str, Any]] = []
        self.gaussians: list[GaussianBias] = []
        self._trajectory = Trajectory(str(self.output_dir / "bpcbd.traj"), "w")

        self._initial_y, self._final_y = self._endpoint_coordinates()

    
    # 检查 input.arc 与 uncm.arc 两端点的原子数和元素顺序一致。
    def _validate_structures(self) -> None:
        n = len(self.atoms)
        symbols = self.atoms.get_chemical_symbols()
        for label, obj in (("initial", self.initial), ("final", self.final)):
            if len(obj) != n:
                raise ValueError(f"{label} has {len(obj)} atoms; expected {n}")
            if obj.get_chemical_symbols() != symbols:
                raise ValueError(f"Atomic symbols/order differ in {label} structure")

    @staticmethod
    # 归一化向量；BP-CBD 中 mode 必须保持单位长度。
    def _normalize(v: Array, eps: float = 1.0e-15) -> Array:
        vec = np.asarray(v, dtype=float).ravel()
        norm = float(np.linalg.norm(vec))
        if norm <= eps:
            raise ValueError("Cannot normalize a near-zero vector")
        return vec / norm

    @staticmethod
    # 计算向量 v 在单位模式 n 上的平行分量。
    def _parallel(v: Array, n: Array) -> Array:
        return float(np.dot(v, n)) * n

    @staticmethod
    # 计算分量 RMS，仅用于诊断或 legacy 选项。
    def _rms(v: Array) -> float:
        arr = np.asarray(v, dtype=float)
        return float(np.sqrt(np.mean(arr * arr)))

    @staticmethod
    # 计算欧氏范数。
    def _norm(v: Array) -> float:
        return float(np.linalg.norm(np.asarray(v, dtype=float).ravel()))

    
    # 根据 rotation_force_metric 选择旋转力收敛量。
    def _rotation_measure(self, v: Array) -> float:
        arr = np.asarray(v, dtype=float).ravel()
        metric = self.params.rotation_force_metric
        if metric == "norm":
            return float(np.linalg.norm(arr))
        if metric == "max":
            return float(np.max(np.abs(arr), initial=0.0))
        return self._rms(arr)

    @staticmethod
    
    # 返回最大原子力分量，用作 TSftol 收敛判断。
    def _max_force_component(forces: Array) -> float:
        return float(np.max(np.abs(np.asarray(forces, dtype=float)), initial=0.0))

    
    # 返回最大应力分量，并按 stress_unit 转换单位。
    def _max_stress(self, stress: Array | None) -> float | None:
        if stress is None:
            return None
        value = float(np.max(np.abs(stress), initial=0.0))
        if self.params.stress_unit.lower() == "gpa":
            value *= GPA_PER_EV_A3
        return value

    
    # 判断应力是否满足 TSstrtol。
    # 固定晶胞 relax_cell=False 时应力不参与收敛。
    def _stress_converged(self, stress: Array | None) -> bool:
        if not self.relax_cell:
            return True
        value = self._max_stress(stress)
        return value is not None and value <= self.params.TSstrtol

    
    # 对一个广义坐标点做真实 PES 评价并计数。
    def _evaluate(self, q: Array) -> Evaluation:
        ev = self.coords.evaluate(q, need_stress=True)
        self.force_evaluations += 1
        if not np.isfinite(ev.energy) or not np.all(np.isfinite(ev.generalized_force)):
            raise FloatingPointError("Calculator returned non-finite energy or force")
        return ev

    
    # 尝试一个新步；若 Calculator 报错则自动将步长减半重试。
    def _safe_trial(self, q: Array, step: Array) -> tuple[Array, Evaluation, int]:
        trial_step = np.asarray(step, dtype=float).ravel().copy()
        last_error: Exception | None = None
        for backtrack in range(self.params.max_backtracks + 1):
            trial = np.asarray(q, dtype=float).ravel() + trial_step
            try:
                ev = self._evaluate(trial)
                return trial, ev, backtrack
            except Exception as exc:  # calculator/domain failures
                last_error = exc
                trial_step *= 0.5
                self.coords.set(q)
        raise RuntimeError("All BP-CBD trial backtracks failed") from last_error

    
    # 把 uncm.arc 端点按最小镜像对齐到当前 input 结构附近。
    def _align_to_guess(self, structure: Atoms) -> Atoms:
        aligned = structure.copy()
        if len(aligned) == 0:
            return aligned
        if np.any(self.atoms.pbc) and np.linalg.det(self.atoms.cell.array) != 0.0:
            delta = aligned.positions - self.atoms.positions
            # 周期体系下用最小镜像位移对齐端点，避免跨晶胞导致反应模式错误。
            mic, _ = find_mic(delta, self.atoms.cell, self.atoms.pbc)
            aligned.set_cell(structure.cell, scale_atoms=False)
            aligned.set_positions(self.atoms.positions + mic)
        return aligned

    
    # 在不永久改变优化器结构的前提下读取另一个 Atoms 的广义坐标。
    def _coordinates_of(self, structure: Atoms) -> Array:
        old_cell = self.atoms.cell.copy()
        old_pos = self.atoms.positions.copy()
        old_q = self.coords.get()
        try:
            self.atoms.set_cell(structure.cell, scale_atoms=False)
            self.atoms.set_positions(structure.positions)
            return self.coords.get()
        finally:
            self.atoms.set_cell(old_cell, scale_atoms=False)
            self.atoms.set_positions(old_pos)
            self.coords.set(old_q)

    
    # 得到对齐后的初态和末态广义坐标。
    def _endpoint_coordinates(self) -> tuple[Array, Array]:
        ini = self._align_to_guess(self.initial)
        fin = self._align_to_guess(self.final)
        return self._coordinates_of(ini), self._coordinates_of(fin)

    
    # 由 input.arc 与 uncm.arc 构造初始反应模式。
    # 优先使用 input-initial，其次 final-input，最后 final-initial。
    def initial_mode(self) -> Array:
        q = self.coords.get()
        # 候选初始模式按可靠性排序：input 相对初态、末态相对 input、末态相对初态。
        # candidates = (q - self._initial_y, self._final_y - q, self._final_y - self._initial_y)
        candidates = (
            self._final_y - self._initial_y,
            q - self._initial_y,
            self._final_y - q,
        )
        for candidate in candidates:
            mode = np.asarray(candidate, dtype=float).ravel().copy()
            if self.params.project_translation_mode and not self.relax_cell and len(self.atoms) > 1:
                shaped = mode.reshape((-1, 3))
                # 可选地去除整体平移分量；v7 默认关闭以更贴近 LASP 输出。
                shaped -= shaped.mean(axis=0)
            if np.linalg.norm(mode) > 1.0e-12:
                return self._orient_mode(self._normalize(mode), q)
        raise ValueError("input.arc and both uncm.arc frames are indistinguishable")

    
    # 只在初始化时把模式符号朝向末态。
    # 搜索开始后不能反复强制朝向末态，否则会破坏 overshoot 后的模式反向。
    def _orient_mode(self, mode: Array, q: Array) -> Array:
        """Orient the *initial* reaction mode toward the supplied final state.

        This must not be used after the search has started: BP-CBD needs to be
        able to reverse the mode after detecting that a Gaussian move crossed
        the saddle into the product-side basin.
        """
        n = self._normalize(mode)
        toward_final = self._final_y - np.asarray(q, dtype=float).ravel()
        if np.linalg.norm(toward_final) > 1.0e-12 and np.dot(n, toward_final) < 0.0:
            n = -n
        return n

    
    # 在相邻 cycle 间连续选择 mode 的正负号，避免符号跳变。
    def _align_mode(self, mode: Array, reference: Array) -> Array:
        """Choose the sign of ``mode`` continuously relative to ``reference``."""
        n = self._normalize(mode)
        ref = self._normalize(reference)
        if float(np.dot(n, ref)) < 0.0:
            n = -n
        return n

    
    # 把当前点投影到 initial→final 方向，用于日志诊断反应进度。
    def _reaction_progress(self, q: Array) -> tuple[float, float]:
        """Projection on the supplied IS->FS vector and distance to FS."""
        point = np.asarray(q, dtype=float).ravel()
        path = self._final_y - self._initial_y
        denom = float(np.dot(path, path))
        # progress≈0 表示接近初态，≈1 表示接近末态；仅用于诊断，不参与优化。
        progress = float(np.dot(point - self._initial_y, path) / denom) if denom > 1.0e-24 else math.nan
        return progress, float(np.linalg.norm(point - self._final_y))

    
    # 写入 JSON-lines 日志、trajectory，并调用可选 callback。
    def _record(self, event: str, q: Array, **data: Any) -> None:
        item: dict[str, Any] = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "event": event,
            **data,
        }
        self.history.append(item)
        with self.log_path.open("a", encoding="utf-8") as fd:
            # 日志采用 JSON Lines，一行一个事件，便于 grep 或脚本后处理。
            fd.write(json.dumps(item, ensure_ascii=False) + "\n")
        image = self.coords.snapshot(q)
        image.info.update({k: v for k, v in data.items() if isinstance(v, (int, float, str, bool))})
        image.info["event"] = event
        self._trajectory.write(image)
        if self.callback is not None:
            self.callback(image.copy(), item.copy())

    
    # 计算 2012 BP-CBD 二次模式偏置的能量、端点力和曲率修正。
    def _mode_bias(
        self, mode: Array, reference: Array | None, bias_a: float, active: bool
    ) -> ModeBiasTerms:
        zeros = np.zeros_like(mode)
        if not active or reference is None or bias_a <= 0.0:
            return ModeBiasTerms(False, 0.0, 0.0, 0.0, zeros, 0.0)
        n = self._normalize(mode)
        nref = self._normalize(reference)
        cosine = float(np.clip(np.dot(n, nref), -1.0, 1.0))
        d = self.params.dimer_distance
        # 二次模式偏置能量；负号使初始模式附近的有效曲率被降低。
        energy = -0.5 * bias_a * d * d * cosine * cosine
        # Internal convention q1=q0-d*n and Nref=-Ninit(paper).
        # 该力只加在 dimer 端点的旋转方程中，不改变中心结构的真实 PES 力。
        image_force = -bias_a * d * cosine * nref
        # 曲率修正项：Crot = Ce - a cos²(theta)。
        curvature_shift = -bias_a * cosine * cosine
        angle = math.degrees(math.acos(cosine))
        return ModeBiasTerms(
            True, cosine, angle, float(energy), image_force, float(curvature_shift)
        )

    
    # 给定中心力、端点力和 mode，计算 dimer 旋转力和曲率。
    def _rotation_components(
        self,
        center_force: Array,
        image_force: Array,
        mode: Array,
        bias_reference: Array | None,
        bias_a: float,
    ) -> tuple[Array, float, float, ModeBiasTerms]:
        n = self._normalize(mode)
        d = self.params.dimer_distance
        # Olsen approximation F2=2F0-F1; real_difference = F1-F2.
        # Olsen 近似：只算一个端点力，用 F2≈2F0-F1 推出 F1-F2。
        real_difference = 2.0 * (image_force - center_force)
        # 有限差分曲率 C = (F1-F2)·N/(2d)，这里使用真实 PES 力差。
        real_curvature = float(np.dot(real_difference, n) / (2.0 * d))
        active = bool(
            self.params.positive_curvature_bias
            and bias_reference is not None
            and bias_a > 0.0
            and real_curvature > self.params.positive_curvature_bias_release
        )
        bias = self._mode_bias(n, bias_reference, bias_a, active)
        # biased rotation 中只把二次偏置加入旋转力差，不加入平移力。
        effective_difference = real_difference + 2.0 * bias.image_force
        effective_curvature = float(np.dot(effective_difference, n) / (2.0 * d))
        expected = real_curvature + bias.curvature_shift
        if not math.isclose(effective_curvature, expected, rel_tol=1.0e-9, abs_tol=1.0e-11):
            raise FloatingPointError("Inconsistent quadratic mode-bias curvature")
        # 旋转力是力差垂直于当前 mode 的部分；平行部分只对应曲率。
        rotation_force = effective_difference - self._parallel(effective_difference, n)
        return rotation_force, real_curvature, effective_curvature, bias

    
    # v7 新增的局部 Davidson/Rayleigh-Ritz 负模式精修。
    # 用于避免无偏 Broyden rotation 从浅负曲率方向滑到正曲率软模。
    def _negative_mode_davidson(
        self,
        center: Array,
        center_ev: Evaluation,
        mode: Array,
        *,
        tolerance: float,
        max_steps: int,
        stage: str,
        cycle: int,
    ) -> RotationResult:
        """Refine a real-PES negative mode with a local Davidson subspace.

        A dimer rotational residual vanishes at *every* Hessian eigenvector.
        Consequently, unconstrained residual minimization can leave a shallow
        negative sector and converge to a nearby positive soft mode.  This is
        exactly the failure seen in the supplied GGNN case: biased rotation
        first reached C < 0, but the subsequent v6 unbiased Broyden stage
        crossed back to C > 0 and eventually triggered Gaussian filling.

        The refinement below still uses only dimer force differences (no full
        Hessian).  It builds a Krylov/Rayleigh-Ritz subspace from one-sided
        Hessian-vector products, targets the lowest eigenpair connected to the
        incoming reaction mode, and therefore preserves the negative sector.
        One new dimer-endpoint force evaluation is required for each added
        subspace vector.
        """
        nref = self._normalize(mode)
        d = self.params.dimer_distance
        max_dim = min(
            int(max_steps) + 1,
            int(self.params.negative_mode_subspace_max),
            center.size,
        )
        basis: list[Array] = []
        h_basis: list[Array] = []
        evaluations = 0

        
        # 函数 orthogonalize。
        def orthogonalize(vector: Array) -> Array | None:
            v = np.asarray(vector, dtype=float).ravel().copy()
            # Two passes are inexpensive and reduce loss of orthogonality for
            # nearly converged residuals.
            for _ in range(2):
                for b in basis:
                    v -= float(np.dot(v, b)) * b
            nv = float(np.linalg.norm(v))
            if nv <= 1.0e-12:
                return None
            return v / nv

        
        # 函数 hessian_vector。
        def hessian_vector(vector: Array) -> Array:
            nonlocal evaluations
            v = self._normalize(vector)
            # Davidson 中每个基向量都通过一个 dimer 端点力差近似 Hessian-vector product。
            endpoint_ev = self._evaluate(center - d * v)
            evaluations += 1
            # F(R0-dv) = F(R0) + d H v + O(d^2), because F=-grad(V).
            # 一侧有限差分：F(R0-dv)-F(R0)≈d H v，因为 F=-∇V 的符号已在公式中统一。
            return (endpoint_ev.generalized_force - center_ev.generalized_force) / d

        first = orthogonalize(nref)
        if first is None:  # defensive; nref is normalized above
            raise ValueError("Cannot initialize negative-mode Davidson subspace")
        basis.append(first)
        h_basis.append(hessian_vector(first))

        best_mode = first.copy()
        best_curvature = float(np.dot(first, h_basis[0]))
        best_force = math.inf
        converged = False

        for iteration in range(1, max_dim + 1):
            bmat = np.column_stack(basis)
            hbmat = np.column_stack(h_basis)
            projected = bmat.T @ hbmat
            projected = 0.5 * (projected + projected.T)
            eigenvalues, eigenvectors = np.linalg.eigh(projected)

            # Prefer a negative Ritz vector that remains connected to the
            # incoming reaction mode.  If none passes the overlap floor, use
            # the lowest Ritz value; the Krylov basis itself was generated
            # from nref, so this remains a local mode search rather than a
            # global Hessian diagonalization.
            candidates: list[tuple[float, int]] = []
            for j, value in enumerate(eigenvalues):
                trial = bmat @ eigenvectors[:, j]
                overlap = abs(float(np.dot(trial, nref)))
                if value < 0.0 and overlap >= self.params.negative_mode_overlap_min:
                    candidates.append((float(value), j))
            chosen = min(candidates)[1] if candidates else int(np.argmin(eigenvalues))

            coeff = eigenvectors[:, chosen]
            ritz = self._normalize(bmat @ coeff)
            if float(np.dot(ritz, nref)) < 0.0:
                ritz = -ritz
                coeff = -coeff
            h_ritz = hbmat @ coeff
            curvature = float(np.dot(ritz, h_ritz))
            residual = h_ritz - curvature * ritz
            rotational_force = 2.0 * d * residual
            measure = self._rotation_measure(rotational_force)
            overlap = abs(float(np.dot(ritz, nref)))

            self._record(
                "negative_mode_davidson",
                center,
                cycle=cycle,
                stage=stage,
                step=iteration,
                subspace_dimension=len(basis),
                curvature_eV_A2=curvature,
                rotation_force=measure,
                rotation_force_metric=self.params.rotation_force_metric,
                overlap_to_input_mode=overlap,
                endpoint_evaluations=evaluations,
            )

            # Retain the most negative mode; for comparable curvature prefer
            # the smaller rotational residual.
            if (
                curvature < best_curvature - 1.0e-12
                or (
                    abs(curvature - best_curvature) <= 1.0e-12
                    and measure < best_force
                )
            ):
                best_mode = ritz.copy()
                best_curvature = curvature
                best_force = measure

            if (
                curvature < -self.params.minimum_negative_curvature
                and measure <= tolerance
            ):
                best_mode = ritz.copy()
                best_curvature = curvature
                best_force = measure
                converged = True
                break

            direction = orthogonalize(residual)
            if direction is None or len(basis) >= max_dim:
                break
            basis.append(direction)
            h_basis.append(hessian_vector(direction))

        # Re-evaluate the selected Ritz vector as a genuine dimer endpoint.
        # The projected H action is linearized from basis-vector finite
        # differences; this final check reports the same real-PES quantities
        # used everywhere else in BP-CBD.
        endpoint_ev = self._evaluate(center - d * best_mode)
        evaluations += 1
        rot, c_real, c_eff, _ = self._rotation_components(
            center_ev.generalized_force,
            endpoint_ev.generalized_force,
            best_mode,
            None,
            0.0,
        )
        exact_measure = self._rotation_measure(rot)
        converged = bool(
            c_real < -self.params.minimum_negative_curvature
            and exact_measure <= tolerance
        )
        self._record(
            "negative_mode_davidson_final",
            center,
            cycle=cycle,
            stage=stage,
            subspace_dimension=len(basis),
            curvature_eV_A2=c_real,
            rotation_force=exact_measure,
            rotation_force_metric=self.params.rotation_force_metric,
            overlap_to_input_mode=abs(float(np.dot(best_mode, nref))),
            endpoint_evaluations=evaluations,
            converged=converged,
        )
        self.coords.set(center)
        return RotationResult(
            best_mode,
            c_real,
            c_eff,
            exact_measure,
            max(0, evaluations - 1),
            converged,
            False,
            0.0,
        )

    
    # 根据 negative_mode_solver 选择无偏真实 PES 模式求解策略。
    def _unbiased_final_rotation(
        self,
        center: Array,
        center_ev: Evaluation,
        mode: Array,
        *,
        tolerance: float,
        max_steps: int,
        stage: str,
        cycle: int,
        known_negative: bool,
    ) -> RotationResult:
        """Choose the configured real-PES final-mode solver."""
        strategy = self.params.negative_mode_solver
        # 只有已知进入负曲率区域时才默认启用 Davidson，以免正曲率盆地中错误寻找无关软模。
        if strategy == "davidson" and known_negative:
            return self._negative_mode_davidson(
                center,
                center_ev,
                mode,
                tolerance=tolerance,
                max_steps=max_steps,
                stage=stage,
                cycle=cycle,
            )

        broyden = self._rotate_stage(
            center,
            center_ev,
            mode,
            tolerance=tolerance,
            max_steps=max_steps,
            stage=stage,
            cycle=cycle,
        )
        if (
            strategy == "fallback"
            and known_negative
            and (
                broyden.real_curvature
                >= -self.params.minimum_negative_curvature
                or not broyden.converged
            )
        ):
            self._record(
                "negative_mode_broyden_fallback",
                center,
                cycle=cycle,
                stage=stage,
                broyden_curvature_eV_A2=broyden.real_curvature,
                broyden_rotation_force=broyden.rotation_force_norm,
            )
            return self._negative_mode_davidson(
                center,
                center_ev,
                mode,
                tolerance=tolerance,
                max_steps=max_steps,
                stage=f"{stage}_davidson_fallback",
                cycle=cycle,
            )
        return broyden

    
    # 执行一个 dimer rotation 阶段。
    # 可用于 pre_unbiased、biased、unbiased_verify、mode_check 等不同 stage。
    def _rotate_stage(
        self,
        center: Array,
        center_ev: Evaluation,
        mode: Array,
        *,
        tolerance: float,
        max_steps: int,
        stage: str,
        cycle: int,
        bias_reference: Array | None = None,
        bias_a: float | None = 0.0,
    ) -> RotationResult:
        n = self._normalize(mode)
        d = self.params.dimer_distance
        # 每个 rotation/translation 阶段都新建 Broyden 对象，避免跨阶段历史污染。
        solver = ModifiedBroyden(
            alpha=self.params.fact,
            max_history=self.params.broyden_history,
            regularization=self.params.broyden_regularization,
        )
        # dimer 端点放在中心沿 -N 方向 dimer_distance 处；另一端由 Olsen 近似代替。
        image = center - d * n
        image_ev = self._evaluate(image)

        # The 2012 BP-CBD paper defines ``a`` from Ce at the *first
        # evaluation of the biased-rotation stage*.  Do not infer it from the
        # preceding loose pre-rotation result: for a noisy/stateful Calculator
        # those two evaluations need not be bitwise identical.  First evaluate
        # the real PES with no quadratic bias, then freeze a for the whole
        # biased stage.
        _, first_real_curvature, _, _ = self._rotation_components(
            center_ev.generalized_force,
            image_ev.generalized_force,
            n,
            None,
            0.0,
        )
        bias_initial_real_curvature = 0.0
        if bias_reference is not None and bias_a is None:
            bias_initial_real_curvature = first_real_curvature
            if first_real_curvature > self.params.positive_curvature_bias_release:
                # Exact default requested by the paper/user: a = Ce(first).
                # The factor/margin remain optional ASE controls; with their
                # defaults (1, 0) the equality is exact.  The max enforces the
                # paper's lower bound a >= Ce even for non-default settings.
                # 按 2012 思想，首次 biased rotation 的 a 由第一步真实曲率 Ce 决定。
                bias_a = max(
                    self.params.positive_curvature_bias_factor * first_real_curvature,
                    first_real_curvature + self.params.positive_curvature_bias_margin,
                )
            else:
                bias_a = 0.0
        elif bias_a is None:
            bias_a = 0.0
        bias_a = float(bias_a)

        rot_force, c_real, c_eff, bias = self._rotation_components(
            center_ev.generalized_force,
            image_ev.generalized_force,
            n,
            bias_reference,
            bias_a,
        )

        if bias_reference is not None:
            self._record(
                "quadratic_bias_initialized",
                center,
                cycle=cycle,
                stage=stage,
                first_real_curvature_eV_A2=first_real_curvature,
                bias_a_eV_A2=bias_a,
                first_effective_curvature_eV_A2=c_eff,
                cosine_to_Ninit=bias.cosine,
                identity_residual_eV_A2=(
                    c_eff - (c_real - bias_a * bias.cosine * bias.cosine)
                ),
                exact_a_equals_Ce=math.isclose(
                    bias_a,
                    first_real_curvature,
                    rel_tol=1.0e-12,
                    abs_tol=1.0e-12,
                ),
            )

        # rotation 优化把 rot_force 视作需要消除的梯度，残差取负后交给 Broyden。
        residual = -rot_force
        previous_image = image.copy()
        previous_residual = residual.copy()
        previous_bias_state = bias.active
        bias_released = False

        # RotMaxStep counts rotation *updates*.  The initial force/curvature
        # evaluation is printed as step 1, so LASP can print up to
        # RotMaxStep + 1 evaluations (e.g. 19 for RotMaxStep=18).
        # 多循环一次是为了记录“初始评价 + max_steps 次旋转更新”后的最后评价。
        for index in range(1, max_steps + 2):
            rotation_measure = self._rotation_measure(rot_force)
            rotation_norm = self._norm(rot_force)
            rotation_rms = self._rms(rot_force)
            rotation_max = float(np.max(np.abs(rot_force), initial=0.0))
            self._record(
                "rotation",
                center,
                cycle=cycle,
                stage=stage,
                step=index,
                rotation_force=rotation_measure,
                rotation_force_metric=self.params.rotation_force_metric,
                rotation_force_norm=rotation_norm,
                rotation_force_rms=rotation_rms,
                rotation_force_max_component=rotation_max,
                tolerance=tolerance,
                real_curvature_eV_A2=c_real,
                effective_curvature_eV_A2=c_eff,
                biased=bias.active,
                bias_a_eV_A2=bias_a,
                bias_angle_deg=bias.angle_deg,
                bias_energy_eV=bias.energy,
            )
            # In the biased stage, LASP switches immediately to an explicit
            # unbiased rotation as soon as the real curvature becomes negative
            # (or reaches the configured release threshold), even when the
            # rotational force has not yet met Rotftol.
            if (
                bias_reference is not None
                and bias_a > 0.0
                and not bias.active
            ):
                self.coords.set(center)
                return RotationResult(
                    n,
                    c_real,
                    c_eff,
                    rotation_measure,
                    index - 1,
                    rotation_measure <= tolerance,
                    True,
                    bias_a,
                    bias.angle_deg,
                    bias.energy,
                    bias.curvature_shift,
                    True,
                    bias_initial_real_curvature,
                )

            # 旋转收敛只说明当前 mode 是 Hessian 本征方向；是否为 TS 还要看真实曲率是否为负。
            if rotation_measure <= tolerance:
                self.coords.set(center)
                return RotationResult(
                    n,
                    c_real,
                    c_eff,
                    rotation_measure,
                    index - 1,
                    True,
                    bias_reference is not None and bias_a > 0.0,
                    bias_a,
                    bias.angle_deg,
                    bias.energy,
                    bias.curvature_shift,
                    bias_released,
                    bias_initial_real_curvature,
                )

            # The last iteration is an evaluation only; all allowed rotation
            # updates have already been used.
            if index == max_steps + 1:
                break

            if self.params.rot_sd:
                displacement = self.params.rot_sd_stepsize * rot_force
            else:
                displacement = solver.step_from_residual(residual)
            # dimer rotation 只允许端点在球面切向移动，去掉沿 mode 的径向分量。
            displacement -= self._parallel(displacement, n)
            raw_displacement_norm = float(np.linalg.norm(displacement))
            rotation_step_capped = False
            if self.params.max_rotation_angle_deg is not None:
                tangent_limit = d * math.tan(
                    math.radians(self.params.max_rotation_angle_deg)
                )
                if raw_displacement_norm > tangent_limit:
                    displacement *= tangent_limit / raw_displacement_norm
                    rotation_step_capped = True

            # Shang & Liu (2010), eq. 12: first apply the full Broyden
            # displacement to the endpoint R1, then project the endpoint back
            # onto the sphere of radius d around R0.  An unconditional 25°
            # cap used in v5 reduced the first supplied-case rotation by about
            # a factor of eight and prevented the mode from entering the
            # negative-curvature sector found by LASP.
            # 先把 Broyden 位移作用在 dimer 端点上。
            candidate = image + displacement
            candidate_direction = center - candidate
            if np.linalg.norm(candidate_direction) <= 1.0e-14:
                candidate_direction = n.copy()
            # 再把端点投影回以中心为球心、半径为 d 的 dimer 球面。
            new_n = self._normalize(candidate_direction)
            if np.dot(new_n, n) < 0.0:
                new_n = -new_n
            applied_rotation_angle_deg = math.degrees(
                math.acos(float(np.clip(np.dot(new_n, n), -1.0, 1.0)))
            )
            self._record(
                "rotation_update",
                center,
                cycle=cycle,
                stage=stage,
                step=index,
                raw_endpoint_displacement_A=raw_displacement_norm,
                applied_rotation_angle_deg=applied_rotation_angle_deg,
                rotation_step_capped=rotation_step_capped,
                configured_angle_cap_deg=(
                    -1.0
                    if self.params.max_rotation_angle_deg is None
                    else self.params.max_rotation_angle_deg
                ),
            )
            new_image = center - d * new_n
            new_image_ev = self._evaluate(new_image)
            new_rot, new_real, new_eff, new_bias = self._rotation_components(
                center_ev.generalized_force,
                new_image_ev.generalized_force,
                new_n,
                bias_reference,
                bias_a,
            )
            new_residual = -new_rot
            if not self.params.rot_sd:
                if new_bias.active != previous_bias_state:
                    solver.reset()
                    bias_released = bias_released or (previous_bias_state and not new_bias.active)
                else:
                    # 用端点位移变化和旋转残差变化更新 Broyden 历史。
                    solver.update(new_image - previous_image, new_residual - previous_residual)

            previous_image = new_image.copy()
            previous_residual = new_residual.copy()
            previous_bias_state = new_bias.active
            image = new_image
            image_ev = new_image_ev
            n = new_n
            rot_force = new_rot
            residual = new_residual
            c_real = new_real
            c_eff = new_eff
            bias = new_bias

        self.coords.set(center)
        return RotationResult(
            n,
            c_real,
            c_eff,
            self._rotation_measure(rot_force),
            max_steps,
            False,
            bias_reference is not None and bias_a > 0.0,
            bias_a,
            bias.angle_deg,
            bias.energy,
            bias.curvature_shift,
            bias_released,
            bias_initial_real_curvature,
        )

    
    # 组织完整 rotation 流程：预旋转 → 必要时二次偏置旋转 → 无偏验证。
    def _rotation_process(
        self, center: Array, center_ev: Evaluation, mode: Array, cycle: int
    ) -> tuple[RotationResult, RotationResult, RotationResult | None]:
        # 第一阶段是宽松阈值的无偏预旋转，用于判断是否在正曲率盆地。
        pre = self._rotate_stage(
            center,
            center_ev,
            mode,
            tolerance=self.params.Rotftol_preRot,
            max_steps=self.params.RotMaxStep_preRot,
            stage="pre_unbiased",
            cycle=cycle,
        )
        mode = pre.mode
        biased: RotationResult | None = None
        if pre.real_curvature > 0.0 and self.params.positive_curvature_bias:
            reference = mode.copy()
            # 第二阶段是二次函数偏置旋转，用来保留用户给定反应方向。
            biased = self._rotate_stage(
                center,
                center_ev,
                mode,
                tolerance=self.params.Rotftol,
                max_steps=self.params.RotMaxStep,
                stage="biased",
                cycle=cycle,
                bias_reference=reference,
                # ``None`` means: evaluate Ce at biased-rotation step 1 and
                # initialize/freeze a from that actual value.
                bias_a=None,
            )
            mode = biased.mode
            # 2012 workflow:
            #   * if the biased rotation reaches negative real curvature,
            #     remove the quadratic bias and verify on the real PES;
            #   * if the biased rotation exhausts RotMaxStep, LASP also falls
            #     back to an unbiased verification (as in the supplied trace);
            #   * if it genuinely converges while Ce remains positive, retain
            #     the biased mode for the Gaussian basin-filling translation.
            # v5 unconditionally performed an unbiased rotation here, which
            # could rotate the reaction-guided mode into an unrelated soft mode
            # before every Gaussian move.
            needs_unbiased_verify = (
                (not biased.used_bias)
                or biased.real_curvature
                <= self.params.positive_curvature_bias_release
                or (not biased.converged)
            )
            if needs_unbiased_verify:
                if biased.used_bias:
                    final = self._unbiased_final_rotation(
                        center,
                        center_ev,
                        mode,
                        tolerance=self.params.Rotftol,
                        max_steps=self.params.RotMaxStep,
                        stage="unbiased_verify",
                        cycle=cycle,
                        known_negative=(
                            biased.real_curvature
                            < -self.params.minimum_negative_curvature
                        ),
                    )
                else:
                    # The first biased-stage evaluation already found Ce <= 0
                    # (possible with noisy/stateful calculators).  It was
                    # already unbiased and is itself the verification result.
                    final = biased
            else:
                final = biased
        else:
            final = self._unbiased_final_rotation(
                center,
                center_ev,
                mode,
                tolerance=self.params.Rotftol,
                max_steps=self.params.RotMaxStep,
                stage="unbiased",
                cycle=cycle,
                known_negative=(
                    pre.real_curvature
                    < -self.params.minimum_negative_curvature
                ),
            )
        return final, pre, biased

    
    # 根据平行力大小选择负曲率平移中的阻尼系数 lambda。
    def _lambda(self, fparallel: Array) -> float:
        magnitude = (
            self._rms(fparallel)
            if self.params.lambda_force_rms
            else self._norm(fparallel)
        )
        if magnitude >= 2.0:
            return 0.10
        if magnitude >= 1.0:
            return 0.25
        if magnitude >= 0.5:
            return 0.50
        return 1.0

    
    # 把真实力分解为平行/垂直分量，并构造 dimer 平移力。
    def _translation_force(
        self, force: Array, mode: Array, curvature: float, lam: float
    ) -> tuple[Array, Array, Array]:
        # 平行力沿反应模式方向；负曲率区需要反向/阻尼它以爬向鞍点。
        fparallel = self._parallel(force, mode)
        # 垂直力对应鞍点超平面上的常规最小化方向。
        fperp = force - fparallel
        if curvature < 0.0:
            # 负曲率区平移力：垂直方向下降，平行方向按 lambda 反向爬坡。
            ftrans = fperp - lam * fparallel
        else:
            # 2010 eq. (16), retained for diagnostics/fallback.
            if self._norm(fperp) < 2.0:
                ftrans = 0.5 * fperp - fparallel
            else:
                ftrans = fperp - 0.5 * fparallel
        return ftrans, fparallel, fperp

    
    # 分别限制沿 mode 和垂直 mode 的单步大小。
    def _limit_translation_step(self, step: Array, mode: Array) -> tuple[Array, float, float]:
        n = self._normalize(mode)
        raw = np.asarray(step, dtype=float).ravel()
        # 把试探步分解为沿 mode 的标量位移和垂直位移。
        parallel_scalar = float(np.dot(raw, n))
        # PerNdist limits one micro-step along the current mode.  maxdist is
        # a separate cumulative displacement limit for the whole translation
        # block/cycle (as shown by LASP's "CBD break reaction-direction dist").
        parallel_limit = self.params.PerNdist
        # PerNdist 限制单个微步沿反应模式的位移。
        parallel_scalar = float(np.clip(parallel_scalar, -parallel_limit, parallel_limit))
        perpendicular = raw - float(np.dot(raw, n)) * n
        perp_norm = float(np.linalg.norm(perpendicular))
        if perp_norm > self.params.PerVdist:
            perpendicular *= self.params.PerVdist / perp_norm
        limited = parallel_scalar * n + perpendicular
        limited = self.coords.limit_atom_step(limited, self.params.max_atom_step_safety)
        limited = self.coords.limit_cell_step(limited, self.params.max_cell_strain_step)
        return limited, abs(parallel_scalar), min(perp_norm, self.params.PerVdist)

    
    # 在负曲率区域执行 constrained-Broyden 多步平移，尝试收敛 TS 力。
    def _negative_translation(
        self,
        center: Array,
        center_ev: Evaluation,
        mode: Array,
        curvature: float,
        cycle: int,
    ) -> TranslationResult:
        q = center.copy()
        ev = center_ev
        n = self._normalize(mode)
        initial_parallel = self._parallel(ev.generalized_force, n)
        lam = self._lambda(initial_parallel)
        # 每个 rotation/translation 阶段都新建 Broyden 对象，避免跨阶段历史污染。
        solver = ModifiedBroyden(
            alpha=self.coords.scale_vector(self.params.fact, self.params.cellfact),
            max_history=self.params.broyden_history,
            regularization=self.params.broyden_regularization,
        )
        previous_parallel_measure: float | None = None
        current_ftrans, current_parallel, current_perp = self._translation_force(
            ev.generalized_force, n, curvature, lam
        )
        current_residual = -current_ftrans

        # LASP's trace shows maxstep+1 evaluated points for a maxstep block.
        # Point 1 is the input center.  After maxstep updates, the last point is
        # tested for convergence; when it is not converged LASP restarts the
        # next CBD cycle from the preceding (printed maxstep-th) point.
        rollback_q = q.copy()
        rollback_ev = ev

        for evaluation_index in range(1, self.params.maxstep + 2):
            max_force = self._max_force_component(ev.atomic_forces)
            max_stress = self._max_stress(ev.stress)
            p_norm = self._norm(current_parallel)
            v_norm = self._norm(current_perp)
            p_rms = self._rms(current_parallel)
            v_rms = self._rms(current_perp)
            self._record(
                "negative_translation",
                q,
                cycle=cycle,
                step=evaluation_index,
                energy_eV=ev.energy,
                max_force_eV_A=max_force,
                max_stress=max_stress if max_stress is not None else -1.0,
                stress_unit=self.params.stress_unit,
                curvature_eV_A2=curvature,
                lambda_value=lam,
                parallel_force_norm=p_norm,
                perpendicular_force_norm=v_norm,
                parallel_force_rms=p_rms,
                perpendicular_force_rms=v_rms,
                translation_force_norm=self._norm(current_ftrans),
            )
            if max_force <= self.params.TSftol and self._stress_converged(ev.stress):
                return TranslationResult(
                    q, ev, True, evaluation_index - 1, "force/stress converged"
                )

            if evaluation_index == self.params.maxstep + 1:
                if self.params.rollback_last_unconverged_translation:
                    self._record(
                        "negative_translation_final_trial_rollback",
                        rollback_q,
                        cycle=cycle,
                        evaluated_trial_energy_eV=ev.energy,
                        evaluated_trial_max_force_eV_A=max_force,
                        restart_energy_eV=rollback_ev.energy,
                    )
                    return TranslationResult(
                        rollback_q,
                        rollback_ev,
                        False,
                        self.params.maxstep,
                        "maxstep reached; final unconverged trial rolled back",
                    )
                return TranslationResult(
                    q, ev, False, self.params.maxstep, "maxstep reached"
                )

            step = solver.step_from_residual(current_residual)
            step, p_step, v_step = self._limit_translation_step(step, n)
            if np.linalg.norm(step) <= 1.0e-14:
                return TranslationResult(
                    q, ev, False, evaluation_index - 1, "vanishing Broyden step"
                )

            old_q = q.copy()
            old_ev = ev
            new_q, new_ev, backtracks = self._safe_trial(q, step)
            new_ftrans, new_parallel, new_perp = self._translation_force(
                new_ev.generalized_force, n, curvature, lam
            )
            new_residual = -new_ftrans
            positive_secant = solver.update(
                new_q - q, new_residual - current_residual
            )

            new_parallel_measure = self._norm(new_parallel)
            # turning = (
            #     previous_parallel_measure is not None
            #     and new_parallel_measure > previous_parallel_measure
            # )
            turning = (new_parallel_measure > p_norm)
            reaction_direction_distance = abs(
                float(np.dot(new_q - center, n))
            )
            distance_limit_reached = (
                reaction_direction_distance >= self.params.maxdist - 1.0e-12
            )
            self._record(
                "negative_translation_accept",
                new_q,
                cycle=cycle,
                step=evaluation_index,
                parallel_step_A=p_step,
                perpendicular_step_A=v_step,
                reaction_direction_distance_A=reaction_direction_distance,
                reaction_direction_limit_A=self.params.maxdist,
                distance_limit_reached=distance_limit_reached,
                backtracks=backtracks,
                positive_secant=positive_secant,
                turning_detected=turning,
            )

            if distance_limit_reached:
                self._record(
                    "negative_translation_distance_limit",
                    new_q,
                    cycle=cycle,
                    step=evaluation_index,
                    reaction_direction_distance_A=reaction_direction_distance,
                    reaction_direction_limit_A=self.params.maxdist,
                )
                return TranslationResult(
                    new_q,
                    new_ev,
                    False,
                    evaluation_index,
                    "reaction-direction distance limit reached",
                )

            # If the newly evaluated point becomes the final, unconverged
            # maxstep+1 trial, LASP restarts from old_q/old_ev next cycle.
            rollback_q, rollback_ev = old_q, old_ev
            q, ev = new_q, new_ev
            current_ftrans, current_parallel, current_perp = (
                new_ftrans,
                new_parallel,
                new_perp,
            )
            current_residual = new_residual

            if self.params.break_on_nonpositive_secant and not positive_secant:
                return TranslationResult(
                    q, ev, False, evaluation_index, "non-positive Broyden secant"
                )
            # if self.params.translation_turning_stop and turning:
            #     return TranslationResult(
            #         q, ev, False, evaluation_index, "parallel-force turning criterion"
            #     )
            previous_parallel_measure = new_parallel_measure

        raise AssertionError("unreachable negative-translation loop exit")

    
    # 累加所有 Gaussian 偏置的能量和力。
    def _gaussian_sum(self, q: Array) -> tuple[float, Array]:
        energy = 0.0
        force = np.zeros_like(np.asarray(q, dtype=float).ravel())
        for gaussian in self.gaussians:
            e, f = gaussian.evaluate(q)
            energy += e
            force += f
        return float(energy), force

    
    # 按 2012 basin-filling 思路添加一个 Gaussian 偏置，或检测是否已经越过鞍点。
    def _add_gaussian(
        self, center: Array, mode: Array, cycle: int
    ) -> tuple[Array, Evaluation, str]:
        """Add one 1-D Gaussian after the paper's force-reversal precheck.

        The returned status is ``"added"``, ``"real-force reversal"``, or
        ``"gaussian limit"``.  A Gaussian-limit condition is therefore a
        normal search outcome and never raises an exception.
        """
        # Gaussian 上限是安全保护；到达上限前先做真实 PES mode check。
        if len(self.gaussians) >= self.params.max_gaussians:
            center_ev = self._evaluate(center)
            self._record(
                "gaussian_limit_internal",
                center,
                cycle=cycle,
                gaussian_count=len(self.gaussians),
            )
            return center.copy(), center_ev, "gaussian limit"

        # Preserve the sign selected by the search.  Re-orienting toward the
        # supplied final structure here would undo the required mode reversal
        # after a TS overshoot.
        n = self._normalize(mode)
        width = 0.1000 if self.params.gaussian_width is None else self.params.gaussian_width
        displaced = center + width * n
        displaced_ev = self._evaluate(displaced)
        # Freal·N > 0 表示已越过势垒顶附近，应停止 Gaussian 并做无偏 mode check。
        real_projection = float(np.dot(displaced_ev.generalized_force, n))
        progress, distance_to_final = self._reaction_progress(displaced)

        if self.params.stop_gaussian_on_real_force_reversal and real_projection > 0.0:
            self._record(
                "gaussian_force_reversal_precheck",
                displaced,
                cycle=cycle,
                width_A=width,
                real_force_projection=real_projection,
                reaction_progress=progress,
                distance_to_final=distance_to_final,
                gaussian_count=len(self.gaussians),
            )
            return displaced, displaced_ev, "real-force reversal"

        old_energy, old_force = self._gaussian_sum(displaced)
        projected = float(np.dot(displaced_ev.generalized_force + old_force, n))
        # 根据目标偏置力反推 Gaussian 高度，使新偏置能继续把体系推出当前 basin。
        needed = self.params.gaussian_target_force - projected
        # 在 s=width 处 Gaussian 力大小含 exp(-1/2)/width，因此高度乘 exp(1/2)*width。
        height = needed * width * math.exp(0.5)
        height = float(np.clip(height, self.params.gaussian_min_height, self.params.gaussian_max_height))
        gaussian = GaussianBias(center.copy(), n.copy(), float(width), height)
        self.gaussians.append(gaussian)
        self._record(
            "gaussian_added",
            displaced,
            cycle=cycle,
            gaussian_index=len(self.gaussians),
            width_A=width,
            height_eV=height,
            real_force_projection=real_projection,
            projected_real_plus_old_bias_force=projected,
            target_force=self.params.gaussian_target_force,
            old_bias_energy_eV=old_energy,
            reaction_progress=progress,
            distance_to_final=distance_to_final,
        )
        return displaced, displaced_ev, "added"

    
    # 在添加 Gaussian 后，在修正势能面上局部松弛到新的 basin 点。
    def _gaussian_relax(
        self, q: Array, ev: Evaluation, mode: Array, cycle: int
    ) -> TranslationResult:
        n = self._normalize(mode)
        # 每个 rotation/translation 阶段都新建 Broyden 对象，避免跨阶段历史污染。
        solver = ModifiedBroyden(
            alpha=self.coords.scale_vector(self.params.fact, self.params.cellfact),
            max_history=self.params.broyden_history,
            regularization=self.params.broyden_regularization,
        )
        bias_energy, bias_force = self._gaussian_sum(q)
        # Gaussian relax 在 Vreal + ΣVgauss 上最小化，所以使用真实力加偏置力。
        modified_force = ev.generalized_force + bias_force
        residual = -modified_force

        for index in range(1, self.params.gaussian_relax_maxstep + 1):
            shaped = modified_force.reshape(self.coords.shape)
            # print(shaped)
            # print(np.linalg.norm(shaped[: self.coords.natoms], axis=-1))

            modified_atomic_max = float(
                # np.max(np.abs(shaped[: self.coords.natoms]), initial=0.0)
                np.max(np.linalg.norm(shaped[: self.coords.natoms], axis=-1), initial=0.0)
            )
            real_projection = float(np.dot(ev.generalized_force, n))
            progress, distance_to_final = self._reaction_progress(q)
            self._record(
                "gaussian_relax",
                q,
                cycle=cycle,
                step=index,
                real_energy_eV=ev.energy,
                bias_energy_eV=bias_energy,
                modified_energy_eV=ev.energy + bias_energy,
                modified_atomic_fmax_eV_A=modified_atomic_max,
                real_force_projection=real_projection,
                gaussian_count=len(self.gaussians),
                reaction_progress=progress,
                distance_to_final=distance_to_final,
            )
            # The overshoot check has priority over the local-minimum check.
            # Otherwise a product-side point with a small modified force could
            # be misclassified as an ordinary basin minimum.
            if (
                self.params.stop_gaussian_on_real_force_reversal
                and real_projection > 0.0
            ):
                return TranslationResult(q, ev, False, index - 1, "real-force reversal")
            # 修正 PES 上力足够小时，认为到达下一个 basin 局部最小点。
            if modified_atomic_max <= self.params.gaussian_relax_fmax:
                return TranslationResult(q, ev, False, index - 1, "modified-PES local minimum")

            step = solver.step_from_residual(residual)
            # Gaussian 修正 PES 上的局部松弛也限制步长，避免一次越过 basin。
            gaussian_step_cap = (
                0.1000 if self.params.gaussian_width is None else self.params.gaussian_width
            )
            if self.params.max_atom_step_safety is not None:
                gaussian_step_cap = min(
                    gaussian_step_cap, self.params.max_atom_step_safety
                )
            step = self.coords.limit_atom_step(step, gaussian_step_cap)
            step = self.coords.limit_cell_step(step, self.params.max_cell_strain_step)
            if np.linalg.norm(step) <= 1.0e-14:
                return TranslationResult(q, ev, False, index - 1, "vanishing Gaussian-relax step")
            new_q, new_ev, backtracks = self._safe_trial(q, step)
            new_bias_energy, new_bias_force = self._gaussian_sum(new_q)
            new_modified_force = new_ev.generalized_force + new_bias_force
            new_residual = -new_modified_force
            positive = solver.update(new_q - q, new_residual - residual)
            self._record(
                "gaussian_relax_accept",
                new_q,
                cycle=cycle,
                step=index,
                backtracks=backtracks,
                positive_secant=positive,
            )
            q, ev = new_q, new_ev
            bias_energy, bias_force = new_bias_energy, new_bias_force
            modified_force = new_modified_force
            residual = new_residual

        return TranslationResult(q, ev, False, self.params.gaussian_relax_maxstep, "Gaussian relax maxstep")

    
    # 正曲率区域的 basin-filling 移动：添加 Gaussian 并在修正 PES 上松弛。
    def _positive_basin_move(
        self, center: Array, center_ev: Evaluation, mode: Array, cycle: int
    ) -> TranslationResult:
        displaced, displaced_ev, status = self._add_gaussian(center, mode, cycle)
        if status != "added":
            return TranslationResult(displaced, displaced_ev, False, 0, status)
        return self._gaussian_relax(displaced, displaced_ev, mode, cycle)

    
    # 对当前位置做一次无偏真实 PES mode check。
    def _mode_check(
        self, center: Array, center_ev: Evaluation, mode: Array, cycle: int
    ) -> RotationResult:
        n = self._normalize(mode)
        # mode check 只需要中心点和一个 dimer 端点即可估计当前 mode 曲率。
        endpoint_ev = self._evaluate(center - self.params.dimer_distance * n)
        _, c0, _, _ = self._rotation_components(
            center_ev.generalized_force,
            endpoint_ev.generalized_force,
            n,
            None,
            0.0,
        )
        self._record(
            "mode_check_initial_curvature",
            center,
            cycle=cycle,
            curvature_eV_A2=c0,
        )
        return self._unbiased_final_rotation(
            center,
            center_ev,
            n,
            tolerance=self.params.Rotftol,
            max_steps=self.params.RotMaxStep,
            stage="mode_check",
            cycle=cycle,
            known_negative=(c0 < -self.params.minimum_negative_curvature),
        )

    
    # 执行完整 BP-CBD 外层循环。
    # 每个 cycle 先 rotation；若曲率为负则 translation；若仍为正则 Gaussian basin filling。
    def run(self, mode: Array | None = None) -> BPCBDResult:
        q = self.coords.get()
        # 首次运行用 input/uncm 构造模式；重复运行则沿用上次结果模式。
        current_mode = self.initial_mode() if mode is None else self._orient_mode(mode, q)
        ev = self._evaluate(q)
        progress, distance_to_final = self._reaction_progress(q)
        self._record(
            "start",
            q,
            algorithm_version="v7-negative-mode-davidson",
            energy_eV=ev.energy,
            max_force_eV_A=self._max_force_component(ev.atomic_forces),
            reaction_progress=progress,
            distance_to_final=distance_to_final,
        )
        last_curvature = math.nan

        
        # 函数 attempt_negative_translation。
        def attempt_negative_translation(cycle: int) -> BPCBDResult | None:
            nonlocal q, ev, current_mode, last_curvature
            translation = self._negative_translation(
                q, ev, current_mode, last_curvature, cycle
            )
            q, ev = translation.q, translation.evaluation
            self._record(
                "negative_translation_summary",
                q,
                cycle=cycle,
                steps=translation.steps,
                reason=translation.reason,
                converged=translation.converged,
            )
            if not translation.converged:
                return None

            accepted = True
            if self.params.final_mode_double_check:
                check = self._mode_check(q, ev, current_mode, cycle)
                current_mode = self._align_mode(check.mode, current_mode)
                last_curvature = check.real_curvature
            #    accepted = last_curvature < -self.params.minimum_negative_curvature
                accepted = (
                    check.converged
                    and check.rotation_force_norm <= self.params.Rotftol
                    and check.real_curvature < -self.params.minimum_negative_curvature
                )
                # if self.params.mode_check_require_tolerance:
                #     accepted = accepted and check.rotation_force_norm <= self.params.Rotftol
                self._record(
                    "mode_check_summary",
                    q,
                    cycle=cycle,
                    curvature_eV_A2=last_curvature,
                    rotation_force=check.rotation_force_norm,
                    rotation_force_metric=self.params.rotation_force_metric,
                    accepted=accepted,
                )
            if accepted:
                return self._finalize(
                    True,
                    q,
                    ev,
                    current_mode,
                    last_curvature,
                    cycle,
                    "Transition state located",
                )
            return None

        try:
            for cycle in range(1, self.params.maxcycle + 1):
                self.coords.set(q)
                # Re-evaluate the center because the preceding operation may have
                # left the calculator cache at a dimer endpoint.
                ev = self._evaluate(q)
                reference_mode = current_mode.copy()
                final_rot, pre_rot, biased_rot = self._rotation_process(
                    q, ev, current_mode, cycle
                )
                current_mode = self._align_mode(final_rot.mode, reference_mode)
                last_curvature = final_rot.real_curvature
                progress, distance_to_final = self._reaction_progress(q)
                self._record(
                    "rotation_summary",
                    q,
                    cycle=cycle,
                    pre_curvature_eV_A2=pre_rot.real_curvature,
                    final_curvature_eV_A2=last_curvature,
                    final_rotation_force=final_rot.rotation_force_norm,
                    rotation_force_metric=self.params.rotation_force_metric,
                    used_biased_stage=(
                        biased_rot is not None and biased_rot.used_bias
                    ),
                    bias_a_eV_A2=(
                        0.0 if biased_rot is None else biased_rot.bias_a
                    ),
                    bias_initial_real_curvature_eV_A2=(
                        0.0
                        if biased_rot is None
                        else biased_rot.bias_initial_real_curvature
                    ),
                    reaction_progress=progress,
                    distance_to_final=distance_to_final,
                )

                # 真实曲率为负时进入 TS 搜索平移；否则仍按正曲率 basin 处理。
                if last_curvature < -self.params.minimum_negative_curvature:
                    result = attempt_negative_translation(cycle)
                    if result is not None:
                        return result
                    continue

                # The paper commonly needs about 5--7 Gaussian functions;
                # the implementation default is capped at 10.  Before giving up,
                # perform one real-PES mode check because the most recent biased
                # minimum may already lie in a negative-curvature region.
                # Gaussian 上限是安全保护；到达上限前先做真实 PES mode check。
                if len(self.gaussians) >= self.params.max_gaussians:
                    check = self._mode_check(q, ev, current_mode, cycle)
                    current_mode = self._align_mode(check.mode, current_mode)
                    last_curvature = check.real_curvature
                    self._record(
                        "gaussian_limit_mode_check",
                        q,
                        cycle=cycle,
                        gaussian_count=len(self.gaussians),
                        curvature_eV_A2=last_curvature,
                        rotation_force=check.rotation_force_norm,
                        rotation_force_metric=self.params.rotation_force_metric,
                    )
                    # 真实曲率为负时进入 TS 搜索平移；否则仍按正曲率 basin 处理。
                    if last_curvature < -self.params.minimum_negative_curvature:
                        result = attempt_negative_translation(cycle)
                        if result is not None:
                            return result
                        continue
                    return self._finalize(
                        False,
                        q,
                        ev,
                        current_mode,
                        last_curvature,
                        cycle,
                        f"Gaussian limit reached ({self.params.max_gaussians}) and the final real-PES mode check remained positive",
                    )

                move = self._positive_basin_move(q, ev, current_mode, cycle)
                q, ev = move.q, move.evaluation
                self._record(
                    "positive_basin_move_summary",
                    q,
                    cycle=cycle,
                    steps=move.steps,
                    reason=move.reason,
                    gaussian_count=len(self.gaussians),
                )

                if move.reason == "gaussian limit":
                    return self._finalize(
                        False, q, ev, current_mode, last_curvature, cycle,
                        "Gaussian limit reached before a verified negative-curvature region",
                    )
                if move.reason != "real-force reversal":
                    continue

                # Shang & Liu (2012): after Freal.N > 0, immediately verify
                # the real curvature without bias.  If it is not negative,
                # reverse N and climb again from the product-side basin.
                check = self._mode_check(q, ev, current_mode, cycle)
                current_mode = self._align_mode(check.mode, current_mode)
                last_curvature = check.real_curvature
                self._record(
                    "overshoot_mode_check",
                    q,
                    cycle=cycle,
                    curvature_eV_A2=last_curvature,
                    rotation_force=check.rotation_force_norm,
                    rotation_force_metric=self.params.rotation_force_metric,
                )
                # 真实曲率为负时进入 TS 搜索平移；否则仍按正曲率 basin 处理。
                if last_curvature < -self.params.minimum_negative_curvature:
                    result = attempt_negative_translation(cycle)
                    if result is not None:
                        return result
                    continue

                # 若 Gaussian overshoot 后仍不是负曲率，则反向模式从另一侧 basin 继续爬升。
                current_mode = -current_mode
                self._record(
                    "mode_reversed_after_overshoot",
                    q,
                    cycle=cycle,
                    curvature_eV_A2=last_curvature,
                )

            return self._finalize(
                False,
                q,
                ev,
                current_mode,
                last_curvature,
                self.params.maxcycle,
                "Maximum BP-CBD cycles reached",
            )
        finally:
            self._trajectory.close()

    
    # 沿最终 mode 外推多个结构并写入 TSmode.arc，用于可视化不稳定模式。
    def _write_mode_arc(self, q: Array, mode: Array) -> None:
        count = self.params.extraponum
        # 生成关于 TS 对称分布的模式外推位移序列。
        offsets = (np.arange(count, dtype=float) - 0.5 * (count - 1)) * self.params.extrapodist
        images = [self.coords.snapshot(q + offset * mode) for offset in offsets]
        write_arc_images(self.output_dir / "TSmode.arc", images)

    
    # 收尾输出 ts.arc、ts.traj、final_mode.npy、gaussians.json 和 result.json。
    def _finalize(
        self,
        converged: bool,
        q: Array,
        ev: Evaluation,
        mode: Array,
        curvature: float,
        cycles: int,
        message: str,
    ) -> BPCBDResult:
        self.coords.set(q)
        max_force = self._max_force_component(ev.atomic_forces)
        max_stress = self._max_stress(ev.stress)
        final_atoms = self.atoms.copy()
        final_atoms.calc = self.calculator
        write(self.output_dir / "ts.traj", final_atoms)
        try:
            write(self.output_dir / "ts.extxyz", final_atoms)
        except Exception:
            pass
        write_arc_images(self.output_dir / "ts.arc", [final_atoms])
        self._write_mode_arc(q, mode)
        np.save(self.output_dir / "final_mode.npy", np.asarray(mode, dtype=float))
        (self.output_dir / "gaussians.json").write_text(
            json.dumps([g.to_dict() for g in self.gaussians], indent=2),
            encoding="utf-8",
        )
        # result.json 汇总最终状态、参数、模式、Gaussian 列表和完整事件历史。
        payload = {
            "converged": converged,
            "cycles": cycles,
            "force_evaluations": self.force_evaluations,
            "curvature_eV_A2": curvature,
            "max_force_eV_A": max_force,
            "max_stress": max_stress,
            "stress_unit": self.params.stress_unit,
            "message": message,
            "parameters": asdict(self.params),
            "mode": np.asarray(mode, dtype=float).tolist(),
            "gaussians": [g.to_dict() for g in self.gaussians],
            "history": self.history,
        }
        (self.output_dir / "result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with self.log_path.open("a", encoding="utf-8") as fd:
            fd.write(json.dumps({"event": "finish", "message": message, "converged": converged}) + "\n")
        return BPCBDResult(
            converged,
            final_atoms,
            cycles,
            self.force_evaluations,
            curvature,
            max_force,
            max_stress,
            message,
            np.asarray(mode, dtype=float).copy(),
            list(self.gaussians),
            list(self.history),
        )


# Backwards-friendly class name.
CBD = BPCBD



# 读取多帧 ARC 文件。
# 依次尝试 ASE xtd reader、dmol-arc reader 和通用 read。
def read_arc_images(path: str | Path) -> list[Atoms]:
    """Read a multi-frame Materials Studio/Biosym or DMol3 ARC file."""
    filename = Path(path)
    errors: list[Exception] = []
    try:
        from ase.io.xtd import read_arcfile

        with filename.open("r", encoding="utf-8", errors="replace") as fd:
            images = read_arcfile(fd, slice(None))
        if isinstance(images, Atoms):
            images = [images]
        if images:
            return list(images)
    except Exception as exc:
        errors.append(exc)
    try:
        images = read(filename, index=":", format="dmol-arc")
        if isinstance(images, Atoms):
            images = [images]
        if images:
            return list(images)
    except Exception as exc:
        errors.append(exc)
    try:
        images = read(filename, index=":")
        if isinstance(images, Atoms):
            images = [images]
        if images:
            return list(images)
    except Exception as exc:
        errors.append(exc)
    raise ValueError(
        f"Could not read ARC file {filename}: " + "; ".join(str(e) for e in errors)
    )



# 写出简化 Materials Studio/Biosym ARC，供 LASP/ASE/可视化工具读取。
def write_arc_images(path: str | Path, images: Iterable[Atoms]) -> None:
    """Write a simple Materials Studio/Biosym archive readable by LASP/ASE."""
    items = list(images)
    if not items:
        raise ValueError("No structures supplied for ARC output")
    periodic = bool(np.any(items[0].pbc))
    with Path(path).open("w", encoding="utf-8") as fd:
        fd.write("!BIOSYM archive 3\n")
        fd.write("PBC=ON\n" if periodic else "PBC=OFF\n")
        for frame, atoms in enumerate(items, start=1):
            fd.write(f"!DATE frame {frame}\n")
            if periodic:
                a, b, c, alpha, beta, gamma = atoms.cell.cellpar()
                fd.write(
                    f"PBC {a:.10f} {b:.10f} {c:.10f} "
                    f"{alpha:.8f} {beta:.8f} {gamma:.8f} (P1)\n"
                )
            else:
                fd.write("PBC 0 0 0 90 90 90 (P1)\n")
            for symbol, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions):
                fd.write(
                    f"{symbol:<3s} {x:20.10f} {y:20.10f} {z:20.10f} "
                    f"CORE 1 {symbol:<3s} {symbol:<3s} 0.0000 1\n"
                )
            fd.write("end\nend\n")



# 多次 NTS_repeat 时用于选择最佳结果。
def _result_score(result: BPCBDResult) -> tuple[float, float, float, float]:
    stress = result.max_stress if result.max_stress is not None else 0.0
    curvature_penalty = 0.0 if result.curvature < 0.0 else abs(result.curvature) + 1.0
    return (
        0.0 if result.converged else 1.0,
        result.max_force,
        stress,
        curvature_penalty,
    )



# 用户主入口：读取 input.arc/uncm.arc，构造 BPCBD 对象并运行。
def run_bpcbd(
    calc: Calculator,
    input_arc: str | Path = "input.arc",
    uncm_arc: str | Path = "uncm.arc",
    *,
    params: BPCBDParameters | None = None,
    relax_cell: bool = False,
    cell_mask: Sequence[bool] | None = None,
    scalar_pressure: float = 0.0,
    output_dir: str | Path = "bpcbd_run",
    callback: Callable[[Atoms, dict[str, Any]], None] | None = None,
) -> BPCBDResult:
    """Run BP-CBD using ``input.arc``, ``uncm.arc`` and an ASE calculator.

    ``input.arc`` may contain several structures; its last frame is used.
    ``uncm.arc`` must contain exactly two frames in initial/final order.
    """
    p = params or BPCBDParameters()
    # input.arc 可有多帧；后面使用最后一帧作为 TS 初猜。
    guesses = read_arc_images(input_arc)
    # uncm.arc 必须恰好两帧：初态和末态。
    endpoints = read_arc_images(uncm_arc)
    if not guesses:
        raise ValueError(f"{input_arc} contains no structures")
    if len(endpoints) != 2:
        raise ValueError(f"{uncm_arc} must contain exactly two structures; found {len(endpoints)}")
    guess = guesses[-1]
    initial, final = endpoints

    # NTS_repeat 主要用于可变晶胞；固定晶胞驱动按一次搜索处理。
    repeat_count = p.NTS_repeat if relax_cell else 1
    if not relax_cell and p.NTS_repeat > 1:
        warnings.warn(
            "CBD.NTS_repeat is documented mainly for variable-cell plane-wave "
            "calculations; the fixed-cell driver performs one pass."
        )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    current_guess = guess
    current_mode: Array | None = None
    results: list[BPCBDResult] = []
    summaries: list[dict[str, Any]] = []

    for repeat in range(repeat_count):
        target = root if repeat_count == 1 else root / f"repeat_{repeat + 1:02d}"
        optimizer = BPCBD(
            current_guess,
            calc,
            initial,
            final,
            params=p,
            relax_cell=relax_cell,
            cell_mask=cell_mask,
            scalar_pressure=scalar_pressure,
            output_dir=target,
            callback=callback,
        )
        result = optimizer.run(mode=current_mode)
        results.append(result)
        summaries.append(
            {
                "repeat": repeat + 1,
                "converged": result.converged,
                "cycles": result.cycles,
                "force_evaluations": result.force_evaluations,
                "curvature_eV_A2": result.curvature,
                "max_force_eV_A": result.max_force,
                "max_stress": result.max_stress,
                "message": result.message,
            }
        )
        current_guess = result.atoms.copy()
        current_mode = result.mode.copy()

    if repeat_count > 1:
        (root / "repeat_summary.json").write_text(
            json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    # 如果有多个 repeat，优先返回收敛、力小、应力小且负曲率的结果。
    return min(results, key=_result_score)


# 向后兼容别名，等价于 run_bpcbd。
def run_cbd(*args: Any, **kwargs: Any) -> BPCBDResult:
    """Alias for :func:`run_bpcbd`."""
    return run_bpcbd(*args, **kwargs)


__all__ = [
    "BPCBDParameters",
    "CBDParameters",
    "BPCBDResult",
    "CBDResult",
    "BPCBD",
    "CBD",
    "run_bpcbd",
    "run_cbd",
    "read_arc_images",
    "write_arc_images",
]
