from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

from ase import Atoms
from ase.calculators.calculator import PropertyNotImplementedError
from ase.filters import FrechetCellFilter
from ase.stress import full_3x3_to_voigt_6_stress
Array = NDArray[np.float64]


@dataclass(slots=True)
# 一次势能面评价的返回结果。
# energy 是真实 PES 能量；generalized_force 是用于优化的广义力；atomic_forces 是常规原子力；stress 可选。
class Evaluation:
    energy: float
    generalized_force: Array
    atomic_forces: Array
    stress: Array | None

# 把 ASE Atoms 包装成广义坐标。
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