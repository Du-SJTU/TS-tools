"""Minimal usage example.

Replace ``make_calculator`` with the calculator construction used in your
project.  The Calculator object itself is passed directly to ``run_cbd``.
"""

from cbd import BPCBDParameters, run_bpcbd
import torch


params = BPCBDParameters(
        maxstep=20,
        maxcycle=200,
        NTS_repeat=1,
        maxdist=0.1000,
        fact=0.0500,
        cellfact=0.5000,
        TSftol=0.0500,
        TSstrtol=0.1000,
        Rotftol_preRot=0.1000,
        Rotftol=0.00200,
        PerNdist=0.0100,
        PerVdist=0.0500,
        RotMaxStep_preRot=8,
        RotMaxStep=18,
        extrapodist=0.0200,
        extraponum=8,
        rot_sd=False,
        rot_sd_stepsize=0.1000,
        rotation_force_metric="norm",
        project_translation_mode=False,
        translation_turning_stop=False,
        break_on_nonpositive_secant=False,

         # v7 关键设置
        negative_mode_solver="fallback",
        negative_mode_subspace_max=18,
        negative_mode_overlap_min=0.05,

        gaussian_width=0.1000,
        max_gaussians=100,
    )



import time
from GGNNaoti import GGNN_AOTICalculator
import torch._inductor

start = time.time()

# GGNN_model = torch.jit.load('./model.pt')
device = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")
model = torch._inductor.aoti_load_package('./lasp_model.pt2', device_index=device.index)

calc = GGNN_AOTICalculator(model=model, device=device)
# calc = GGNNCalculator(model=GGNN_model, device=device)
print('load:', time.time() - start)

start = time.time()
result = run_bpcbd(
    calc,
    input_arc="000068/input.arc",
    uncm_arc="000068/uncm.arc",
    params=params,
    relax_cell=False, # False for a fixed-cell saddle search
    output_dir="000068",
)
print('time', time.time() - start)

print(result.message)
print("converged:", result.converged)
print("curvature [eV/A^2]:", result.curvature)
print("max force [eV/A]:", result.max_force)
print("max stress [GPa]:", result.max_stress)

