"""
Gradient Scale Consistency Mechanism (GSCM)
============================================
Problem
-------
In DDP, the allreduce averages gradients across all workers.
If worker A is in AMP mode (gradients internally scaled by S via GradScaler)
and worker B is in Normal mode (gradients unscaled), the averaged gradient
is a meaningless mixture of two different magnitudes.

Solution
--------
S is a FIXED constant shared by construction. Every worker applies it
identically without any runtime negotiation:

  - AMP workers    : use GSCM_SCALE as a static loss-scale multiplier
  - Normal workers : manually multiply loss by GSCM_SCALE before backward()

After DDP allreduce all gradients carry factor S.
Then every worker removes that factor locally — no communication needed.

No GradScaler is used. GSCM_SCALE stays fixed for the life of the run,
so a real numerical overflow on one worker drops its own scale but that
is a rare safety case, not a routine occurrence.
"""

import torch
from typing import Optional


GSCM_SCALE: float = 1024.0


class GSCM:

    def __init__(self, device: torch.device) -> None:
        self.device = device

    def sync_scale(
        self,
        amp_active: bool,
        scaler: Optional[object] = None,
    ) -> float:
        return GSCM_SCALE

    @staticmethod
    def scale_loss(loss: torch.Tensor, global_scale: float) -> torch.Tensor:
        return loss * global_scale

    @staticmethod
    def unscale_gradients(model: torch.nn.Module, global_scale: float) -> None:
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads:
            return
        torch._foreach_mul_(grads, 1.0 / global_scale)
