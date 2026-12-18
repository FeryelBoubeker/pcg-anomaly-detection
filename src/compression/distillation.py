"""Knowledge distillation (Hinton et al., 2015): train a small *student* to imitate a larger *teacher*.

Intuition: the 0/1 label only says "abnormal" or "normal". A trained teacher's
probability (e.g. 0.7) also says *how* abnormal a window looks, including for
noisy or ambiguous windows. Matching these soft targets is easier to learn
than the hard labels and transfers part of the teacher's knowledge.

With one sigmoid output and temperature ``T``:

    L = (1 - alpha) * BCE(z_s, y) + alpha * T^2 * BCE(z_s / T, sigmoid(z_t / T))

``T > 1`` softens both distributions so that the student also learns from
confident windows; ``T^2`` keeps the soft-term gradients on the same scale as
the hard term. The teacher is frozen (evaluation mode, no gradient).
The training loop that uses this loss is ``src.train.fit`` (``teacher=...``).
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor,
    alpha: float,
    temperature: float,
) -> torch.Tensor:
    """Weighted sum of the hard-label loss and the soft-target (teacher) loss."""
    if not 0 <= alpha <= 1 or temperature <= 0:
        raise ValueError("alpha must be in [0, 1] and temperature > 0")
    hard = F.binary_cross_entropy_with_logits(student_logits, labels, pos_weight=pos_weight)
    soft_targets = torch.sigmoid(teacher_logits / temperature)
    soft = F.binary_cross_entropy_with_logits(student_logits / temperature, soft_targets)
    return (1 - alpha) * hard + alpha * temperature**2 * soft
