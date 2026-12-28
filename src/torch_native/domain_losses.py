"""Generic multi-kernel Gaussian MMD loss for domain embeddings.

Loss primitive only: no calibration selection, labels, model fitting, or
target-adaptation protocol. Uses the biased V-statistic estimator.
"""
from __future__ import annotations

import math
import torch


def multi_kernel_mmd_loss(
    source_features: torch.Tensor,
    target_features: torch.Tensor,
    *,
    kernel_mul: float = 2.0,
    kernel_num: int = 5,
    fix_sigma: float | None = None,
) -> torch.Tensor:
    """Return multi-kernel RBF MMD^2 for two finite [N, D] embedding batches.

    Default bandwidth is the detached mean off-diagonal squared distance in
    the concatenated batch. fix_sigma can pin a positive bandwidth for a
    preregistered comparison. Half/bfloat16 inputs are promoted to float32;
    float64 is retained. Gradients flow to both domains.
    """
    if not isinstance(source_features, torch.Tensor) or not isinstance(target_features, torch.Tensor):
        raise TypeError("source_features and target_features must be torch.Tensor instances.")
    if source_features.ndim != 2 or target_features.ndim != 2:
        raise ValueError("MMD expects [N, D] source and target embeddings.")
    if source_features.shape[0] == 0 or target_features.shape[0] == 0:
        raise ValueError("MMD requires non-empty source and target batches.")
    if source_features.shape[1] == 0 or source_features.shape[1] != target_features.shape[1]:
        raise ValueError("Source and target embedding dimensions must be equal and non-zero.")
    if source_features.device != target_features.device:
        raise ValueError("Source and target embeddings must be on the same device.")
    if source_features.dtype != target_features.dtype:
        raise ValueError("Source and target embeddings must have the same dtype.")
    if not source_features.is_floating_point():
        raise TypeError("MMD embeddings must use a floating-point dtype.")
    if not bool(torch.isfinite(source_features).all().item()) or not bool(torch.isfinite(target_features).all().item()):
        raise ValueError("MMD embeddings must contain only finite values.")
    if isinstance(kernel_num, bool) or not isinstance(kernel_num, int) or kernel_num <= 0:
        raise ValueError("kernel_num must be a positive integer.")
    if isinstance(kernel_mul, bool) or not isinstance(kernel_mul, (int, float)) or not math.isfinite(float(kernel_mul)) or float(kernel_mul) <= 1.0:
        raise ValueError("kernel_mul must be finite and greater than 1.")
    if fix_sigma is not None and (isinstance(fix_sigma, bool) or not isinstance(fix_sigma, (int, float)) or not math.isfinite(float(fix_sigma)) or float(fix_sigma) <= 0.0):
        raise ValueError("fix_sigma must be a finite positive number when provided.")

    work_dtype = torch.float64 if source_features.dtype == torch.float64 else torch.float32
    source = source_features.to(dtype=work_dtype)
    target = target_features.to(dtype=work_dtype)
    combined = torch.cat((source, target), dim=0)
    squared_norms = (combined * combined).sum(dim=1, keepdim=True)
    distances = (squared_norms + squared_norms.T - 2.0 * (combined @ combined.T)).clamp_min(0.0)

    if fix_sigma is None:
        count = combined.shape[0]
        off_diagonal = ~torch.eye(count, dtype=torch.bool, device=combined.device)
        bandwidth = distances.detach()[off_diagonal].mean()
        bandwidth = bandwidth.clamp_min(torch.finfo(work_dtype).eps)
    else:
        bandwidth = distances.new_tensor(float(fix_sigma))

    base = bandwidth / (float(kernel_mul) ** (kernel_num // 2))
    kernels = torch.stack(
        [torch.exp(-distances / (base * (float(kernel_mul) ** i))) for i in range(kernel_num)],
        dim=0,
    ).mean(dim=0)
    n_source = source.shape[0]
    return (
        kernels[:n_source, :n_source].mean()
        + kernels[n_source:, n_source:].mean()
        - 2.0 * kernels[:n_source, n_source:].mean()
    )
