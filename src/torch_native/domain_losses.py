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


def paired_sensor_info_nce_loss(
    source_embeddings: torch.Tensor,
    target_embeddings: torch.Tensor,
    source_pair_ids: Sequence[str],
    target_pair_ids: Sequence[str],
    *,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric paired-view InfoNCE after exact pair-ID alignment.

    Pair IDs must be unique, non-empty strings with exact set equality across
    domains. Target rows are reordered to source-pair order before positives
    are constructed. This validates identity alignment only; it does not prove
    that IDs came from an authoritative synchronization manifest.
    """
    import torch.nn.functional as F

    if not isinstance(source_embeddings, torch.Tensor) or not isinstance(target_embeddings, torch.Tensor):
        raise TypeError("source_embeddings and target_embeddings must be torch.Tensor instances.")
    if source_embeddings.ndim != 2 or target_embeddings.ndim != 2:
        raise ValueError("Paired InfoNCE expects [N, D] embedding matrices.")
    if source_embeddings.shape[0] < 2 or target_embeddings.shape[0] < 2:
        raise ValueError("Paired InfoNCE requires at least two synchronized pairs.")
    if source_embeddings.shape != target_embeddings.shape:
        raise ValueError("Source and target embedding matrices must have equal shape.")
    if source_embeddings.device != target_embeddings.device:
        raise ValueError("Source and target embeddings must be on the same device.")
    if source_embeddings.dtype != target_embeddings.dtype:
        raise ValueError("Source and target embeddings must have the same dtype.")
    if not source_embeddings.is_floating_point():
        raise TypeError("Paired InfoNCE embeddings must use a floating-point dtype.")
    if not bool(torch.isfinite(source_embeddings).all().item()) or not bool(torch.isfinite(target_embeddings).all().item()):
        raise ValueError("Paired InfoNCE embeddings must contain only finite values.")
    if len(source_pair_ids) != source_embeddings.shape[0] or len(target_pair_ids) != target_embeddings.shape[0]:
        raise ValueError("Pair-ID counts must match their embedding row counts.")
    for ids, name in ((source_pair_ids, "source_pair_ids"), (target_pair_ids, "target_pair_ids")):
        if any(not isinstance(value, str) or not value.strip() for value in ids):
            raise ValueError(f"{name} must contain non-empty strings only.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name} must contain unique IDs.")
    if set(source_pair_ids) != set(target_pair_ids):
        raise ValueError("Source and target pair-ID sets must match exactly.")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError("temperature must be finite and positive.")

    work_dtype = torch.float64 if source_embeddings.dtype == torch.float64 else torch.float32
    source = F.normalize(source_embeddings.to(dtype=work_dtype), dim=1)
    target = target_embeddings.to(dtype=work_dtype)
    target_index = {pair_id: index for index, pair_id in enumerate(target_pair_ids)}
    order = torch.tensor(
        [target_index[pair_id] for pair_id in source_pair_ids],
        dtype=torch.long,
        device=target.device,
    )
    target = F.normalize(target.index_select(0, order), dim=1)
    logits = (source @ target.transpose(0, 1)) / float(temperature)
    labels = torch.arange(source.shape[0], dtype=torch.long, device=source.device)
    return 0.5 * (
        F.cross_entropy(logits, labels)
        + F.cross_entropy(logits.transpose(0, 1), labels)
    )
