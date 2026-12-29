"""Team M25: feature-mask support audit for PT-004 vs PT-005 (Source only).

Reads local PT-004 Source caches and the local PT-005 Source cache; reports how
many signal cells the mask-aware models can actually use per Pack/sensor.
No Target access. Output under artifacts/team_m25_ml_20261229/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import team_m25_source_attribution_runner as attr  # noqa: E402
import team_m25_pt005_vs_pt004_runner as p5  # noqa: E402

OUT = ROOT / "artifacts/team_m25_ml_20261229"
CACHE = p5.PT005_CACHE_DEFAULT


def summarize(x: torch.Tensor, mask: torch.Tensor, name: str) -> dict:
    n = x.shape[0]
    mask_f = mask.float()
    total_cells = mask_f.numel()
    support = float(mask_f.sum().item()) / total_cells
    per_channel = mask_f.mean(dim=(0, 3))  # [2,17] -> fraction of (sample, grid) valid
    per_channel_overall = mask_f.mean(dim=(0, 1, 3))  # [17]
    shared = torch.stack([x[:, 17, :] > 0.5, x[:, 35, :] > 0.5], dim=1).float()  # [N,2,100]
    shared_support = float(shared.mean().item())
    samples_with_support = int(((mask_f.sum(dim=(1, 2, 3)) > 0)).sum().item())
    # fraction of samples where at least one channel is valid
    return {
        "name": name,
        "n": n,
        "mask_support_overall": round(support, 6),
        "shared_temp_mask_support": round(shared_support, 6),
        "valid_cells_per_sample_mean": round(float(mask_f.sum(dim=(1, 2, 3)).mean().item()), 3),
        "samples_with_any_support": samples_with_support,
        "per_channel_support_R1_to_R17": [round(float(v), 6) for v in per_channel_overall.tolist()],
        "per_direction_channel_support": [
            [round(float(v), 6) for v in per_channel[d].tolist()] for d in range(2)
        ],
    }


def main() -> None:
    result = {"scope": "PT-004 vs PT-005 masked feature-support, Source only", "packs": {}}
    m13 = attr.load_m13_module()
    batches, _, _ = m13.load_pooled_source()
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        entry = {}
        # PT-004 paired cohort (M13 source cache)
        data = {s: m13.stack_batches([batches[(pack, s)]]) for s in ("A", "B")}
        idx = {s: {sid: i for i, sid in enumerate(data[s]["sample_ids"])} for s in ("A", "B")}
        paired4 = sorted(set(idx["A"]) & set(idx["B"]))
        for s in ("A", "B"):
            sel = torch.tensor([idx[s][sid] for sid in paired4], dtype=torch.long)
            entry[f"PT004_{s}"] = summarize(
                data[s]["features"].index_select(0, sel),
                data[s]["masks"].index_select(0, sel),
                f"{pack} PT-004 paired {s}",
            )
        # PT-005 paired cohort
        records = p5.load_pt005_records(CACHE, pack)
        paired5 = sorted({sid for sid in {k[0] for k in records} if (sid, "A") in records and (sid, "B") in records})
        for s in ("A", "B"):
            xs, ms = [], []
            for sid in paired5:
                fx, mx = p5.load_pt005_pair(CACHE, records, sid, s)
                xs.append(fx)
                ms.append(mx)
            entry[f"PT005_{s}"] = summarize(torch.stack(xs), torch.stack(ms), f"{pack} PT-005 paired {s}")
        entry["paired_pt004"] = len(paired4)
        entry["paired_pt005"] = len(paired5)
        entry["common_pairs"] = len(set(paired4) & set(paired5))
        result["packs"][pack] = entry
        print(json.dumps({
            "pack": pack, "paired_pt004": len(paired4), "paired_pt005": len(paired5),
            "pt004_support_A": entry["PT004_A"]["mask_support_overall"],
            "pt004_support_B": entry["PT004_B"]["mask_support_overall"],
            "pt005_support_A": entry["PT005_A"]["mask_support_overall"],
            "pt005_support_B": entry["PT005_B"]["mask_support_overall"],
            "pt004_valid_cells_A": entry["PT004_A"]["valid_cells_per_sample_mean"],
            "pt004_valid_cells_B": entry["PT004_B"]["valid_cells_per_sample_mean"],
            "pt005_valid_cells_A": entry["PT005_A"]["valid_cells_per_sample_mean"],
            "pt005_valid_cells_B": entry["PT005_B"]["valid_cells_per_sample_mean"],
        }, ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mask_support_audit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
