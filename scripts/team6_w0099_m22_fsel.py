#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""W0099 M22-family Source-DG FSEL runner (synthetic-only until W0036 passes).

Main hypothesis: fold-local FSEL over the 3,400 MOX signal cells of the M22
input, compared with a matched no-FSEL M22 control (clean V-sweep14 humidity,
fixed-30, both directions, Pack-local seven classes). The candidate is
Source-DG: opposite-Source labels are never accepted; opposite train rows are
used only for the FSEL shift term.

Safety:
  * ``--synthetic-smoke`` uses generated tensors only.
  * ``--real`` refuses to run unless an explicit authorization manifest passes
    the W0036/preregistration checks. No such manifest exists in this task.
  * No Target loader exists in this file.

W0099 is a protocol identifier, not an EXP number. No historical results are
read or overwritten by this runner.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from src.torch_native.contracts import pack_class_order  # noqa: E402
from src.torch_native.m22_fsel import (  # noqa: E402
    apply_selection,
    cell_positions,
    compute_fsel_scores,
    select_fsel_indices,
)
from src.torch_native.m22_pack_class_balanced_loss import (  # noqa: E402
    M22_ALPHA,
    predict_m22,
    train_m22,
)
from src.torch_native.strict_seven_class_metrics import (  # noqa: E402
    compute_strict_seven_class_metrics,
)

PREREG = ROOT / "configs/w0099_m22_fsel_preregistration.json"
CLEAN_E1 = ROOT / "reports/team4_data/humidity_E1_clean_14.csv"
CLEAN_VS = ROOT / "reports/team4_data/humidity_Vsweep_clean_14.csv"
CLEAN_VS_PACK4 = ROOT / "reports/team4_data/humidity_Vsweep_clean_14_pack4.csv"

PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
DIRECTIONS = ("A_to_B", "B_to_A")
K_GRID = (340, 680, 1360)
P2_FALLBACK_K = 680
OUTER_SEEDS = (42, 43, 44)
INNER_SEED = 42
M22_PARAMS = {
    "epochs": 30,
    "batch_size": 128,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "dropout": 0.2,
    "alpha": M22_ALPHA,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _labels(pack: str, indices: Sequence[int]) -> list[str]:
    order = pack_class_order(pack)
    return [order[int(index)] for index in indices]


def _metric(pack: str, direction: str, y_true: Sequence[int], y_pred: Sequence[int]):
    result = compute_strict_seven_class_metrics(
        _labels(pack, y_true),
        _labels(pack, y_pred),
        pack=pack,
        direction=direction,
        class_order=pack_class_order(pack),
    )
    if result.status != "VALID":
        raise RuntimeError(
            f"INVALID metric for {pack} {direction}: {'; '.join(result.invalid_reasons)}"
        )
    return result


def make_date_folds(dates: Sequence[str]) -> list[tuple[str, list[int], list[int]]]:
    """Pack-local leave-one-date-out outer folds."""
    values = list(dates)
    folds: list[tuple[str, list[int], list[int]]] = []
    for held_out in sorted(set(values)):
        train = [index for index, date in enumerate(values) if date != held_out]
        test = [index for index, date in enumerate(values) if date == held_out]
        if not train or not test:
            raise ValueError(f"empty train/test for date fold {held_out!r}")
        folds.append((held_out, train, test))
    if len(folds) < 2:
        raise ValueError("at least two dates are required for date-LODO")
    return folds


def make_inner_folds(
    dates: Sequence[str], outer_train_indices: Sequence[int]
) -> list[tuple[str, list[int], list[int]]]:
    """Leave-one-date-out folds strictly inside an outer-train index set."""
    train_set = set(int(index) for index in outer_train_indices)
    if not train_set:
        raise ValueError("outer_train_indices must be non-empty")
    inner_dates = sorted({dates[index] for index in train_set})
    if len(inner_dates) < 2:
        return []
    folds: list[tuple[str, list[int], list[int]]] = []
    for held_out in inner_dates:
        train = [index for index in sorted(train_set) if dates[index] != held_out]
        val = [index for index in sorted(train_set) if dates[index] == held_out]
        if not train or not val:
            raise ValueError(f"empty inner fold for {held_out!r}")
        folds.append((held_out, train, val))
    return folds


def _metric_details(metric) -> dict[str, Any]:
    """Per-class precision/recall/F1 and macro-F1 from the strict confusion matrix."""
    if metric.confusion_matrix is None or metric.predicted_support_by_class is None:
        raise RuntimeError("VALID strict metric did not retain confusion diagnostics")
    matrix = metric.confusion_matrix
    per_class: list[dict[str, Any]] = []
    f1_values: list[float] = []
    for index, label in enumerate(metric.class_order):
        support = int(metric.support_by_class[index][1])
        predicted_support = int(metric.predicted_support_by_class[index][1])
        true_positive = int(matrix[index][index])
        recall = metric.per_class_recall[index][1]
        if recall is None:
            raise RuntimeError("VALID metric has an undefined per-class recall")
        precision = float(true_positive) / predicted_support if predicted_support else 0.0
        f1 = (
            0.0
            if (precision + recall) == 0.0
            else 2.0 * precision * recall / (precision + recall)
        )
        f1_values.append(float(f1))
        per_class.append(
            {
                "class_label": label,
                "support": support,
                "predicted_support": predicted_support,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return {
        "macro_f1": sum(f1_values) / 7.0,
        "per_class": per_class,
        "confusion_matrix": [list(row) for row in matrix],
        "class_order": list(metric.class_order),
    }


def validate_authorization_manifest(
    manifest_path: Path, prereg_path: Path = PREREG
) -> dict[str, Any]:
    """Fail closed unless an external W0036 authorization manifest is complete."""
    path = Path(manifest_path)
    if not path.is_file():
        raise SystemExit(f"NOT_AUTHORIZED: manifest missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = _sha256_file(Path(prereg_path))
    if data.get("protocol_version") != "w0099-v1":
        raise SystemExit("NOT_AUTHORIZED: protocol_version must be w0099-v1")
    if data.get("preregistration_sha256") != expected_hash:
        raise SystemExit("NOT_AUTHORIZED: preregistration SHA-256 mismatch")
    if data.get("owner_authorization") is not True:
        raise SystemExit("NOT_AUTHORIZED: owner_authorization is not true")
    gates = data.get("w0036_gates", {})
    if gates.get("4") != "PASS" or gates.get("5") != "PASS":
        raise SystemExit("NOT_AUTHORIZED: W0036 gates 4 and 5 must both be PASS")
    if data.get("w0036_overall") != "PASS":
        raise SystemExit("NOT_AUTHORIZED: W0036 overall is not PASS")
    if not str(data.get("authorized_utc", "")).strip():
        raise SystemExit("NOT_AUTHORIZED: authorized_utc is missing")
    return data


def _fit_predict(
    data: dict[str, Any],
    pack: str,
    direction: str,
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    selected_indices: torch.Tensor | None,
    seed: int,
    epochs: int,
    batch_size: int = 128,
) -> list[int]:
    source_sensor, target_sensor = (
        ("A", "B") if direction == "A_to_B" else ("B", "A")
    )
    train_t = torch.tensor(list(train_idx), dtype=torch.long)
    test_t = torch.tensor(list(test_idx), dtype=torch.long)
    x_source = data["x_by_sensor"][source_sensor].index_select(0, train_t)
    m_source = data["mask_by_sensor"][source_sensor].index_select(0, train_t)
    x_target = data["x_by_sensor"][target_sensor].index_select(0, test_t)
    m_target = data["mask_by_sensor"][target_sensor].index_select(0, test_t)
    if selected_indices is not None:
        x_source, m_source = apply_selection(x_source, m_source, selected_indices)
        x_target, m_target = apply_selection(x_target, m_target, selected_indices)
    h_source = [data["humidity_by_sensor"][source_sensor][i] for i in train_idx]
    h_target = [data["humidity_by_sensor"][target_sensor][i] for i in test_idx]
    y_train = data["y"].index_select(0, train_t)
    result = train_m22(
        x_source,
        y_train,
        m_source,
        h_source,
        [pack] * len(train_idx),
        seed=seed,
        max_epochs=epochs,
        batch_size=batch_size,
        lr=float(M22_PARAMS["lr"]),
        wd=float(M22_PARAMS["weight_decay"]),
        dropout=float(M22_PARAMS["dropout"]),
        alpha=float(M22_PARAMS["alpha"]),
    )
    return [int(value) for value in predict_m22(result, x_target, m_target, h_target)]


def _scores_for_indices(
    data: dict[str, Any], pack: str, direction: str, train_idx: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    source_sensor, target_sensor = (
        ("A", "B") if direction == "A_to_B" else ("B", "A")
    )
    train_t = torch.tensor(list(train_idx), dtype=torch.long)
    return compute_fsel_scores(
        data["x_by_sensor"][source_sensor].index_select(0, train_t),
        data["mask_by_sensor"][source_sensor].index_select(0, train_t),
        data["y"].index_select(0, train_t),
        data["x_by_sensor"][target_sensor].index_select(0, train_t),
        data["mask_by_sensor"][target_sensor].index_select(0, train_t),
    )


def select_k_nested(
    data: dict[str, Any],
    pack: str,
    direction: str,
    outer_train_indices: Sequence[int],
    *,
    k_grid: Sequence[int] = K_GRID,
    epochs: int = 30,
) -> tuple[int, dict[int, float], list[dict[str, Any]]]:
    """Select k by inner date-LODO only; outer test indices are not accepted."""
    inner = make_inner_folds(data["dates"], outer_train_indices)
    if not inner:
        raise ValueError("nested selection requires at least two outer-train dates")
    inner_rows: list[dict[str, Any]] = []
    per_k: dict[int, list[float]] = {int(k): [] for k in k_grid}
    for inner_date, inner_train, inner_val in inner:
        scores, eligible = _scores_for_indices(
            data, pack, direction, inner_train
        )
        y_val = [int(value) for value in data["y"][inner_val].tolist()]
        for k in k_grid:
            selected = select_fsel_indices(scores, eligible, int(k))
            pred = _fit_predict(
                data,
                pack,
                direction,
                inner_train,
                inner_val,
                selected,
                INNER_SEED,
                epochs,
            )
            metric = _metric(pack, direction, y_val, pred)
            value = float(metric.balanced_accuracy)
            per_k[int(k)].append(value)
            inner_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "inner_date": inner_date,
                    "k": int(k),
                    "seed": INNER_SEED,
                    "bacc": value,
                }
            )
    means = {
        int(k): sum(values) / len(values) for k, values in per_k.items()
    }
    chosen = sorted(means.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return chosen, means, inner_rows


def evaluate_dataset(
    data: dict[str, Any],
    pack: str,
    *,
    k_grid: Sequence[int] = K_GRID,
    p2_fallback_k: int = P2_FALLBACK_K,
    outer_seeds: Sequence[int] = OUTER_SEEDS,
    directions: Sequence[str] = DIRECTIONS,
    epochs: int = 30,
) -> dict[str, Any]:
    """Run the W0099 outer comparison using already-loaded arrays.

    The only caller for real arrays is the explicit authorized runner path.
    Synthetic smoke passes generated arrays and a shortened epochs/k grid.
    """
    dates = list(data["dates"])
    y = data["y"]
    for date in sorted(set(dates)):
        idx = [i for i, value in enumerate(dates) if value == date]
        if set(y[idx].tolist()) != set(range(7)):
            raise ValueError(f"{pack} {date} does not contain all seven classes")

    rows: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    inner_rows: list[dict[str, Any]] = []
    fold_metrics: list[dict[str, Any]] = []
    for direction in directions:
        if direction not in DIRECTIONS:
            raise ValueError(f"unsupported direction: {direction}")
        for outer_date, train_idx, test_idx in make_date_folds(dates):
            if pack == "Pack_2":
                if len(train_idx) == 0:
                    raise ValueError("empty outer train")
                chosen_k = p2_fallback_k
                inner_means: dict[int, float] = {}
            else:
                chosen_k, inner_means, selected_inner = select_k_nested(
                    data,
                    pack,
                    direction,
                    train_idx,
                    k_grid=k_grid,
                    epochs=epochs,
                )
                inner_rows.extend(selected_inner)
            scores, eligible = _scores_for_indices(
                data, pack, direction, train_idx
            )
            selected = select_fsel_indices(scores, eligible, int(chosen_k))
            selection_rows.append(
                {
                    "pack": pack,
                    "direction": direction,
                    "outer_date": outer_date,
                    "k": int(chosen_k),
                    "inner_means": {str(k): round(v, 8) for k, v in inner_means.items()},
                    "features": cell_positions(selected),
                }
            )
            y_test = [int(value) for value in y[test_idx].tolist()]
            for seed in outer_seeds:
                for arm, selection in (("control", None), ("candidate", selected)):
                    pred = _fit_predict(
                        data,
                        pack,
                        direction,
                        train_idx,
                        test_idx,
                        selection,
                        seed,
                        epochs,
                    )
                    metric = _metric(pack, direction, y_test, pred)
                    detail = _metric_details(metric)
                    row = {
                        "pack": pack,
                        "arm": arm,
                        "direction": direction,
                        "outer_date": outer_date,
                        "seed": int(seed),
                        "selected_k": None if arm == "control" else int(chosen_k),
                        "status": metric.status,
                        "bacc": float(metric.balanced_accuracy),
                        "macro_f1": float(detail["macro_f1"]),
                    }
                    rows.append(row)
                    fold_metrics.append(
                        {
                            "pack": pack,
                            "arm": arm,
                            "direction": direction,
                            "outer_date": outer_date,
                            "seed": int(seed),
                            "selected_k": row["selected_k"],
                            "bacc": float(metric.balanced_accuracy),
                            "macro_f1": float(detail["macro_f1"]),
                            "class_order": detail["class_order"],
                            "per_class": detail["per_class"],
                            "confusion_matrix": detail["confusion_matrix"],
                        }
                    )
                    for sample_pos, index in enumerate(test_idx):
                        predictions.append(
                            {
                                "pack": pack,
                                "arm": arm,
                                "direction": direction,
                                "outer_date": outer_date,
                                "seed": int(seed),
                                "sample_id": data["common_ids"][index],
                                "true_label": _labels(pack, [int(y[index])])[0],
                                "predicted_label": _labels(pack, [pred[sample_pos]])[0],
                                "selected_k": row["selected_k"],
                            }
                        )
    return {
        "rows": rows,
        "predictions": predictions,
        "selections": selection_rows,
        "inner_rows": inner_rows,
        "fold_metrics": fold_metrics,
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _write_outputs(out_dir: Path, payload: dict[str, Any], manifest: dict[str, Any]) -> None:
    if out_dir.exists():
        raise SystemExit(f"REFUSING_TO_OVERWRITE: {out_dir} already exists")
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = payload["rows"]
    metric_fields = sorted({k for row in rows for k in row})
    with (out_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    pred_fields = sorted({k for row in payload["predictions"] for k in row})
    with (out_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pred_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload["predictions"])
    (out_dir / "selection.json").write_text(
        json.dumps(_json_safe(payload["selections"]), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "inner_selection.json").write_text(
        json.dumps(_json_safe(payload["inner_rows"]), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    per_class_rows: list[dict[str, Any]] = []
    confusions: list[dict[str, Any]] = []
    for fold in payload.get("fold_metrics", []):
        for item in fold["per_class"]:
            per_class_rows.append(
                {
                    "pack": fold["pack"],
                    "arm": fold["arm"],
                    "direction": fold["direction"],
                    "outer_date": fold["outer_date"],
                    "seed": fold["seed"],
                    "selected_k": fold["selected_k"],
                    **item,
                }
            )
        confusions.append(
            {
                "pack": fold["pack"],
                "arm": fold["arm"],
                "direction": fold["direction"],
                "outer_date": fold["outer_date"],
                "seed": fold["seed"],
                "selected_k": fold["selected_k"],
                "class_order": fold["class_order"],
                "confusion_matrix": fold["confusion_matrix"],
            }
        )
    if per_class_rows:
        with (out_dir / "per_class_metrics.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            fields = sorted({key for row in per_class_rows for key in row})
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(per_class_rows)
    (out_dir / "confusions.json").write_text(
        json.dumps(_json_safe(confusions), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "run_manifest.json").write_text(
        json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def build_synthetic_data(
    pack: str = "Pack_1", *, n_dates: int = 3, repeats: int = 2, seed: int = 20261229
) -> dict[str, Any]:
    """Generate deterministic smoke tensors; never reads real files."""
    if n_dates < 2 or repeats < 2:
        raise ValueError("synthetic smoke needs >=2 dates and >=2 repeats/class")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    per_date = 7 * repeats
    y = torch.cat([torch.arange(7, dtype=torch.long).repeat(repeats) for _ in range(n_dates)])
    dates = [f"syn-{day:02d}" for day in range(n_dates) for _ in range(per_date)]
    n = int(y.numel())
    x_by_sensor: dict[str, torch.Tensor] = {}
    mask_by_sensor: dict[str, torch.Tensor] = {}
    humidity_by_sensor: dict[str, list[list[float]]] = {}
    for sensor in ("A", "B"):
        x = torch.randn(n, 36, 100, generator=generator, dtype=torch.float32) * 0.05
        x[:, 17, :] = 1.0
        x[:, 35, :] = 1.0
        for class_id in range(7):
            x[y == class_id, class_id, :] += 1.0 + 0.25 * class_id
        if sensor == "B":
            x[:, 12:16, :] += 0.35
            x[:, 28:32, :] -= 0.25
        x_by_sensor[sensor] = x.contiguous()
        mask_by_sensor[sensor] = torch.ones((n, 2, 17, 100), dtype=torch.bool)
        humidity_by_sensor[sensor] = [
            [float(value) for value in torch.randn(14, generator=generator).tolist()]
            for _ in range(n)
        ]
    return {
        "pack": pack,
        "class_order": pack_class_order(pack),
        "common_ids": [f"SYNTHETIC-{pack}-{i:04d}" for i in range(n)],
        "y": y,
        "dates": dates,
        "x_by_sensor": x_by_sensor,
        "mask_by_sensor": mask_by_sensor,
        "humidity_by_sensor": humidity_by_sensor,
        "provenance": "SYNTHETIC_SMOKE_NOT_REAL_DATA",
    }


def run_synthetic_smoke(out_dir: Path | None = None) -> dict[str, Any]:
    """Small engineering smoke: nested k selection with synthetic arrays only."""
    data = build_synthetic_data("Pack_1", n_dates=3, repeats=2, seed=20261229)
    payload = evaluate_dataset(
        data,
        "Pack_1",
        k_grid=(2, 4),
        outer_seeds=(42,),
        directions=("A_to_B",),
        epochs=1,
    )
    summary = {
        "protocol_version": "w0099-v1",
        "mode": "SYNTHETIC_ENGINEERING_SMOKE_NOT_AN_EXPERIMENT",
        "rows": len(payload["rows"]),
        "inner_rows": len(payload["inner_rows"]),
        "arms": sorted({row["arm"] for row in payload["rows"]}),
        "directions": sorted({row["direction"] for row in payload["rows"]}),
        "selections": len(payload["selections"]),
        "target_data_used": False,
        "note": "k_grid/epochs are shortened for engineering validation; no BACC claim.",
    }
    if out_dir is not None:
        _write_outputs(out_dir, payload, summary)
    return summary


def load_real_pack(pack: str) -> dict[str, Any]:
    """Read legacy PT-005 Source cache tensors; only callable from authorized path."""
    if pack in ("Pack_1", "Pack_2", "Pack_3"):
        import team4_m35_clean_e1_p123 as m35

        ce = m35.load_clean_humidity((pack,), CLEAN_E1)
        cv = m35.load_clean_humidity((pack,), CLEAN_VS)
        base = m35.load_pack(pack, ce, 8)
        ids = list(base["common_ids"])
        vs = cv["by_pack"][pack]
        humidity = {
            sensor: [vs[(sid, sensor)] for sid in ids] for sensor in ("A", "B")
        }
        return {
            "pack": pack,
            "class_order": tuple(base["class_order"]),
            "common_ids": ids,
            "y": base["y"].detach().cpu().long(),
            "dates": list(base["dates"]),
            "x_by_sensor": {s: base["x_by_sensor"][s].detach().cpu() for s in ("A", "B")},
            "mask_by_sensor": {
                s: base["mask_by_sensor"][s].detach().cpu().bool() for s in ("A", "B")
            },
            "humidity_by_sensor": humidity,
            "provenance": {
                "feature_source": "legacy PT-005 Source cache + clean V-sweep14 humidity",
                "q40_status": "Q40_UNVERIFIED",
                "pt005_fingerprint": base.get("pt005_fingerprint"),
                "cohort_n": len(ids),
            },
        }
    if pack == "Pack_4":
        import team2_m28_epoch_ablation as m28
        import team4_expA_clean14 as expA

        base = m28.pack_data("Pack_4", 8)
        ids = list(base["common_ids"])
        vectors = expA.load_clean_humidity(
            CLEAN_VS_PACK4.resolve(), ids, kind="vsweep", source_label="Vsweep_clean"
        )[0]
        humidity = {
            sensor: [[float(value) for value in vectors[sensor][i]] for i in range(len(ids))]
            for sensor in ("A", "B")
        }
        return {
            "pack": pack,
            "class_order": tuple(base["class_order"]),
            "common_ids": ids,
            "y": base["y"].detach().cpu().long(),
            "dates": list(base["dates"]),
            "x_by_sensor": {s: base["x_by_sensor"][s].detach().cpu() for s in ("A", "B")},
            "mask_by_sensor": {
                s: base["mask_by_sensor"][s].detach().cpu().bool() for s in ("A", "B")
            },
            "humidity_by_sensor": humidity,
            "provenance": {
                "feature_source": "legacy PT-005 Source cache + clean V-sweep14 Pack_4 humidity",
                "q40_status": "Q40_UNVERIFIED",
                "cohort_n": len(ids),
            },
        }
    raise ValueError(f"unknown Pack: {pack}")


def run_real(authorization_manifest: Path, out_dir: Path) -> dict[str, Any]:
    auth = validate_authorization_manifest(authorization_manifest)
    if out_dir.exists():
        raise SystemExit(f"REFUSING_TO_OVERWRITE: {out_dir} already exists")
    started = _utc_now()
    data_by_pack = {pack: load_real_pack(pack) for pack in PACKS}
    payload: dict[str, Any] = {
        "rows": [],
        "predictions": [],
        "selections": [],
        "inner_rows": [],
        "fold_metrics": [],
    }
    for pack in PACKS:
        result = evaluate_dataset(
            data_by_pack[pack],
            pack,
            outer_seeds=OUTER_SEEDS,
            directions=DIRECTIONS,
            epochs=30,
        )
        for key in ("rows", "predictions", "selections", "inner_rows", "fold_metrics"):
            payload[key].extend(result[key])
    manifest = {
        "protocol_version": "w0099-v1",
        "mode": "REAL_SOURCE_ONLY_AUTHORIZED",
        "started_utc": started,
        "finished_utc": _utc_now(),
        "preregistration_sha256": _sha256_file(PREREG),
        "authorization_manifest_sha256": _sha256_file(authorization_manifest),
        "authorization": auth,
        "runtime": 30,
        "target_used": False,
        "target_data_used": False,
        "q40_status": "Q40_UNVERIFIED",
        "cohorts": {
            pack: {"n": len(data["common_ids"]), "dates": sorted(set(data["dates"]))}
            for pack, data in data_by_pack.items()
        },
    }
    # Data fingerprints are recorded without copying tensors.
    manifest["cohort_sha256"] = {
        pack: hashlib.sha256(
            "\n".join(data["common_ids"]).encode("utf-8")
        ).hexdigest()
        for pack, data in data_by_pack.items()
    }
    _write_outputs(out_dir, payload, manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic-smoke", action="store_true")
    mode.add_argument("--real", action="store_true")
    parser.add_argument("--authorization-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    if args.synthetic_smoke:
        summary = run_synthetic_smoke(args.out_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    if args.real:
        if args.authorization_manifest is None or args.out_dir is None:
            parser.error("--real requires --authorization-manifest and --out-dir")
        manifest = run_real(args.authorization_manifest, args.out_dir)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
