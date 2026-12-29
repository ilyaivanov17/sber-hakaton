from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M20 = ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv/runs"
M18 = ROOT / "artifacts/m18_optional_humidity_transfer_20261224_nested_cv/source_cv/runs"

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def mean(rows, key):
    return round(sum(float(r["metrics"][key]) for r in rows) / len(rows), 6)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=("A_to_B", "B_to_A"), default="A_to_B")
    args = parser.parse_args()
    pairs = []
    for path in sorted(M20.glob(args.direction + "_*.json")):
        base = M18 / path.name
        if base.exists():
            pairs.append((load(path), load(base)))
    if not pairs:
        raise SystemExit("No completed paired runs.")
    m20 = [a for a, _ in pairs]
    m18 = [b for _, b in pairs]
    contexts = {}
    for pack in ("Pack_1", "Pack_2", "Pack_3", "Pack_4"):
        a = [r for r in m20 if r["pack"] == pack]
        b = [r for r in m18 if r["pack"] == pack]
        if a:
            contexts[pack] = {
                "n": len(a),
                "M20_BACC": mean(a, "balanced_accuracy"),
                "M18_BACC": mean(b, "balanced_accuracy"),
                "delta_BACC": round(mean(a, "balanced_accuracy") - mean(b, "balanced_accuracy"), 6),
                "M20_macro_F1": mean(a, "macro_f1"),
                "M18_macro_F1": mean(b, "macro_f1"),
                "delta_macro_F1": round(mean(a, "macro_f1") - mean(b, "macro_f1"), 6),
            }
    recall20 = [sum(json.loads(r["metrics"]["per_class_recall"])[i] for r in m20)/len(m20) for i in range(7)]
    recall18 = [sum(json.loads(r["metrics"]["per_class_recall"])[i] for r in m18)/len(m18) for i in range(7)]
    report = {
        "stage": "M20_PARTIAL_SOURCE_CV_" + args.direction,
        "completed_rows": len(pairs),
        "expected_rows": 36,
        "M20_mean_BACC": mean(m20, "balanced_accuracy"),
        "M18_mean_BACC": mean(m18, "balanced_accuracy"),
        "delta_mean_BACC": round(mean(m20, "balanced_accuracy")-mean(m18, "balanced_accuracy"), 6),
        "M20_mean_macro_F1": mean(m20, "macro_f1"),
        "M18_mean_macro_F1": mean(m18, "macro_f1"),
        "delta_mean_macro_F1": round(mean(m20, "macro_f1")-mean(m18, "macro_f1"), 6),
        "class_recall_M20": [round(x, 6) for x in recall20],
        "class_recall_M18": [round(x, 6) for x in recall18],
        "class_recall_drops_vs_M18": [round(y-x, 6) for x,y in zip(recall20, recall18)],
        "by_pack": contexts,
        "target_used": False,
        "target_inference_performed": False,
        "production_go": False,
    }
    out = ROOT / "artifacts/m20_residual_humidity_gating_20261225/source_cv" / ("m20_partial_" + args.direction + "_summary.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
