from __future__ import annotations
import hashlib, json, py_compile, csv
from pathlib import Path

root=Path(__file__).resolve().parents[1]
cfg_path=root/"configs/m22_pack_class_balanced_loss.json"
note_path=root/"experiments/exp022_pack_class_balanced_loss.md"
script_path=root/"scripts/analyze_m22_pack_class_balance.py"
summary_path=root/"artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic/source_pack_class_balance_summary.json"
out_dir=summary_path.parent
cfg=json.loads(cfg_path.read_text(encoding="utf-8"))
summary=json.loads(summary_path.read_text(encoding="utf-8"))

assert cfg["schema"]=="m22_source_only_sqrt_pack_class_balanced_loss_v1"
assert cfg["intervention"]["alpha"]==0.5
assert cfg["source_cv"]["outer_metric_rows"]==72
assert cfg["source_cv"]["expected_inner_metric_rows"]==216
assert cfg["source_cv"]["aggregation"]["global_source_means"].startswith("equal-weight")
assert cfg["source_gate"]["mean_bacc_min"]==0.590809
assert cfg["source_gate"]["mean_macro_f1_min"]==0.561899
assert cfg["source_smoke_completed"] is True
assert cfg["no_full_nested_training_started"] is True
assert cfg["no_target_data_or_labels_accessed"] is True
assert cfg["production_changed"] is False
assert summary["status"]=="diagnostic_only_no_training"
assert summary["target_used"] is False
assert summary["target_features_or_labels_accessed"] is False
assert summary["tested_fixed_alpha"]==0.5
assert summary["total_train_partitions_audited"]==96
assert summary["outer_train_partitions"]==24
assert summary["inner_train_partitions"]==72
assert summary["partition_envelope"]["minimum_active_pack_count"]>=3
assert summary["partition_envelope"]["minimum_cell_count"]==4
assert summary["partition_envelope"]["maximum_weight_ratio"]<6.238
assert summary["partition_envelope"]["maximum_class_total_mass_spread"]<1e-9
assert summary["source_gate_checks"]["m20_source_gate_pass"] is True
assert summary["source_gate_checks"]["m20_target_used_false"] is True
for direction in ("A_to_B","B_to_A"):
    shares=summary["overall_source_pack_contribution_comparison"][direction]["alpha_0p5_weighted_share"]
    assert abs(sum(shares.values())-1.0)<1e-10
    classes={r["class"] for r in csv.DictReader(
        (out_dir/"source_pack_class_counts.csv").open(encoding="utf-8-sig",newline="")
    ) if r["direction"]==direction}
    assert len(classes)==7

py_compile.compile(str(script_path),doraise=True)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

hashes={
 "m22_config":sha(cfg_path),
 "m22_experiment_note":sha(note_path),
 "m22_precheck_script":sha(script_path),
 "source_pack_class_balance_summary":sha(summary_path),
 "source_pack_class_counts":sha(out_dir/"source_pack_class_counts.csv"),
 "training_partition_weight_envelope":sha(out_dir/"training_partition_weight_envelope.csv"),
 "M18_humidity_features":sha(root/"artifacts/m18_optional_humidity_transfer_20261224_nested_cv/humidity/humidity_features.csv"),
}
expected_humidity=cfg["feature_contract"]["humidity"].split("SHA-256 ")[1]
assert hashes["M18_humidity_features"]==expected_humidity

a=summary["overall_source_pack_contribution_comparison"]
env=summary["partition_envelope"]
lines=[
"# M22 source-only Pack×class balance precheck",
"",
"**Status:** PASS — design diagnostics only; no M22 implementation or training.",
"**Target:** no target features, statistics or labels accessed.",
"**Production:** unchanged.",
"",
"## Purpose",
"",
"Check the fixed square-root Pack×class loss-weight formula against the actual M13 source pools and every training partition in the unchanged nested source protocol before registering M22. No model was fitted and no prediction metrics were consulted for weight selection.",
"",
"## Source Pack contribution",
"",
"| Direction | Pack | Unweighted sample share | Alpha=0.5 weighted objective share |",
"|---|---|---:|---:|",
]
for d,label in (("A_to_B","A→B"),("B_to_A","B→A")):
    for pk in ("Pack_1","Pack_2","Pack_3","Pack_4"):
        v=a[d]
        lines.append(f"| {label} | {pk} | {v['sample_share'][pk]:.2%} | {v['alpha_0p5_weighted_share'][pk]:.2%} |")
lines += [
"",
"## Training-partition audit",
"",
"- Outer TRAIN partitions audited: 24.",
"- Inner TRAIN partitions audited: 72.",
"- Total partitions: 96.",
"- All seven canonical classes occur in every TRAIN partition.",
"- Four inner TRAIN partitions have some absent Pack×class cells because a complete Pack is held in that inner fold's validation groups; the loss formula uses active Packs per class from that TRAIN partition only.",
f"- Minimum active Packs per class: {env['minimum_active_pack_count']}.",
f"- Minimum non-empty Pack×class support: {env['minimum_cell_count']} samples.",
f"- Maximum sample-weight max/min ratio under alpha=0.5: {env['maximum_weight_ratio']:.6f}.",
f"- Minimum sample-weight max/min ratio: {env['minimum_weight_ratio']:.6f}.",
f"- Maximum spread in total class weight mass across classes/partitions: {env['maximum_class_total_mass_spread']:.3e}.",
"- Per-partition assertions confirm mean sample weight = 1 and total weight mass per class = N/7.",
"",
"## Formula fixed in the preregistration",
"",
"w_i = (N/7) * n_pack,class(i)^(-1/2) / sum_{q in active_Packs(class_i)} sqrt(n_q,class_i)",
"",
"Each source TRAIN partition recomputes these weights from its own labels and Pack group metadata. Inner validation and outer TEST records do not enter the weight calculation. Pack is never passed to the predictive model as a feature.",
"",
"Exact equal-cell weighting (alpha=1) was rejected before implementation: its observed max/min sample-weight ratio reached 31.25 because some nested inner TRAIN partitions have absent Pack×class cells. The fixed alpha=0.5 reduces the maximum ratio to 6.237; no alpha sweep is allowed.",
"",
"## Decision",
"",
"Precheck PASS. This supports preregistration of one M22 weighted-loss hypothesis; it does not demonstrate a performance gain. The next step is isolated implementation and unit tests, then a bounded source-only smoke. Full nested Source CV remains blocked until those checks pass.",
"",
"## Reproducibility",
"",
"- Script: scripts/analyze_m22_pack_class_balance.py.",
"- Summary: artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic/source_pack_class_balance_summary.json.",
"- Input hashes are embedded in that summary.",
"",
"### SHA-256",
"",
]
for name,value in hashes.items():
    lines.append(f"- {name}: {value}")
report=out_dir/"SOURCE_PRECHECK_REPORT.md"
report.write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
hashes["source_precheck_report"]=sha(report)

print(json.dumps({
 "status":"PASS",
 "source_train_partitions":96,
 "target_used":False,
 "m22_training_started":False,
 "alpha":0.5,
 "maximum_weight_ratio":env["maximum_weight_ratio"],
 "minimum_active_pack_count":env["minimum_active_pack_count"],
 "humidity_hash_verified":True,
 "sha256":hashes,
 "report":str(report.relative_to(root))
},indent=2,ensure_ascii=False))
