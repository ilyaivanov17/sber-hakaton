#!/usr/bin/env python3
"""Read-only EXP-028 decomposition from the actual run-bound EXP-025 metrics."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, statistics, sys
from collections import defaultdict
from pathlib import Path

PREREG = "experiments/exp028_source_oof_error_decomposition_preregistration.md"
PREREG_SHA = "f2c6648f4a406330112f121d5508de05f42e30bbea489a4ec166414b7940166a"
PACKS = ("Pack_1", "Pack_2", "Pack_3", "Pack_4")
SENSORS = ("A", "B")
SEEDS = (42, 43, 44)
DIRECTIONS = ("A_to_B", "B_to_A")
CLASSES = ("air", "Analyte_1", "Analyte_2", "Analyte_3", "Analyte_4", "Analyte_5", "Analyte_6")
EXPECTED_FULL_COUNTS = {
    ("Pack_1","A_to_B"):793, ("Pack_1","B_to_A"):793,
    ("Pack_2","A_to_B"):415, ("Pack_2","B_to_A"):411,
    ("Pack_3","A_to_B"):1025, ("Pack_3","B_to_A"):1025,
    ("Pack_4","A_to_B"):635, ("Pack_4","B_to_A"):634,
}
INPUTS = {
 "exp025_manifest": ("artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/run_manifest.json", "84083bbd0bd19f7dcbc788513000090ddbf2ecf1892914b541410eeb79acf0fa"),
 "exp025_preflight": ("artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/preflight_report.json", "37bafeada636ee6e547f33d9d75b28d212225e751b9d52c4cc04387b7a254a23"),
 "exp025_lock": ("artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/predictions_lock.json", "28a464eabbf278db464e78d24ef9d24784c4e21ab2f100101f8c36eeb3a14e5e"),
 "exp025_integrity": ("reports/exp025_registered_20261225/prediction_integrity_audit.json", "491687fa33b7b6ca8191ac3bdb9a1d194ae07391177db73ea88f254736d67e61"),
 "exp025_run_metrics": ("artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_run_metrics.csv", "711272491b6dd52a0a439cb4793721108c7a6f46dd53d1b029750fb493fe00cd"),
 "exp025_per_class": ("artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_per_class_metrics.csv", "69826e59fdd24eb763ab01fc7e296c5bd4c1c607f44bfaffd740cb22125b6b8e"),
 "exp025_summary": ("artifacts/exp025_pack_local_cross_sensor_pt005_registered_20261225/metrics/exp025_summary.json", "21931658a9bd6fc36c397037e77a590d06944563dc15cd597cd99aed949f44f3"),
 "exp026_manifest": ("artifacts/exp026_pack_local_same_sensor_pt005_registered_20261225/run_manifest.json", "2d309b5b69d5a0ff05c3cf168788319501177c8d06c86399e4f762b98836e80e"),
 "exp026_preflight": ("artifacts/exp026_pack_local_same_sensor_pt005_registered_20261225/preflight_report.json", "4b7362528ea553cfc1e3809c94e7bbe5bca0a15e5797d9cbfdc825ac9c87a529"),
 "exp026_lock": ("artifacts/exp026_pack_local_same_sensor_pt005_registered_20261225/predictions_lock.json", "116b626affc0efcfa1508fdbfecbc9aa3e8edc62c57459952155fa1414cc254e"),
 "exp026_integrity": ("reports/exp026_registered_20261225/prediction_integrity_audit.json", "43f7ba743def3fac07ef012130a2a3376939fd8c319349f1e41317ef553b282d"),
 "exp026_classes": ("reports/exp026_registered_20261225/per_class_sensor_shift_comparison.json", "a40e88b66867e54fe0a74b3f3c218976d7d5c0b212b938d1651c6edc0b12260d"),
 "exp027_pooled": ("reports/exp027_source_paired_shift_robust_20261227/aggregate_pooled_primary.csv", "9b326bf2027fc487c10173fee16663dd7d947c3a4e7d0abe225cfa4cfb37b728"),
 "exp027_by_date": ("reports/exp027_source_paired_shift_robust_20261227/aggregate_by_date_primary.csv", "bc35a7d5993b85b3800dbe18ad9af7d6f9077dccdbbefd311fb9551088407b51"),
 "exp027_summary": ("reports/exp027_source_paired_shift_robust_20261227/diagnostic_summary.json", "0a59cd54c53695efb9d2b1364da27ef979f4c5dad796596972e9582e86c44f05"),
}

class AuditError(RuntimeError): pass

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def read_json(path):
    try: d=json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError,json.JSONDecodeError) as e: raise AuditError(f"Cannot read {path}: {e}") from e
    if not isinstance(d,dict): raise AuditError(f"Expected JSON object: {path}")
    return d

def read_csv(path):
    with path.open("r",encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f))

def matrix(value, context):
    if not isinstance(value,list) or len(value)!=7: raise AuditError(f"{context}: expected 7x7 matrix")
    out=[]
    for row in value:
        if not isinstance(row,list) or len(row)!=7: raise AuditError(f"{context}: expected 7x7 matrix")
        if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in row): raise AuditError(f"{context}: invalid matrix count")
        out.append(row)
    return out

def add_matrices(items):
    if not items: raise AuditError("Cannot sum empty matrices")
    return [[sum(m[i][j] for m in items) for j in range(7)] for i in range(7)]

def support(m): return [sum(r) for r in m]
def recall(m,i): return m[i][i]/sum(m[i]) if sum(m[i]) else None
def bacc(m):
    rr=[recall(m,i) for i in range(7)]
    if any(v is None for v in rr): raise AuditError("Zero class support in BACC")
    return sum(rr)/7
def accuracy(m):
    n=sum(map(sum,m))
    return sum(m[i][i] for i in range(7))/n if n else None
def top_error(m,i):
    cells=[(m[i][j],j) for j in range(7) if j!=i]
    count,j=min(cells,key=lambda x:(-x[0],x[1]))
    total=sum(x[0] for x in cells)
    return (CLASSES[j],count,count/total) if total else (None,0,None)
def write_csv(path, rows):
    if not rows: raise AuditError(f"Refusing empty output {path.name}")
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for row in rows:
            w.writerow({k:("true" if v is True else "false" if v is False else "" if v is None else v) for k,v in row.items()})


def validate_inputs(root):
    prereg=root/PREREG
    if not prereg.is_file() or digest(prereg)!=PREREG_SHA: raise AuditError("EXP-028 amended preregistration SHA mismatch")
    payloads, hashes = {}, {"preregistration":PREREG_SHA}
    csv_data={}
    for key,(rel,expected) in INPUTS.items():
        p=root/rel
        if not p.is_file(): raise AuditError(f"Missing input: {rel}")
        actual=digest(p)
        if actual!=expected: raise AuditError(f"Input SHA mismatch: {rel}: {actual}")
        hashes[key]=actual
        if p.suffix.lower()==".json": payloads[key]=read_json(p)
        elif p.suffix.lower()==".csv": csv_data[key]=read_csv(p)
        else: raise AuditError(f"Unexpected registered input type: {rel}")

    m,pre,lock,audit=payloads["exp025_manifest"],payloads["exp025_preflight"],payloads["exp025_lock"],payloads["exp025_integrity"]
    if m.get("input_fingerprint")!="9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a": raise AuditError("Actual EXP-025 manifest fingerprint mismatch")
    if pre.get("input_fingerprint")!=m.get("input_fingerprint") or lock.get("input_fingerprint")!=m.get("input_fingerprint"): raise AuditError("EXP-025 manifest/preflight/lock fingerprints differ")
    prereg_sha=m.get("fingerprint_components",{}).get("preregistration_sha256")
    if prereg_sha!="3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684" or pre.get("fingerprint_components",{}).get("preregistration_sha256")!=prereg_sha: raise AuditError("Actual EXP-025 run is not bound to the restored 2,868-ID preregistration")
    if m.get("planned_runs")!=72 or m.get("outer_fold_count")!=12 or m.get("direction_count")!=2 or m.get("seed_count")!=3: raise AuditError("EXP-025 manifest run contract mismatch")
    if pre.get("planned_fit_count")!=72 or pre.get("outer_folds")!=12 or pre.get("outer_test_label_accessed") is not False: raise AuditError("EXP-025 preflight run contract mismatch")
    if not audit.get("passed") or audit.get("input_fingerprint")!=m.get("input_fingerprint") or audit.get("run_count")!=72 or audit.get("prediction_rows_actual")!=17193 or audit.get("target_labels_accessed") is not False or audit.get("errors")!=[]: raise AuditError("EXP-025 actual-run prediction integrity audit failed")
    if lock.get("prediction_file_count")!=72 or lock.get("prediction_row_count")!=17193 or len(lock.get("run_files",[]))!=72 or lock.get("target_labels_accessed") is not False: raise AuditError("EXP-025 prediction lock contract mismatch")

    summary=payloads["exp025_summary"]
    if summary.get("status")!="SCORED_DIAGNOSTIC" or summary.get("prediction_file_count")!=72 or summary.get("prediction_row_count")!=17193 or summary.get("scored_run_count")!=72 or summary.get("prediction_lock_sha256")!=audit.get("prediction_lock_sha256"): raise AuditError("EXP-025 actual run summary does not match prediction lock")
    if summary.get("target_data_or_labels_accessed") is not False: raise AuditError("EXP-025 summary reports Target access")
    run_rows=csv_data["exp025_run_metrics"]; class_rows=csv_data["exp025_per_class"]
    if len(run_rows)!=72 or len(class_rows)!=504: raise AuditError("EXP-025 actual aggregate CSV row counts must be 72 and 504")

    # Exact per-fold feature-ready cohort from actual run preflight.
    preflight_counts={}
    preflight_dates={}
    for r in pre.get("folds",[]):
        pack,day,direction=r["pack"],r["test_date"],r["direction"]
        if pack not in PACKS or direction not in DIRECTIONS: raise AuditError("Unexpected Pack/direction in EXP-025 preflight")
        src,dst=r["source_sensor"],r["test_sensor"]
        expected=(("A","B") if direction=="A_to_B" else ("B","A"))
        if (src,dst)!=expected: raise AuditError("EXP-025 preflight sensor/direction mismatch")
        if r["test_ids_manifest"]-r["test_ids_feature_ready"]!=r["test_ids_not_ready"]: raise AuditError("EXP-025 feature-readiness arithmetic mismatch")
        key=(pack,direction)
        preflight_counts[key]=preflight_counts.get(key,0)+int(r["test_ids_feature_ready"])
        preflight_dates[(pack,day,direction)]=int(r["test_ids_feature_ready"])
    if len(pre.get("folds",[]))!=24: raise AuditError("EXP-025 preflight must contain 24 date/direction fold records")
    if preflight_counts!=EXPECTED_FULL_COUNTS: raise AuditError(f"EXP-025 feature-ready cohort differs from frozen values: {preflight_counts}")

    run_ids=set()
    run_groups=defaultdict(list)
    per_class_lookup={}
    for r in class_rows:
        key=(r["run_id"],r["class_label"])
        if key in per_class_lookup: raise AuditError(f"Duplicate EXP-025 per-class metric: {key}")
        per_class_lookup[key]=r
    for r in run_rows:
        if r["pack"] not in PACKS or r["direction"] not in DIRECTIONS or int(r["seed"]) not in SEEDS: raise AuditError("Unexpected EXP-025 run row dimension")
        rid=r["run_id"]
        if rid in run_ids: raise AuditError(f"Duplicate EXP-025 run_id {rid}")
        run_ids.add(rid)
        mat=matrix(json.loads(r["confusion_matrix"]),rid)
        sup=json.loads(r["class_support"])
        n=int(r["n_test"])
        if len(sup)!=7 or support(mat)!=sup or sum(map(sum,mat))!=n or r["all_seven_true_classes_present"]!="True": raise AuditError(f"EXP-025 run confusion/support mismatch: {rid}")
        expected_n=preflight_dates.get((r["pack"],r["test_date"],r["direction"]))
        if expected_n!=n: raise AuditError(f"EXP-025 run count differs from actual preflight: {rid} n_test={n} expected={expected_n}")
        for i,label in enumerate(CLASSES):
            cr=per_class_lookup.get((rid,r["pack"]+"::"+label))
            if cr is None: raise AuditError(f"Missing per-class metric {rid}/{label}")
            if int(cr["support"])!=sup[i]: raise AuditError(f"Per-class support mismatch {rid}/{label}")
            if abs(float(cr["recall"])-mat[i][i]/sup[i])>1e-10: raise AuditError(f"Per-class recall mismatch {rid}/{label}")
        run_groups[(r["pack"],r["fold_id"],r["test_date"],r["direction"])].append(r)
    if len(run_ids)!=72 or len(run_groups)!=24 or set(run_ids)!={r["run_id"] for r in class_rows}: raise AuditError("EXP-025 run/class row coverage mismatch")
    for key,rs in run_groups.items():
        if sorted(int(r["seed"]) for r in rs)!=list(SEEDS): raise AuditError(f"Missing seed for fold group {key}")
        if len({int(r["n_test"]) for r in rs})!=1: raise AuditError(f"Seed TEST support differs in {key}")
    contexts=summary.get("pack_direction_contexts",[])
    if len(contexts)!=8 or sum(int(r["valid_run_count"]) for r in contexts)!=72: raise AuditError("EXP-025 actual summary must contain eight contexts and 72 valid runs")

    # Independently validate the Pack/direction scores reproduced from these exact run-level CSV rows.
    actual_contexts={}
    for pack in PACKS:
        for direction in DIRECTIONS:
            rr=[r for r in run_rows if r["pack"]==pack and r["direction"]==direction]
            actual_contexts[(pack,direction)]=statistics.mean(float(r["balanced_accuracy_7class"]) for r in rr)
    for c in contexts:
        key=(c["pack"],c["direction"])
        if key not in actual_contexts or len([r for r in run_rows if (r["pack"],r["direction"])==key])!=int(c["valid_run_count"]): raise AuditError(f"EXP-025 context cardinality mismatch: {key}")
        if abs(actual_contexts[key]-float(c["balanced_accuracy_mean"]))>1e-10: raise AuditError(f"EXP-025 context BACC does not reproduce: {key}")
    equal8=statistics.mean(actual_contexts.values())
    if abs(equal8-float(summary["equal_weight_mean_of_8_pack_direction_contexts_bacc"]))>1e-10: raise AuditError("EXP-025 equal-weight 8-context BACC mismatch")

    # EXP-026 uses its own independently registered same-sensor model run and common-ID confusion artifact.
    m2,pre2,lock2,audit2=payloads["exp026_manifest"],payloads["exp026_preflight"],payloads["exp026_lock"],payloads["exp026_integrity"]
    if m2.get("input_fingerprint")!="fe08b577d9165b85be8d67beb6283577834a4208c84312f4fb7501f07de5fda5": raise AuditError("EXP-026 run fingerprint mismatch")
    if pre2.get("input_fingerprint")!=m2.get("input_fingerprint") or lock2.get("input_fingerprint")!=m2.get("input_fingerprint"): raise AuditError("EXP-026 manifest/preflight/lock fingerprint mismatch")
    if not audit2.get("passed") or audit2.get("run_count")!=72 or audit2.get("prediction_rows_actual")!=17193 or audit2.get("target_labels_accessed") is not False: raise AuditError("EXP-026 actual-run integrity audit failed")
    contexts=payloads["exp026_classes"].get("contexts",{})
    expected_contexts={f"{p}|source_{sensor}" for p in PACKS for sensor in SENSORS}
    if set(contexts)!=expected_contexts: raise AuditError("EXP-026 must contain exactly eight Pack x source contexts")
    for key,c in contexts.items():
        if list(c.get("classes",{}).keys())!=list(CLASSES): raise AuditError(f"EXP-026 class order mismatch: {key}")
        x=matrix(c.get("cross_confusion_matrix"),key+" cross"); y=matrix(c.get("same_confusion_matrix"),key+" same")
        if sum(map(sum,x))!=c.get("n_scored_rows_across_seeds") or sum(map(sum,y))!=c.get("n_scored_rows_across_seeds") or support(x)!=support(y): raise AuditError(f"EXP-026 confusion denominator mismatch: {key}")

    d=payloads["exp027_summary"].get("primary_decision",{})
    if d.get("total_cells")!=112 or d.get("repeatable_cells")!=78: raise AuditError("EXP-027 frozen primary decision mismatch")
    if len(csv_data["exp027_pooled"])!=112: raise AuditError("EXP-027 pooled primary cell count mismatch")
    return payloads,csv_data,hashes,run_groups,per_class_lookup,actual_contexts,preflight_counts


def build_exp025(run_groups, per_class_lookup):
    fold_metrics, fold_classes, confusion_rows = [], [], []
    fold_matrices={}
    for key,rs in sorted(run_groups.items()):
        pack,fold_id,day,direction=key
        seed_rows=sorted(rs,key=lambda r:int(r["seed"]))
        mats=[matrix(json.loads(r["confusion_matrix"]),r["run_id"]) for r in seed_rows]
        total=add_matrices(mats)
        sup=support(total)
        if len(set(int(r["n_test"]) for r in seed_rows))!=1: raise AuditError(f"Seed TEST counts differ: {key}")
        n_unique=int(seed_rows[0]["n_test"])
        if sum(sup)!=3*n_unique: raise AuditError(f"Three-seed support total mismatch: {key}")
        if any(sup[i] % 3 for i in range(7)): raise AuditError(f"Class support is not repeatable across 3 seeds: {key}")
        baccs=[float(r["balanced_accuracy_7class"]) for r in seed_rows]
        macro_f1s=[float(r["macro_f1_7class"]) for r in seed_rows]
        fold_matrices[key]=total
        fold_metrics.append({
            "pack":pack,"fold_id":fold_id,"test_date":day,"direction":direction,
            "unique_test_measurements":n_unique,"prediction_rows_across_3_seeds":sum(sup),
            "seed_count":3,"cross_bacc_pooled_from_confusion":bacc(total),
            "cross_bacc_mean_seed":statistics.mean(baccs),
            "cross_bacc_seed_stdev":statistics.stdev(baccs),
            "cross_bacc_seed_min":min(baccs),"cross_bacc_seed_max":max(baccs),
            "cross_accuracy_pooled":accuracy(total),
            "macro_f1_mean_seed":statistics.mean(macro_f1s),
        })
        for i,label in enumerate(CLASSES):
            dest,dest_count,dest_share=top_error(total,i)
            seed_recalls=[]
            for rr in seed_rows:
                q=per_class_lookup[(rr["run_id"],pack+"::"+label)]
                seed_recalls.append(float(q["recall"]))
            fold_classes.append({
                "pack":pack,"fold_id":fold_id,"test_date":day,"direction":direction,
                "true_class":label,"class_index":i,
                "unique_class_support":sup[i]//3,"prediction_support_across_3_seeds":sup[i],
                "cross_correct_across_3_seeds":total[i][i],
                "cross_errors_across_3_seeds":sup[i]-total[i][i],
                "cross_pooled_recall":recall(total,i),
                "cross_mean_seed_recall":statistics.mean(seed_recalls),
                "cross_seed_recall_stdev":statistics.stdev(seed_recalls),
                "cross_top_error_destination":dest,"cross_top_error_count":dest_count,
                "cross_top_error_share":dest_share,
            })
        for i,tlabel in enumerate(CLASSES):
            for j,plabel in enumerate(CLASSES):
                confusion_rows.append({
                    "pack":pack,"fold_id":fold_id,"test_date":day,"direction":direction,
                    "true_class":tlabel,"predicted_class":plabel,
                    "cross_count_across_3_seeds":total[i][j],
                    "cross_rate_within_true_class":total[i][j]/sup[i],
                    "is_error":i!=j,
                })

    # Aggregate across dates, keeping each Pack/direction/class independent.
    pack_summary=[]
    for pack in PACKS:
        for direction in DIRECTIONS:
            groups=sorted((k,m) for k,m in fold_matrices.items() if k[0]==pack and k[3]==direction)
            if not groups: raise AuditError(f"No fold matrices for {pack}/{direction}")
            matrices=[m for _,m in groups]
            pooled=add_matrices(matrices)
            sup=support(pooled)
            for i,label in enumerate(CLASSES):
                date_recalls=[recall(m,i) for m in matrices]
                seed_recalls=[]
                for (p,fold_id,day,dr),m in groups:
                    # per_class metrics contain the three independent seed recalls for each fold.
                    for run in run_groups[(p,fold_id,day,dr)]:
                        seed_recalls.append(float(per_class_lookup[(run["run_id"],p+"::"+label)]["recall"]))
                dest,dest_count,dest_share=top_error(pooled,i)
                pack_summary.append({
                    "pack":pack,"direction":direction,"true_class":label,"class_index":i,
                    "date_fold_count":len(groups),
                    "unique_measurement_support":sup[i]//3,
                    "prediction_support_across_3_seeds":sup[i],
                    "cross_correct_across_3_seeds":pooled[i][i],
                    "cross_errors_across_3_seeds":sup[i]-pooled[i][i],
                    "cross_pooled_recall":recall(pooled,i),
                    "cross_mean_date_fold_recall":statistics.mean(date_recalls),
                    "cross_mean_seed_recall":statistics.mean(seed_recalls),
                    "date_folds_with_recall_below_0_10":sum(x<0.10 for x in date_recalls),
                    "cross_top_error_destination":dest,"cross_top_error_count":dest_count,
                    "cross_top_error_share":dest_share,
                })
    if (len(fold_metrics),len(fold_classes),len(confusion_rows),len(pack_summary))!=(24,168,1176,56):
        raise AuditError("EXP-025 output cardinality mismatch")
    return fold_metrics,fold_classes,pack_summary,confusion_rows,fold_matrices

def build_exp026(payload, fold_matrices, run_groups):
    rows, reconciliation=[],[]
    contexts=payload["contexts"]
    for pack in PACKS:
        for direction in DIRECTIONS:
            sensor=direction.split("_to_")[0]
            key=f"{pack}|source_{sensor}"
            ctx=contexts[key]
            cross=matrix(ctx["cross_confusion_matrix"],key+" cross")
            same=matrix(ctx["same_confusion_matrix"],key+" same")
            if support(cross)!=support(same): raise AuditError(f"EXP-026 cross/same support differs: {key}")
            if any(v%3 for v in support(cross)): raise AuditError(f"EXP-026 common supports are not 3-seed counts: {key}")
            full=add_matrices([m for (p,_f,_d,dr),m in fold_matrices.items() if p==pack and dr==direction])
            difference=[[full[i][j]-cross[i][j] for j in range(7)] for i in range(7)]
            if any(v<0 for row in difference for v in row): raise AuditError(f"EXP-026 common confusion exceeds full EXP-025 count: {key}")
            full_unique=sum(support(full))//3
            common_unique=int(ctx["n_scored_rows_across_seeds"])//3
            excluded=full_unique-common_unique
            diff_total=sum(map(sum,difference))
            if diff_total!=excluded*3: raise AuditError(f"EXP-026 common/full matrix difference does not equal excluded IDs x 3 seeds: {key}")
            expected_excluded={("Pack_2","A_to_B"):4,("Pack_4","A_to_B"):1}.get((pack,direction),0)
            if excluded!=expected_excluded: raise AuditError(f"Unexpected one-sided TEST cohort difference {key}: {excluded}")
            reconciliation.append({
                "pack":pack,"direction":direction,
                "full_EXP025_feature_ready_measurements":full_unique,
                "EXP026_common_id_measurements":common_unique,
                "one_sided_full_cohort_excluded":excluded,
                "full_cross_prediction_rows":sum(map(sum,full)),
                "common_cross_prediction_rows":sum(map(sum,cross)),
                "difference_rows_across_3_seeds":diff_total,
                "common_cross_matrix_is_subset_of_actual_EXP025":True,
            })
            for i,label in enumerate(CLASSES):
                xd,xn,xshare=top_error(cross,i); yd,yn,yshare=top_error(same,i)
                sup=support(cross)[i]
                rows.append({
                    "pack":pack,"direction":direction,"true_class":label,"class_index":i,
                    "unique_common_id_support":sup//3,"prediction_support_across_3_seeds":sup,
                    "cross_correct":cross[i][i],"cross_errors":sup-cross[i][i],
                    "cross_recall":recall(cross,i),
                    "same_correct":same[i][i],"same_errors":sup-same[i][i],
                    "same_recall":recall(same,i),
                    "cross_minus_same_recall":recall(cross,i)-recall(same,i),
                    "cross_top_error_destination":xd,"cross_top_error_count":xn,"cross_top_error_share":xshare,
                    "same_top_error_destination":yd,"same_top_error_count":yn,"same_top_error_share":yshare,
                    "common_cohort_unique_measurements":common_unique,
                })
    if len(rows)!=56 or len(reconciliation)!=8: raise AuditError("EXP-026 common-ID output cardinality mismatch")
    if sum(r["EXP026_common_id_measurements"] for r in reconciliation if r["direction"]=="A_to_B")!=2863: raise AuditError("EXP-026 unique common cohort total differs from 2,863")
    return rows,reconciliation

def build_shift_overlay(pack_summary,exp026_rows,pooled_rows):
    shifts={}
    for r in pooled_rows:
        if r.get("region")!="primary_ge_200c": raise AuditError("EXP-027 input includes non-primary region")
        pack,label=r["pack"],r["class_label"]
        prefix=pack+"::"
        if not label.startswith(prefix): raise AuditError(f"EXP-027 class label is not Pack-scoped: {label}")
        local=label[len(prefix):]
        key=(pack,local,r["leg"],r["channel"])
        if pack not in PACKS or local not in CLASSES or key in shifts: raise AuditError(f"Invalid/duplicate EXP-027 cell: {key}")
        shifts[key]=r
    expected={(p,c,l,ch) for p in PACKS for c in CLASSES for l in ("heating","cooling") for ch in ("R1","R2")}
    if set(shifts)!=expected: raise AuditError("EXP-027 primary grid must contain 112 Pack/class/leg/channel cells")
    e26={(r["pack"],r["direction"],r["true_class"]):r for r in exp026_rows}
    out=[]
    for r in pack_summary:
        cmp=e26[(r["pack"],r["direction"],r["true_class"])]
        for leg in ("heating","cooling"):
            for channel in ("R1","R2"):
                sh=shifts[(r["pack"],r["true_class"],leg,channel)]
                out.append({
                    **r,
                    "exp026_common_cross_recall":cmp["cross_recall"],
                    "exp026_common_same_recall":cmp["same_recall"],
                    "exp026_common_cross_minus_same":cmp["cross_minus_same_recall"],
                    "exp026_common_unique_support":cmp["unique_common_id_support"],
                    "shift_leg":leg,"shift_channel":channel,
                    "exp027_eligible_pairs":int(sh["eligible_pairs"]),
                    "exp027_coverage_pct_of_expected":float(sh["coverage_pct_of_expected"]),
                    "exp027_median_A_minus_B":float(sh["median_delta_A_minus_B"]),
                    "exp027_robust_standardized_effect":float(sh["robust_standardized_effect"]),
                    "exp027_repeatable":sh["repeatable_shift_supported"].strip().lower()=="true",
                })
    if len(out)!=224: raise AuditError("EXP-027 overlay row count must be 224")
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir",type=Path,default=None)
    args=parser.parse_args()
    root=args.repo_root.resolve()
    out=(args.output_dir or root/"reports/exp028_source_oof_error_decomposition_final_20261227").resolve()
    if out.exists() and any(out.iterdir()): raise AuditError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True,exist_ok=True)

    payloads,csv_data,input_hashes,run_groups,pc_lookup,context_bacc,full_counts=validate_inputs(root)
    fold_metrics,fold_classes,pack_summary,confusion_rows,fold_matrices=build_exp025(run_groups,pc_lookup)
    e26,reconciliation=build_exp026(payloads["exp026_classes"],fold_matrices,run_groups)
    e27=build_shift_overlay(pack_summary,e26,csv_data["exp027_pooled"])

    # Context BACC is the official recorded mean across the three seeds and date-fold runs.
    recorded_contexts={(r["pack"],r["direction"]):r for r in payloads["exp025_summary"]["pack_direction_contexts"]}
    context_summary=[]
    for pack in PACKS:
        for direction in DIRECTIONS:
            ff=[r for r in fold_metrics if r["pack"]==pack and r["direction"]==direction]
            pp=[r for r in pack_summary if r["pack"]==pack and r["direction"]==direction]
            recorded=recorded_contexts[(pack,direction)]
            run_mean=statistics.mean(float(r["cross_bacc_mean_seed"]) for r in ff)
            if abs(run_mean-float(recorded["balanced_accuracy_mean"]))>1e-10:
                raise AuditError(f"EXP-025 context BACC mismatch: {pack}/{direction}")
            context_summary.append({
                "pack":pack,"direction":direction,"date_fold_count":len(ff),
                "run_count":int(recorded["valid_run_count"]),
                "unique_test_measurements":sum(int(r["unique_test_measurements"]) for r in ff),
                "mean_run_bacc_across_folds_seeds":run_mean,
                "mean_fold_pooled_confusion_bacc":statistics.mean(float(r["cross_bacc_pooled_from_confusion"]) for r in ff),
                "bacc_from_all_fold_confusion_counts":statistics.mean(float(r["cross_pooled_recall"]) for r in pp),
                "macro_f1_mean_over_runs":statistics.mean(float(r["macro_f1_mean_seed"]) for r in ff),
            })
    equal_context_mean=statistics.mean(float(r["mean_run_bacc_across_folds_seeds"]) for r in context_summary)
    all_run_mean=statistics.mean(float(r["cross_bacc_mean_seed"]) for r in fold_metrics for _ in range(3))
    if abs(equal_context_mean-float(payloads["exp025_summary"]["equal_weight_mean_of_8_pack_direction_contexts_bacc"]))>1e-10:
        raise AuditError("EXP-025 equal-weight eight-context summary does not reproduce")
    if abs(all_run_mean-float(payloads["exp025_summary"]["mean_across_valid_run_rows_bacc"]))>1e-10:
        raise AuditError("EXP-025 mean across 72 run BACC does not reproduce")

    outputs={
        "pack_direction_bacc_summary.csv":context_summary,
        "fold_direction_metrics.csv":fold_metrics,
        "fold_direction_class_metrics.csv":fold_classes,
        "pack_direction_class_summary.csv":pack_summary,
        "pack_direction_confusion_destinations.csv":confusion_rows,
        "exp026_common_id_class_metrics.csv":e26,
        "exp026_cohort_reconciliation.csv":reconciliation,
        "exp027_shift_overlay.csv":e27,
    }
    for name,rows in outputs.items(): write_csv(out/name,rows)

    summary=payloads["exp025_summary"]
    integrity={
        "experiment_id":"EXP-028",
        "status":"COMPLETED_READ_ONLY_RUNBOUND_AGGREGATE_DECOMPOSITION",
        "preregistration":PREREG,
        "preregistration_sha256":PREREG_SHA,
        "input_sha256":input_hashes,
        "exp025_actual_run": {
            "input_fingerprint":"9cd68e79f8336f492ed06c94d00fc528af338356d729c8eef5aeb11a8ddc637a",
            "run_bound_preregistration_sha256":"3dfa7feb67b53557543a289fd7054ed5948b3a95178f08a721c9732ee1244684",
            "prediction_files":72,"prediction_rows":17193,"run_metric_rows":72,"per_class_metric_rows":504,
            "equal_weight_8_context_BACC":summary["equal_weight_mean_of_8_pack_direction_contexts_bacc"],
            "mean_run_BACC":summary["mean_across_valid_run_rows_bacc"],
            "reproduced_equal_weight_context_BACC":equal_context_mean,
            "reproduced_mean_run_BACC":all_run_mean,
            "full_ready_measurements_by_pack_direction":{f"{p}|{d}":n for (p,d),n in full_counts.items()},
        },
        "exp026_common_id_comparison": {
            "unique_source_ids":2863,
            "one_sided_full_cohort_exclusions":{f"{r['pack']}|{r['direction']}":r["one_sided_full_cohort_excluded"] for r in reconciliation},
            "interpretation":"Cross and same matrices are compared on the declared matched common-ID intersection; full EXP-025 cross OOF cohorts are reported separately."
        },
        "row_counts":{
            "exp025_run_rows_consumed":72,
            "exp025_per_class_rows_consumed":504,
            "exp025_fold_direction_metrics":len(fold_metrics),
            "exp025_fold_direction_class_metrics":len(fold_classes),
            "exp025_pack_direction_class_summary":len(pack_summary),
            "exp025_confusion_cells":len(confusion_rows),
            "exp025_pack_direction_bacc_summary":len(context_summary),
            "exp026_common_id_class_metrics":len(e26),
            "exp026_cohort_reconciliation":len(reconciliation),
            "exp027_shift_overlay":len(e27),
        },
        "validation":{
            "EXP025_actual_run_manifest_preflight_lock_and_prediction_audit_match":True,
            "EXP025_actual_run_is_bound_to_original_2868_id_preregistration":True,
            "EXP025_72_run_metrics_and_504_class_rows_validated":True,
            "EXP025_all_matrices_7x7_and_supports_match_per_class_metrics":True,
            "EXP025_date_fold_seed_groups_complete":True,
            "EXP025_preflight_feature_ready_counts_match_run_metrics":True,
            "EXP025_actual_summary_equal_weight_BACC_reproduced":True,
            "EXP026_actual_run_prediction_integrity_passed":True,
            "EXP026_eight_common_id_contexts_match_class_contract":True,
            "EXP026_cross_matrices_are_verified_subsets_of_EXP025_full_cross_matrices":True,
            "EXP027_all_112_primary_shift_cells_present":True,
        },
        "class_order":list(CLASSES),
        "packs_kept_separate":list(PACKS),
        "scope":{
            "sample_level_prediction_files_read":False,
            "sample_ids_read_or_written":False,
            "aggregate_run_metrics_read":True,
            "aggregate_per_class_metrics_read":True,
            "prediction_lock_metadata_read":True,
            "raw_csv_read":False,"cache_read_or_rebuilt":False,"checkpoints_read":False,
            "training":False,"inference":False,"target_access":"none",
            "calibration_or_transform_fit":False,"threshold_or_model_selection":False,
            "cross_pack_class_pooling":False,"causal_claim_from_shift_overlay":False,
        },
        "output_sha256":{name:digest(out/name) for name in outputs},
        "superseded_first_pass":{
            "output_dir":"reports/exp028_source_oof_error_decomposition_20261227",
            "status":"INVALID_INPUT_SELECTION_SUPERSEDED",
            "reason":"The first pass consumed a summary from a distinct 2,867-ID lineage (fingerprint 5cd080..., preregistration SHA 174b8b80...). Its companion preflight marks preflight_only=true/training_performed=false while the summary claims training_performed=true and 72 completed fits. This status conflict is unresolved and the lineage does not match the actual 2,868-ID run manifest; do not attribute its metrics to the actual run."
        }
    }
    (out/"integrity_summary.json").write_text(json.dumps(integrity,ensure_ascii=False,indent=2)+"\n",encoding="utf-8",newline="\n")
    print(json.dumps({
        "status":integrity["status"],"output_dir":str(out),
        "row_counts":integrity["row_counts"],
        "exp025_actual_run":integrity["exp025_actual_run"],
        "exp026_common_id_comparison":integrity["exp026_common_id_comparison"],
        "integrity_summary_sha256":digest(out/"integrity_summary.json"),
        "scope":integrity["scope"]
    },ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    except (AuditError,OSError,ValueError,KeyError,TypeError) as exc:
        print(f"EXP-028 ERROR: {exc}",file=sys.stderr)
        raise SystemExit(2)
