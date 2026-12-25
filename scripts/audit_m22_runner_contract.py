from pathlib import Path
import ast, json

root=Path(__file__).resolve().parents[1]
runner_path=root/"scripts/run_m22_source_cv.py"
model_path=root/"src/torch_native/m22_pack_class_balanced_loss.py"
base_model_path=root/"src/torch_native/m20_residual_humidity.py"
config_path=root/"configs/m22_pack_class_balanced_loss.json"
runner_text=runner_path.read_text(encoding="utf-8")
runner=ast.parse(runner_text)
model=ast.parse(model_path.read_text(encoding="utf-8"))
base_model=ast.parse(base_model_path.read_text(encoding="utf-8"))
config=json.loads(config_path.read_text(encoding="utf-8"))

calls=[
 node for node in ast.walk(runner)
 if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="train_m22"
]
forward_class=next(
 node for node in ast.walk(base_model)
 if isinstance(node,ast.ClassDef) and node.name=="ResidualHumidityGateMLP"
)
forward=next(
 node for node in forward_class.body
 if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name=="forward"
)
forward_args=[arg.arg for arg in forward.args.args]

def arg_string(call,index):
    return ast.unparse(call.args[index]) if len(call.args)>index else None

checks={
 "config_alpha_fixed_0p5": config["intervention"]["alpha"]==0.5,
 "config_72_outer_216_inner": config["source_cv"]["outer_metric_rows"]==72 and config["source_cv"]["expected_inner_metric_rows"]==216,
 "exactly_two_train_calls": len(calls)==2,
 "inner_train_uses_inner_train_pack_ids": any(arg_string(call,4)=="inner_train_pack_ids" for call in calls),
 "outer_train_uses_outer_train_pack_ids": any(arg_string(call,4)=="outer_train_pack_ids" for call in calls),
 "both_train_calls_bind_preregistered_alpha": all(
  any(keyword.arg=="alpha" and ast.unparse(keyword.value)=="pack_balance_alpha" for keyword in call.keywords)
  for call in calls
 ),
 "validation_pack_ids_not_passed": all(
  not any("validation" in ast.unparse(arg).lower() or "test" in ast.unparse(arg).lower() for arg in call.args)
  for call in calls
 ),
 "pack_not_in_model_forward": "pack_id" not in forward_args and "pack_ids" not in forward_args,
 "model_uses_m20_architecture_alias": "M22_ARCHITECTURE = M20_ARCHITECTURE" in model_path.read_text(encoding="utf-8"),
 "no_M21_modality_dropout": "modality_dropout_probability" not in runner_text and "validate_m21" not in runner_text,
 "train_weight_diagnostics_written": "m22_train_weight_diagnostics.csv" in runner_text,
 "weight_integrity_in_source_gate": "weight_diagnostics_integrity" in runner_text,
 "exact_M20_noninferiority_thresholds": 'expected_bacc_threshold = round(baseline_m20["mean_bacc"], 6)' in runner_text and 'expected_macro_threshold = round(baseline_m20["mean_macro_f1"], 6)' in runner_text,
 "M20_contexts_used_for_comparison": "baseline_contexts = summarize_contexts(m20_cv)" in runner_text,
 "target_never_opened_by_runner": not any(token in runner_text.lower() for token in ("target_features.csv","target_labels.csv","read_target")),
 "target_used_false_in_source_runner": '"target_used": False' in runner_text,
}
print(json.dumps({"checks":checks,"failed":[key for key,value in checks.items() if not value],"train_call_lines":[call.lineno for call in calls],"model_forward_args":forward_args},indent=2))
if not all(checks.values()):
    raise SystemExit("M22 runner contract audit failed")
