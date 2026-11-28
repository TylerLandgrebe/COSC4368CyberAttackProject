import json
from pathlib import Path

import numpy as np
import pandas as pd

data = Path("data/processed")
out = data / "feature_ablation_cuda"
run = json.loads((out / "run.json").read_text())
original = json.loads((data / "training_cuda_with_test/run.json").read_text())
assert all(run["input_sha256"][f"data/processed/{name}"] == fingerprint
           for name, fingerprint in original["input_sha256"].items())
direct = pd.read_csv(out / "direct_test.csv")
direct_val = pd.read_csv(out / "direct_validation.csv")
gate = pd.read_csv(out / "gate_test.csv")
gate_val = pd.read_csv(out / "gate_validation.csv")
baseline_direct = direct.query("split == 'original' and feature_set == 'without_ids'").iloc[0]
prior_direct = pd.read_csv(data / "training_cuda_with_test/evaluation/test_metrics.csv")
prior_direct = prior_direct.query("model == 'xgboost_without_ids'").iloc[0]
np.testing.assert_allclose(baseline_direct["macro_f1"], prior_direct["macro_f1"], atol=1e-12)
assert baseline_direct["attacks_typed_correctly"] == prior_direct["attacks_classified_correctly"] == 30
assert baseline_direct["attacks_detected"] == prior_direct["attacks_detected"] == 52
assert baseline_direct["benign_flagged"] == prior_direct["benign_flagged_as_attack"] == 122
prior_gate = pd.read_csv("results/final/boosting_test_metrics.csv")
prior_gate = prior_gate.query("family == 'xgboost' and feature_set == 'without_ids'")
keys = ["split", "validation_budget"]
fields = ["max_depth", "threshold", "attacks_detected", "benign_flagged", "average_precision"]
pd.testing.assert_frame_equal(
    gate.query("feature_set == 'without_ids'").set_index(keys)[fields].sort_index(),
    prior_gate.set_index(keys)[fields].sort_index(),
)
assert len(direct_val) == 24 and len(gate_val) == 48
for keys, group in direct_val.groupby(["split", "feature_set"]):
    selected = group[group["selected"]]
    assert len(selected) == 1 and selected.iloc[0]["validation_macro_f1"] == group["validation_macro_f1"].max()
    result = direct.set_index(["split", "feature_set"]).loc[keys]
    assert result["max_depth"] == selected.iloc[0]["max_depth"]
for keys, group in gate_val.groupby(["split", "feature_set", "budget"]):
    selected = group[group["selected"]]
    assert len(selected) == 1 and (group["false_alarm_rate"] <= group["budget"]).all()
    result = gate.set_index(["split", "feature_set", "validation_budget"]).loc[keys]
    assert result["threshold"] == selected.iloc[0]["threshold"]
    assert result["max_depth"] == selected.iloc[0]["max_depth"]
    winner = group.sort_values(["recall", "false_alarm_rate", "average_precision"],
                               ascending=[False, True, False], kind="stable").iloc[0]
    assert result["max_depth"] == winner["max_depth"]
for table in [direct, gate]:
    assert (table["attack_predictions"] == table["attacks_detected"] + table["benign_flagged"]).all()
    np.testing.assert_allclose(table["recall"], table["attacks_detected"] / table["attack_rows"])
verification = {
    "historical_input_fingerprints_matched": 6,
    "original_direct_baseline_matched": True,
    "original_and_chronological_gate_baselines_matched": True,
    "direct_validation_candidates_checked": len(direct_val),
    "gate_validation_operating_points_checked": len(gate_val),
    "holdout_operating_points_checked": len(gate),
}
(out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")
print(verification)
for table, columns in [
    (direct, ["split", "feature_set", "max_depth", "macro_f1", "attacks_typed_correctly", "attack_rows",
              "attacks_detected", "attack_predictions", "benign_flagged", "benign_rows"]),
    (gate, ["split", "feature_set", "validation_budget", "max_depth", "attacks_detected",
            "attack_predictions", "benign_flagged", "roc_auc", "average_precision", "macro_f1"]),
]:
    print(table[columns].round(4).to_string(index=False))
print(pd.read_csv(out / "cardinality.csv").query("role == 'train'").to_string(index=False))
