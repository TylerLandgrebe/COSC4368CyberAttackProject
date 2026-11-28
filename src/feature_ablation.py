from __future__ import annotations

import hashlib
import json
import re
import warnings
from importlib.metadata import version
from ipaddress import IPv4Address, ip_address
from itertools import combinations
from pathlib import Path
from urllib.parse import urlsplit

import cupy as cp
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight

from prepare_data import _load_csv
from preprocessing import IDENTIFIERS
from train_detector import (
    FALSE_ALARM_BUDGETS, attack_scores, chronological_splits, detection_metrics,
    fit_binary_candidates, load_split, select_detectors,
)
from train_models import make_xgboost, tune_xgboost, verify_xgboost_cuda


DATA = Path("data/processed")
OUTPUT = DATA / "feature_ablation_cuda"
SOURCE = Path("data/raw/cybersecurity_dataset.csv")
URL_COLUMNS = ["url_host_kind", "url_host_depth", "url_path_depth", "url_path_leaf_shape"]
IP_COLUMNS = [f"{direction}_{field}" for direction in ("src", "dst") for field in ("first_octet", "scope")]
FEATURE_SETS = {
    "without_ids": (False, False),
    "url_structure": (True, False),
    "ipv4": (False, True),
    "url_and_ipv4": (True, True),
}


def url_structure(value):
    if pd.isna(value) or not str(value).strip():
        return ("missing",) * 4
    base = re.split(r"[?#]", str(value).strip(), maxsplit=1)[0]
    try:
        url = urlsplit(base)
        host = url.hostname
        if (url.netloc and not host) or (url.scheme and not host) or any(
            character.isspace() for character in url.netloc
        ):
            return ("malformed",) * 4
        _ = url.port
    except ValueError:
        return ("malformed",) * 4

    host_kind, host_depth = "relative", "none"
    if host:
        try:
            host_kind = f"ipv{ip_address(host).version}"
        except ValueError:
            labels = host.rstrip(".").split(".")
            if not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label) for label in labels):
                return ("malformed",) * 4
            host_kind = "dns"
            host_depth = str(min(len(labels), 4))
    segments = [segment for segment in url.path.split("/") if segment]
    leaf = segments[-1] if segments else ""
    shape = "empty"
    if leaf:
        if re.fullmatch(r"[0-9]+", leaf):
            shape = "numeric"
        elif re.fullmatch(r"[a-zA-Z]+", leaf):
            shape = "alphabetic"
        elif re.fullmatch(r"[a-zA-Z0-9]+", leaf):
            shape = "alphanumeric"
        else:
            shape = "other"
    return host_kind, host_depth, str(min(len(segments), 4)), shape


def ipv4_structure(value):
    if pd.isna(value) or not str(value).strip():
        return "missing", "missing"
    try:
        address = IPv4Address(str(value).strip())
    except ValueError:
        return "malformed", "malformed"
    if address.is_multicast:
        scope = "multicast"
    elif address.is_loopback or address.is_link_local:
        scope = "local"
    else:
        scope = "global" if address.is_global else "non_global"
    return str(address.packed[0]), scope


def enrich(features):
    structure = pd.DataFrame(features["url"].map(url_structure).tolist(),
                             index=features.index, columns=URL_COLUMNS)
    addresses = [
        pd.DataFrame(features[f"{direction}_ip"].map(ipv4_structure).tolist(),
                     index=features.index, columns=IP_COLUMNS[index:index + 2])
        for direction, index in (("src", 0), ("dst", 2))
    ]
    return pd.concat([features.drop(columns=IDENTIFIERS), structure, *addresses], axis=1)


def cardinality(split, enriched):
    train = enriched[0]
    for role, features in zip(("train", "validation", "test"), enriched):
        for column in ["url", *URL_COLUMNS, *IP_COLUMNS]:
            values = features[column]
            missing = values.isna() | values.eq("missing")
            counts = values[~missing].value_counts()
            known = train[column].dropna().unique()
            yield {
                "split": split, "role": role, "column": column, "rows": len(values),
                "unique_nonmissing": len(counts), "singleton_categories": int(counts.eq(1).sum()),
                "missing_rows": int(missing.sum()),
                "malformed_rows": int(values.eq("malformed").sum()),
                "rows_unseen_in_train": int((~missing & ~values.isin(known)).sum()),
            }


def checked_gate(labels, scores, threshold):
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    metrics = detection_metrics(labels, scores, threshold)
    precision, recall, _ = precision_recall_curve(labels, scores)
    np.testing.assert_allclose(metrics["average_precision"], -np.dot(np.diff(recall), precision[:-1]))
    ranks = pd.Series(scores).rank().to_numpy()
    positives, negatives = metrics["attack_rows"], metrics["benign_rows"]
    rank_auc = (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    auc = roc_auc_score(labels, scores)
    np.testing.assert_allclose(auc, rank_auc)
    return {
        **metrics, "roc_auc": auc, "attack_predictions": int((scores >= threshold).sum()),
        "macro_f1": f1_score(labels, scores >= threshold, average="macro", zero_division=0),
    }


def check_threshold(labels, scores, setting):
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ranked)), len(ranked) - 1]
    true_positives = np.cumsum(labels[order])[ends]
    false_positives = ends + 1 - true_positives
    feasible = false_positives / (~labels).sum() <= setting["budget"]
    best = np.flatnonzero(feasible)
    expected = np.nextafter(1.0, np.inf)
    if best.size and true_positives[best].max() > 0:
        expected = ranked[ends[best[true_positives[best].argmax()]]]
    assert setting["threshold"] == expected


def compare_variant(split, feature_set, features, labels, seed):
    train, validation, test = features
    train_labels, validation_labels, truth = labels
    classes = np.sort(train_labels.unique())
    encoded = np.searchsorted(classes, train_labels).astype(np.int32)
    weights = compute_sample_weight("balanced", encoded)
    direct, direct_validation = tune_xgboost(
        (train, encoded), (validation, validation_labels), classes, weights, cp.asarray, seed
    )
    direct_model = direct.named_steps["classifier"]
    predicted = classes[np.asarray(direct.predict(test), dtype=int).ravel()]
    verify_xgboost_cuda(direct_model)
    attacks = truth.ne("benign").to_numpy()
    flagged = predicted != "benign"
    detected = int((flagged & attacks).sum())
    common = {"split": split, "feature_set": feature_set}
    direct_result = {
        **common, "max_depth": direct_model.max_depth,
        "macro_f1": f1_score(truth, predicted, average="macro", zero_division=0),
        "attacks_typed_correctly": int((attacks & (predicted == truth.to_numpy())).sum()),
        "attacks_detected": detected, "attack_rows": int(attacks.sum()),
        "attack_predictions": int(flagged.sum()), "recall": detected / attacks.sum(),
        "benign_flagged": int((flagged & ~attacks).sum()), "benign_rows": int((~attacks).sum()),
    }
    candidates = ((f"xgboost_depth_{depth}", make_xgboost(depth, seed, cuda=True), None, [])
                  for depth in (2, 4, 6))
    binary_validation, models = [], {}
    validation_attacks = validation_labels.ne("benign").to_numpy()
    for name, model, points in fit_binary_candidates(
        (train, train_labels), (validation, validation_labels), candidates, cp.asarray
    ):
        classifier = model.named_steps["classifier"]
        verify_xgboost_cuda(classifier)
        scores = attack_scores(model, validation)
        models[name] = model
        for point in points:
            check_threshold(validation_attacks, scores, point)
            binary_validation.append({
                **common, **point, "max_depth": classifier.max_depth,
                **checked_gate(validation_attacks, scores, point["threshold"]),
            })

    selected = select_detectors(binary_validation)
    for row in binary_validation:
        row["selected"] = row in selected
    binary_test = []
    for point in selected:
        model = models[point["model"]]
        scores = attack_scores(model, test)
        verify_xgboost_cuda(model.named_steps["classifier"])
        binary_test.append({
            **common, "max_depth": point["max_depth"], "validation_budget": point["budget"],
            **checked_gate(attacks, scores, point["threshold"]),
        })
    return {
        "direct_validation": [{**common, **row} for row in direct_validation],
        "direct_test": [direct_result],
        "gate_validation": binary_validation, "gate_test": binary_test,
    }


def audit_splits(splits):
    split_hashes = []
    supports = {}
    for role, (features, labels) in zip(("train", "validation", "test"), splits):
        assert features.index.equals(labels.index) and labels.notna().all()
        assert len(labels.unique()) == 10 and "benign" in set(labels)
        hashes = set(pd.util.hash_pandas_object(features, index=False))
        assert len(hashes) == len(features)
        split_hashes.append(hashes)
        supports[role] = labels.value_counts().sort_index().to_dict()
    assert all(first.isdisjoint(second) for first, second in combinations(split_hashes, 2))
    return supports


def main():
    warnings.filterwarnings("error", message="(?is).*(falling back|mismatched devices|no visible gpu).*",
                            category=UserWarning)
    assert url_structure("https://example.test/a/123?ignored") == ("dns", "2", "2", "numeric")
    assert url_structure("https://example.test/a/123#ignored") == ("dns", "2", "2", "numeric")
    assert url_structure(None) == ("missing",) * 4
    assert url_structure("https://[") == ("malformed",) * 4
    assert ipv4_structure("10.3.2.1") == ("10", "non_global")
    assert ipv4_structure("999.3.2.1") == ("malformed", "malformed")
    assert ipv4_structure(None) == ("missing", "missing")
    summary_path = DATA / "data_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    raw = _load_csv(SOURCE)
    roles = ("train", "validation", "test")
    original = tuple(load_split(DATA, role) for role in roles)
    assert len(raw) == sum(len(labels) for _, labels in original)
    assert raw.duplicated().sum() == 0 and raw[["label", "attack_type"]].notna().all().all()
    pd.testing.assert_series_equal(
        raw["attack_type"].value_counts().sort_index(),
        pd.concat([labels for _, labels in original]).value_counts().sort_index(),
    )
    assert tuple(len(labels) for _, labels in original) == (7000, 1500, 1500)
    chronological = chronological_splits(*original[:2])
    timestamps = [pd.to_datetime(features["timestamp"], utc=True) for features, _ in chronological]
    assert all(first.max() < second.min() for first, second in zip(timestamps, timestamps[1:]))
    assert sum(map(len, timestamps)) == sum(len(labels) for _, labels in original[:2])

    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    print(f"Training on {device}", flush=True)
    inputs = [SOURCE, summary_path, *(DATA / f"{prefix}_{role}.csv"
                                     for prefix in ("X", "y") for role in roles)]
    metadata = {
        "device": device, "seed": summary["seed"], "gate_budgets": FALSE_ALARM_BUDGETS,
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost")},
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "class_support": {},
    }
    results = {key: [] for key in ("direct_validation", "direct_test", "gate_validation", "gate_test", "cardinality")}
    for split, partitions in (("original", original), ("chronological", chronological)):
        metadata["class_support"][split] = audit_splits(partitions)
        enriched = [enrich(features) for features, _ in partitions]
        results["cardinality"].extend(cardinality(split, enriched))
        labels = [labels for _, labels in partitions]
        for feature_set, (use_url, use_ip) in FEATURE_SETS.items():
            excluded = ([] if use_url else URL_COLUMNS) + (["url"] if use_url else [])
            if not use_ip:
                excluded += IP_COLUMNS
            features = [frame.drop(columns=excluded) for frame in enriched]
            if feature_set == "without_ids":
                for frame, (original_frame, _) in zip(features, partitions):
                    pd.testing.assert_frame_equal(frame, original_frame.drop(columns=IDENTIFIERS))
            for key, rows in compare_variant(split, feature_set, features, labels, summary["seed"]).items():
                results[key].extend(rows)
            print(f"Completed {split} / {feature_set}", flush=True)

    assert len(results["direct_test"]) == 8 and len(results["gate_test"]) == 16
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for key, rows in results.items():
        pd.DataFrame(rows).to_csv(OUTPUT / f"{key}.csv", index=False)
    (OUTPUT / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
