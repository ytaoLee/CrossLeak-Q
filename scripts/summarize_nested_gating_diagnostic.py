"""Recompute paired gating tables and verify lightweight evidence, without fitting."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "verification_artifacts" / "nested_gating"
ARMS = ("Two-Stage Current", "Strict Nested-OOF Gate")
METRICS = ("w_dyn", "static_nll", "gated_nll", "Acc_delta", "Static_Acc_delta",
           "Full_minus_Static_delta_pp", "Acc_global", "Brier", "ECE",
           "Full_minus_Static_global_pp")
PAIRED = ("Delta_w_dyn", "Delta_Full_minus_Static_delta_pp", "Delta_Acc_global_pp",
          "Delta_Brier", "Delta_ECE")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sample_stat(values):
    values = list(values)
    assert values and all(math.isfinite(value) for value in values)
    return {"mean": statistics.mean(values), "std": statistics.stdev(values), "n": len(values)}


def load_records(folder):
    metadata = read_json(folder / "metadata.json")
    rows = read_csv(folder / "per_seed" / "paired_metrics.csv")
    expected = set(itertools.product(metadata["datasets"], metadata["seeds"], metadata["update_intervals"]))
    found = [(row["dataset"], int(row["seed"]), int(row["T"])) for row in rows]
    assert set(found) == expected and len(found) == len(expected) == 45
    records = []
    for row in rows:
        for key in ("fold_isolation_pass", "counterfactual_labels_pass", "inner_subfold_exclusion_pass",
                    "shared_input_pass", "shared_final_experts_pass", "inactive_static_equality_pass"):
            assert row[key] == "1", (row["dataset"], key)
        assert int(row["strict_folds"]) == int(row["counterfactual_refits"]) == 12
        assert int(row["inner_subfolds"]) == 36 and int(row["shared_expert_contexts"]) == 4
        assert row["current_input_sha256"] == row["strict_input_sha256"]
        arms = {
            arm: {key: float(row[prefix + key]) for key in METRICS}
            for prefix, arm in zip(("current_", "strict_"), ARMS)
        }
        first, second = (arms[arm] for arm in ARMS)
        paired = dict(zip(PAIRED, (
            second["w_dyn"] - first["w_dyn"],
            second["Full_minus_Static_delta_pp"] - first["Full_minus_Static_delta_pp"],
            100 * (second["Acc_global"] - first["Acc_global"]),
            second["Brier"] - first["Brier"], second["ECE"] - first["ECE"],
        )))
        for key, value in paired.items():
            assert value == float(row["paired_" + key]), key
        records.append({"dataset": row["dataset"], "seed": int(row["seed"]), "T": int(row["T"]),
                        "arms": arms, "paired": paired})
    return metadata, records


def aggregate(metadata, records):
    core, paired = [], []
    scopes = [*metadata["datasets"], "Macro-3"]
    for interval in metadata["update_intervals"]:
        for scope in scopes:
            rows = [row for row in records if row["T"] == interval
                    and (scope == "Macro-3" or row["dataset"] == scope)]
            for arm in ARMS:
                seed_means = [{key: statistics.mean(row["arms"][arm][key] for row in rows if row["seed"] == seed)
                               for key in METRICS} for seed in metadata["seeds"]]
                core.append({"T": interval, "dataset": scope, "arm": arm,
                             "stats": {key: sample_stat(value[key] for value in seed_means) for key in METRICS},
                             "nonzero": sum(row["arms"][arm]["w_dyn"] > 1e-8 for row in rows), "cases": len(rows)})
            seed_means = [{key: statistics.mean(row["paired"][key] for row in rows if row["seed"] == seed)
                           for key in PAIRED} for seed in metadata["seeds"]]
            paired.append({"T": interval, "dataset": scope,
                           "stats": {key: sample_stat(value[key] for value in seed_means) for key in PAIRED}})
    return {"core": core, "paired": paired}


def statistics_fingerprint(result):
    # Include every unrounded mean, sample SD and paired difference.
    return digest({
        "core": [{key: row[key] for key in ("T", "dataset", "arm", "stats")} for row in result["core"]],
        "paired": result["paired"],
    })


def report(metadata, result):
    lines = ["Nested-OOF Gating Diagnostic: Recomputed Tables", "",
             "SR-DSSE; N=5000; seeds=42..46; T in {1,4,8}; 1 worker / 1 numerical thread.",
             "All summaries are five-seed mean +/- sample SD (ddof=1).",
             "Macro-3 averages datasets within each seed before computing sample SD.",
             "Acc is percent; differences are percentage points. Brier and ECE retain their unit scale.",
             "Paired differences are Strict minus Current. Nonzero means w_dyn > 1e-8.",
             "NLL uses each arm's own delta-active gate-training inputs, excluding the weight penalty.", "",
             "Validation | Passed/Total", "Protected input/evaluation pairs | 45/45",
             "Direct Current replay matches | 45/45", "Shared final expert contexts | 180/180",
             "Strict fold label-isolation checks | 540/540", "Counterfactual label refits | 540/540",
             "Nested static subfold exclusions | 1620/1620", "Inactive equals shared Static | 45/45"]

    def fmt(value, scale=1, scientific=False):
        spec = ".8e" if scientific else ".6f"
        return format(scale * value["mean"], spec) + " +/- " + format(scale * value["std"], spec)

    def core_table(title, rows):
        lines.extend(["", title,
            "T | Dataset | Arm | w_dyn | nonzero | Static NLL | Gate NLL | Acc_delta(%) | "
            "Static Acc_delta(%) | Full-Static_delta(pp) | Global Acc(%) | Brier | ECE | Full-Static_global(pp)"])
        for row in rows:
            values = [row["T"], row["dataset"], row["arm"], fmt(row["stats"]["w_dyn"], scientific=True),
                      f"{row['nonzero']}/{row['cases']}"]
            values.extend(fmt(row["stats"][key], 100 if key in ("Acc_delta", "Static_Acc_delta", "Acc_global") else 1)
                          for key in METRICS if key != "w_dyn")
            lines.append(" | ".join(map(str, values)))

    def pair_table(title, rows):
        lines.extend(["", title,
            "T | Dataset | Delta w_dyn | Delta(Full-Static)_delta(pp) | Delta Global Acc(pp) | Delta Brier | Delta ECE"])
        for row in rows:
            values = [row["T"], row["dataset"], *[
                fmt(row["stats"][key], scientific=(key == "Delta_w_dyn")) for key in PAIRED]]
            lines.append(" | ".join(map(str, values)))

    core_table("Table S1. Default T=4", [row for row in result["core"] if row["T"] == 4])
    pair_table("Default T=4 paired differences", [row for row in result["paired"] if row["T"] == 4])
    pair_table("Table S2. Macro-3 paired interval scan", [row for row in result["paired"] if row["dataset"] == "Macro-3"])
    core_table("Complete dataset-level interval scan", result["core"])
    pair_table("Complete dataset-level paired interval scan", result["paired"])
    lines.extend(["", "Unrounded statistics SHA-256: " + statistics_fingerprint(result),
                  "Strict static gate-fold fits use fewer anchors than the shared final predictor.",
                  "The comparison includes that training-size transfer boundary; larger weights do not imply uniform gains.", ""])
    return "\n".join(lines)


def verify_receipts(artifact_root):
    folder = artifact_root / "baseline_receipts"
    pool = read_json(folder / "input_receipts.json")
    inputs = read_csv(folder / "input_matches.csv")
    folds = read_csv(folder / "outer_fold_matches.csv")
    assert len(inputs) == 300 and len(folds) == 180
    assert len(pool) == 60
    consistency = read_json(folder / "source_result_consistency.json")
    expected_methods = set(consistency["display_aliases"])
    assert {(row["receipt_id"], row["method"]) for row in inputs} == set(itertools.product(pool, expected_methods))
    for row in inputs:
        expected = pool[row["receipt_id"]]
        assert digest(expected) == row["observed_receipt_sha256"]
        assert row["input_match"] == "1"
    assert len({(row["receipt_id"], row["method"]) for row in inputs}) == 300
    for row in folds:
        assert row["expected_train_sha256"] == row["observed_train_sha256"]
        assert row["expected_heldout_sha256"] == row["observed_heldout_sha256"]
        assert row["match"] == "1"
    assert len({(row["receipt_id"], row["fold"]) for row in folds}) == 180
    assert {(row["receipt_id"], int(row["fold"])) for row in folds} == set(itertools.product(pool, range(3)))
    assert consistency["recorded_source_hashes_match"]
    assert consistency["public_result_hashes_match"]
    assert consistency["baseline_metric_pairs_compared"] == 300
    assert consistency["scalar_metrics_compared"] == 1800
    assert consistency["max_absolute_metric_difference"] == 0
    assert all(row["measurement_sha256"] == row["current_sha256"] for row in consistency["source_files"])
    provenance = read_json(ROOT / "SOURCE_PROVENANCE.json")
    assert all(row["sha256"] == provenance["exported_results"][name]["sha256"]
               for name, row in consistency["published_result_fingerprints"].items())
    fingerprints = read_json(artifact_root / "nested_gating" / "runtime_fingerprints.json")
    for row in fingerprints["used_core_modules"]:
        assert row["measurement_sha256"] == row["publication_workspace_sha256"]
        raw = (ROOT / row["module"]).read_bytes()
        assert hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == row["git_blob_lf_sha256"]
    assert len(fingerprints["used_core_modules"]) == 6
    return "300/300 input matches; 180/180 outer-fold matches; 6/6 core fingerprints"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Directory containing metadata and per_seed CSV")
    parser.add_argument("--output", type=Path, help="Optional new summary filename; existing files are never overwritten")
    parser.add_argument("--check", action="store_true", help="Check stored tables, unrounded statistics, receipts and module fingerprints")
    args = parser.parse_args(argv)
    metadata, rows = load_records(args.input)
    result = aggregate(metadata, rows)
    assert statistics_fingerprint(result) == metadata["reference_statistics_sha256"]
    text = report(metadata, result)
    if args.check:
        assert (args.input / "summary.txt").read_text(encoding="utf-8") == text
        message = verify_receipts(args.input.parent)
        print("PASS 45 pairs; all unrounded means, sample SDs and paired differences match; " + message)
    elif args.output is None:
        print(text, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
