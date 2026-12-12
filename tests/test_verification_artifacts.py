"""Check seed-wise macro statistics and the shipped verification evidence."""
import importlib.util
import math
from pathlib import Path


def load_summary():
    path = Path(__file__).resolve().parents[1] / "scripts" / "summarize_nested_gating_diagnostic.py"
    spec = importlib.util.spec_from_file_location("artifact_summary", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_macro_sd_uses_five_paired_seed_means():
    summary = load_summary()
    metadata = {"datasets": ["a", "b", "c"], "seeds": list(range(42, 47)), "update_intervals": [4]}
    rows = []
    for dataset_number, dataset in enumerate(metadata["datasets"]):
        for seed in metadata["seeds"]:
            value = 0.3 + 0.1 * (seed - 42) + 0.03 * dataset_number
            rows.append({"dataset": dataset, "seed": seed, "T": 4,
                         "arms": {arm: {key: value + offset for key in summary.METRICS}
                                  for arm, offset in zip(summary.ARMS, (0, 0.01))},
                         "paired": {key: 0.01 for key in summary.PAIRED}})
    result = summary.aggregate(metadata, rows)
    macro = next(row for row in result["core"] if row["dataset"] == "Macro-3" and row["arm"] == summary.ARMS[0])
    assert abs(macro["stats"]["Acc_global"]["mean"] - 0.53) < 1e-14
    assert abs(macro["stats"]["Acc_global"]["std"] - 0.1 * math.sqrt(2.5)) < 1e-14
    assert macro["stats"]["Acc_global"]["n"] == 5


def test_shipped_evidence_recomputes_exactly():
    summary = load_summary()
    assert summary.main(["--check"]) == 0
