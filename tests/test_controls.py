"""Synthetic checks for own-method controls, defaults and evaluation scopes."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from crossleak_q import engine, simulation
from crossleak_q.controls import (
    _simple_fit, _simple_predict,
    cold_environment, complementary_environment, observation_receipt,
    query_accuracy_scopes, real_query_mask, run_architecture_control,
    summarize_records, without_ann,
)
from crossleak_q.datasets import load_synthetic
from crossleak_q.runtime import configure_threads


@pytest.fixture(scope="module")
def fixture():
    configure_threads(1)
    return load_synthetic(180, 42)


@pytest.mark.parametrize("profile", simulation.MITIGATIONS)
def test_default_and_explicit_generator_options_are_identical(fixture, profile):
    default = simulation.simulate_leakage_environment(*fixture, profile, 42)
    explicit = simulation.simulate_leakage_environment(
        *fixture, profile, 42, sql_range_limit=60, ann_noise_std=None,
        attribute_profile="default",
    )
    assert set(default) == set(explicit)
    assert observation_receipt(default) == observation_receipt(explicit)
    assert default["metadata"]["generation"] == explicit["metadata"]["generation"]


def test_equal_geometric_pool_uses_full_experts_and_delta_mask(fixture):
    environment = simulation.simulate_leakage_environment(*fixture, "sr_dsse", 42)
    full = run_architecture_control(environment, 42)
    equal = run_architecture_control(environment, 42, "Equal Log-Linear")
    np.testing.assert_allclose(equal["view_posteriors"], full["view_posteriors"], atol=1e-12)
    views = full["view_posteriors"]
    active = environment["delta_active_mask"][environment["eval_idx"]]
    expected = engine.log_pool(views[[0, 1, 2, 4]], np.full(4, 0.25))
    expected[active] = engine.log_pool(views[:, active], np.full(5, 0.2))
    np.testing.assert_allclose(equal["eval_probs_raw"], expected, atol=1e-12)
    np.testing.assert_array_equal(equal["y_hat"], equal["eval_probs_raw"].argmax(axis=1))


def test_simple_core_has_two_experts_and_ignores_non_anchor_labels(fixture):
    environment = simulation.simulate_leakage_environment(*fixture, "none", 42)
    altered = cold_environment(environment)
    altered["y"] = environment["y"].copy()
    evaluation = environment["eval_idx"]
    altered["y"][evaluation] = (altered["y"][evaluation] + 1) % environment["n_classes"]
    original = run_architecture_control(environment, 42, "Simple-Core")
    changed = run_architecture_control(altered, 42, "Simple-Core")
    assert original["posterior_view_keys"] == ["diffusion", "joint"]
    assert original["nested_cross_fitting"]["outer_folds"] == 3
    np.testing.assert_array_equal(original["eval_probs_raw"], changed["eval_probs_raw"])
    for fold in original["nested_cross_fitting"]["fold_audit"]:
        assert fold["fit_sha256"] != fold["heldout_sha256"]


def test_simple_core_fitting_excludes_outer_heldout_anchor_labels(fixture):
    environment = simulation.simulate_leakage_environment(*fixture, "none", 42)
    train, heldout = engine._folds(environment["y_anchor_obs"], 3, 42)[0]
    altered = cold_environment(environment)
    altered["y_anchor_obs"] = environment["y_anchor_obs"].copy()
    altered["y_anchor_obs"][heldout] = (altered["y_anchor_obs"][heldout] + 1) % environment["n_classes"]
    graph = simulation._sym_normalize(sum(environment["graphs"][k] for k in ("sql", "rng", "ann")) / 3)
    outputs = []
    for current in (cold_environment(environment), altered):
        timers = {"graph_construction_s": 0.0, "propagation_s": 0.0, "oof_stacking_s": 0.0}
        model = _simple_fit(current, train, 142, graph, timers)
        outputs.append(_simple_predict(current, model, timers)[0])
    np.testing.assert_array_equal(*outputs)


def test_ann_removal_blocks_all_static_and_query_transfer_paths(fixture):
    environment = simulation.simulate_leakage_environment(*fixture, "seal_pad", 42)
    altered = cold_environment(environment)
    altered["transcript"] = [
        {**event, "result_ids": np.array([0, 1])} if event["modality"] == "ann" else event
        for event in environment["transcript"]
    ]
    altered["graphs"] = {**environment["graphs"], "ann": environment["graphs"]["ann"] * 0}
    reduced, changed = without_ann(environment), without_ann(altered)
    assert "ann" not in reduced["graphs"]
    assert "ann" not in reduced["incidences"]
    assert "ann" not in reduced["obs_sets"]
    assert all(event["modality"] != "ann" for event in reduced["transcript"])
    first = engine.run_subset_crossleak(reduced, ("sql", "rng", "dyn"), 42, return_risk_vectors=True)
    second = engine.run_subset_crossleak(changed, ("sql", "rng", "dyn"), 42, return_risk_vectors=True)
    assert "ann" not in first["learned_w"]
    np.testing.assert_array_equal(first["eval_probs_raw"], second["eval_probs_raw"])
    assert observation_receipt(reduced) == observation_receipt(changed)


def test_sql_range_limits_preserve_plans_and_change_only_response_selection():
    vectors, labels, classes = load_synthetic(960, 42, n_classes=3, dimension=8)
    environments = [simulation.simulate_leakage_environment(
        vectors, labels, classes, "none", 42, sql_range_limit=limit
    ) for limit in (60, 200, None)]
    assert len({row["metadata"]["query_plan_sha256"] for row in environments}) == 1
    assert all(row["metadata"]["real_responses"] == 468 for row in environments)
    for index, limit in enumerate((60, 200)):
        assert all(len(event["result_ids"]) <= limit for event in environments[index]["transcript"]
                   if event["modality"] in ("sql", "rng"))
    assert any(len(event["result_ids"]) > 200 for event in environments[-1]["transcript"]
               if event["modality"] == "sql")
    for events in zip(*(row["transcript"] for row in environments)):
        if events[0]["modality"] in ("sql", "rng"):
            assert set(events[0]["result_ids"]) <= set(events[1]["result_ids"]) <= set(events[2]["result_ids"])
        else:
            np.testing.assert_array_equal(events[0]["result_ids"], events[2]["result_ids"])


@pytest.mark.parametrize("noise", (0.04, 0.08))
def test_common_ann_noise_matches_none_and_sr_trajectories(fixture, noise):
    none = simulation.simulate_leakage_environment(*fixture, "none", 42, ann_noise_std=noise)
    sr = simulation.simulate_leakage_environment(*fixture, "sr_dsse", 42, ann_noise_std=noise)
    assert observation_receipt(none) == observation_receipt(sr)
    a, b = run_architecture_control(none, 42), run_architecture_control(sr, 42)
    np.testing.assert_array_equal(a["eval_probs_raw"], b["eval_probs_raw"])


def test_dependency_bijection_preserves_marginals_anchors_and_availability(fixture):
    redundant = simulation.simulate_leakage_environment(
        *fixture, "seal_pad", 42, sql_range_limit=None, attribute_profile="shared_latent"
    )
    complementary = complementary_environment(redundant, 42)
    permutation = complementary["synthetic_attributes"]["record_permutation"]
    attributes = redundant["synthetic_attributes"]
    np.testing.assert_array_equal(np.sort(permutation), np.arange(len(permutation)))
    np.testing.assert_array_equal(redundant["y"][permutation], redundant["y"])
    np.testing.assert_array_equal(attributes["availability_pattern"][permutation], attributes["availability_pattern"])
    np.testing.assert_array_equal(np.sort(permutation[redundant["anchor_idx"]]), redundant["anchor_idx"])
    for old, new in zip(redundant["transcript"], complementary["transcript"]):
        assert len(old["result_ids"]) == len(new["result_ids"])
        if old["modality"] == "rng":
            np.testing.assert_array_equal(permutation[old["result_ids"]], new["result_ids"])
    inverse = np.argsort(permutation)
    expected = redundant["graphs"]["rng"][inverse][:, inverse]
    assert (expected - complementary["graphs"]["rng"]).nnz == 0
    engine._transfer_matrices(complementary)


def test_pancake_scopes_use_one_prediction_vector_and_two_denominators(fixture):
    environment = simulation.simulate_leakage_environment(*fixture, "pancake_smooth", 42)
    full = run_architecture_control(environment, 42)
    scopes = query_accuracy_scopes(environment, full)
    assert scopes["all_events"] == 1728 and scopes["real_queries"] == 468
    assert scopes["cover_events"] == 1260
    assert scopes["Q_Acc_All"] == full["Q_Acc"]
    assert real_query_mask(environment).sum() == 468
    assert all("is_cover" not in event for event in environment["transcript"])


def test_summary_uses_sample_standard_deviation_and_marks_single_seed_undefined():
    rows = [{"study": "architecture", "dataset": "Synthetic", "mitigation": "none",
             "seed": seed, "variant": "Full", "setting": {}, "metrics": {"Acc": value}}
            for seed, value in zip((42, 43), (0.2, 0.6))]
    summary = summarize_records(rows)[0]
    assert summary["ddof"] == 1
    assert np.isclose(summary["metrics"]["Acc"]["std"], np.std([0.2, 0.6], ddof=1))
    assert summarize_records(rows[:1])[0]["metrics"]["Acc"]["std"] is None


def test_controls_cli_runs_all_studies_and_refuses_existing_output(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/run_controls_and_diagnostics.py"
    output = tmp_path / "controls.json"
    command = [sys.executable, "-B", str(script), "--synthetic", "--records", "120",
               "--seeds", "42", "--output", str(output)]
    process = subprocess.run(command, capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(output.read_text(encoding="utf-8"))
    for study in ("architecture", "ann", "limits", "noise", "dependence", "queries"):
        assert result[study], study
    assert result["configuration"]["numerical_threads"] == 1
    before = output.read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert output.read_bytes() == before
