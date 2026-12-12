"""Observable differences, nested isolation, probability semantics and matched controls."""

import ast
from pathlib import Path
import numpy as np
import pytest
from crossleak_q.datasets import load_synthetic
from crossleak_q.engine import (
    ModelOptions,
    run_subset_crossleak,
    fit_fusion,
    fit_and_apply_calibration,
    threshold_reliability,
)
from crossleak_q.experiments.ablation import ablation_from_environment
from crossleak_q.runtime import configure_threads
from crossleak_q.simulation import (
    MODALITY_KEYS,
    WEAK_GENERATION,
    DEFAULT_GENERATION,
    simulate_leakage_environment,
    derive_dynamic_views,
)


@pytest.fixture(scope="module")
def fixture():
    configure_threads(1)
    return load_synthetic()


@pytest.mark.parametrize(
    "mitigation", ["none", "seal_pad", "pancake_smooth", "sr_dsse"]
)
def test_dynamic_view_is_exactly_reconstructible_from_protected_transcript(
    fixture, mitigation
):
    env = simulate_leakage_environment(*fixture, mitigation, 42)
    groups, sources = derive_dynamic_views(env["transcript"])
    assert sources == env["difference_sources"]
    for group, expected, source in zip(groups, env["obs_sets"]["dyn"], sources):
        np.testing.assert_array_equal(group, expected)
        a = env["transcript"][source["previous_event"]]["result_ids"]
        b = env["transcript"][source["current_event"]]["result_ids"]
        np.testing.assert_array_equal(
            group,
            (
                np.setdiff1d(b, a)
                if source["direction"] == "appeared"
                else np.setdiff1d(a, b)
            ),
        )
    assert all(
        set(event) == {"epoch", "query_token", "modality", "result_ids"}
        for event in env["transcript"]
    )


def test_dynamic_extractor_has_no_truth_or_update_input():
    transcript = [
        {"query_token": "q", "result_ids": np.array([1, 2, 3])},
        {"query_token": "q", "result_ids": np.array([3, 8, 9])},
    ]
    groups, _ = derive_dynamic_views(transcript)
    assert [g.tolist() for g in groups] == [[8, 9], [1, 2]]


def test_update_subset_query_plan_and_budget_match_across_rounds(fixture):
    signatures = []
    for rounds in (1, 2, 4, 8, 12):
        env = simulate_leakage_environment(
            *fixture, "sr_dsse", 42, n_rounds=rounds, dyn_fraction=0.35
        )
        m = env["metadata"]
        signatures.append(
            (m["update_subset_sha256"], m["query_plan_sha256"], m["real_responses"])
        )
    assert len(set(signatures)) == 1


def test_outer_heldout_labels_cannot_change_fusion_parameters(fixture):
    env = simulate_leakage_environment(*fixture, "none", 42)
    train = np.arange(20)
    heldout = np.arange(20, len(env["anchor_idx"]))
    timings = {"propagation_s": 0.0, "graph_construction_s": 0.0}
    first = fit_fusion(env, train, MODALITY_KEYS, 123, ModelOptions(), timings)
    altered = {key:value for key,value in env.items() if not key.startswith("_")}
    altered["y_anchor_obs"] = env["y_anchor_obs"].copy()
    altered["y_anchor_obs"][heldout] = (altered["y_anchor_obs"][heldout] + 1) % fixture[
        2
    ]
    second = fit_fusion(altered, train, MODALITY_KEYS, 123, ModelOptions(), timings)
    assert first["weights"] == second["weights"]
    assert first["channel_mix"] == second["channel_mix"]
    assert first["synergy_beta"] == second["synergy_beta"]


def test_evaluation_labels_do_not_change_predictions(fixture):
    env = simulate_leakage_environment(*fixture, "sr_dsse", 42)
    first = run_subset_crossleak(env, MODALITY_KEYS, 42, return_risk_vectors=True)
    changed = {key:value for key,value in env.items() if not key.startswith("_")}
    changed["y"] = env["y"].copy()
    idx = env["eval_idx"]
    changed["y"][idx] = (changed["y"][idx] + 1) % fixture[2]
    second = run_subset_crossleak(changed, MODALITY_KEYS, 42, return_risk_vectors=True)
    np.testing.assert_array_equal(first["eval_probs_raw"], second["eval_probs_raw"])
    np.testing.assert_array_equal(first["eval_probs_cal"], second["eval_probs_cal"])
    np.testing.assert_array_equal(
        first["y_hat"], first["eval_probs_raw"].argmax(axis=1)
    )


def test_uniform_ablation_is_exact_same_expert_arithmetic_mean_with_delta_gate(fixture):
    env = simulate_leakage_environment(*fixture, "none", 42)
    output = run_subset_crossleak(
        env,
        MODALITY_KEYS,
        42,
        return_risk_vectors=True,
        options=ModelOptions(adaptive_weights=False),
    )
    assert output["learned_w"] == dict.fromkeys((*MODALITY_KEYS,"joint"), 0.2)
    mask = env["delta_active_mask"][env["eval_idx"]]
    expected = output["view_posteriors"].mean(axis=0)
    static_views = np.delete(output["view_posteriors"], output["posterior_view_keys"].index("dyn"),axis=0)
    expected[~mask] = static_views[:,~mask].mean(axis=0)
    np.testing.assert_allclose(
        output["eval_probs_raw"], expected, atol=1e-12
    )
    full = run_subset_crossleak(env, MODALITY_KEYS, 42, return_risk_vectors=True)
    np.testing.assert_array_equal(full["view_posteriors"], output["view_posteriors"])
    assert full["synergy_beta"] == output["synergy_beta"]


def test_zero_synergy_and_no_calibration_are_separate_ablation_factors(fixture):
    env = simulate_leakage_environment(*fixture, "none", 42)
    result = ablation_from_environment("Synthetic", "none", env, 42)
    variants = result["variants"]
    full = variants["CrossLeak-Q (Full)"]
    raw = variants["w/o Calibration"]
    assert variants["w/o Synergy-Gate (beta=0)"]["synergy_beta"] == 0
    assert raw["Brier"] == full["Brier_raw"]
    assert raw["ECE"] == full["ECE_raw"]
    assert raw["Acc"] == full["Acc"]
    assert raw["threshold_reliability"] == full["threshold_reliability_raw"]
    assert len(variants["w/o LogLinear-Stack (equal arithmetic)"]["active_views"]) == 4
    assert len(variants["w/o Dynamic"]["active_views"]) == 3
    assert "joint" not in variants["w/o Joint-Disc"]["learned_w"]


def test_temperature_and_correctness_calibration_do_not_overwrite_raw_posterior():
    raw = np.tile([[0.99, 0.01], [0.01, 0.99]], (20, 1))
    truth = np.tile([0, 0], 20)
    copy = raw.copy()
    temp, cal, T = fit_and_apply_calibration(raw, truth, raw)
    np.testing.assert_array_equal(raw, copy)
    assert cal.shape == (40,) and temp.shape == (40, 2)
    assert T > 1 and not np.allclose(temp, raw)


def test_threshold_accuracy_is_empirical_and_empty_selection_is_null():
    rows = threshold_reliability(
        np.array([0.75, 0.85, 0.95]), np.array([1.0, 0.0, 1.0])
    )
    assert rows[0]["empirical_accuracy"] == pytest.approx(2 / 3)
    assert rows[1]["empirical_accuracy"] == 0.5
    assert (
        threshold_reliability(np.array([0.1]), np.array([1.0]))[0]["empirical_accuracy"]
        is None
    )


def test_weak_coupling_is_explicit(fixture):
    env = simulate_leakage_environment(*fixture, "none", 42, generation=WEAK_GENERATION)
    config = env["metadata"]["generation"]
    assert config["sql_a_coupling"] == 0.35 and config["range_coupling"] == 0.30
    assert (
        DEFAULT_GENERATION.sql_a_coupling == 0.62
        and DEFAULT_GENERATION.sql_b_coupling == 0.50
    )


def test_runtime_metadata_is_portable_and_version_bound():
    from crossleak_q.runtime import run_metadata

    metadata = run_metadata([42], __file__)
    assert metadata["timestamp"].endswith("+08:00")
    assert len(metadata["git_commit"]) == 40
    assert len(metadata["functional_source_sha256"]) == 64
    assert metadata["seeds"] == [42]
    assert metadata["frozen_exec_commit"] == metadata["git_commit"]


def test_streamed_cifar_sampling_matches_materialized_reference(tmp_path):
    import pickle
    from crossleak_q.datasets import _load_cifar_sample

    generator = np.random.default_rng(101)
    batches = []
    labels = []
    for number in range(1, 6):
        pixels = generator.integers(0, 256, size=(20, 12), dtype=np.uint8)
        target = generator.integers(0, 10, size=20).tolist()
        batches.append(pixels)
        labels.extend(target)
        with (tmp_path / f"data_batch_{number}").open("wb") as stream:
            pickle.dump({b"data": pixels, b"labels": target}, stream)
    indices = np.random.default_rng(42).choice(100, size=80, replace=False)
    expected = (np.vstack(batches).astype(np.float32) / 255.0)[indices]
    actual, targets = _load_cifar_sample(tmp_path, 80, np.random.default_rng(42))
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(targets, np.asarray(labels)[indices])
