"""Mathematical and observational invariants of the joint and conditional experts."""
import numpy as np
import pytest
from scipy.special import softmax
from crossleak_q import engine as clq
from crossleak_q.datasets import load_synthetic
from crossleak_q.runtime import configure_threads
from crossleak_q.simulation import simulate_leakage_environment


def test_loglinear_objective_gradient_and_strict_convexity():
    rng=np.random.default_rng(123)
    probabilities=rng.dirichlet(np.ones(4),size=(3,17))
    labels=rng.integers(4,size=17)
    weights=np.array([.2,.3,.5])
    logs=np.log(probabilities+clq.EPS)
    _,gradient=clq._objective_gradient(weights,logs,labels)
    h=1e-6
    numerical=np.array([(clq._objective_gradient(weights+h*np.eye(3)[i],logs,labels)[0]
                         -clq._objective_gradient(weights-h*np.eye(3)[i],logs,labels)[0])/(2*h) for i in range(3)])
    np.testing.assert_allclose(gradient,numerical,atol=1e-7)
    logits=np.einsum("m,mnc->nc",weights,logs)
    posterior=softmax(logits,axis=1)
    expected=np.einsum("nc,mnc->nm",posterior,logs)
    hessian=np.einsum("nc,mnc,knc->mk",posterior,logs,logs)/len(labels)-expected.T@expected/len(labels)+2*clq.STACK_RIDGE*np.eye(3)
    assert np.linalg.eigvalsh(hessian).min() >= 2*clq.STACK_RIDGE-1e-10
    np.testing.assert_allclose(clq.log_pool(probabilities,weights),posterior,atol=1e-14)
    optimum=clq.solve_log_weights(probabilities,labels)
    assert np.all(optimum>=0) and np.isclose(optimum.sum(),1.)


@pytest.mark.parametrize("profile",clq.MITIGATIONS)
def test_workload_and_conditional_neutrality(profile):
    configure_threads(1)
    env=simulate_leakage_environment(*load_synthetic(),profile,42)
    assert env["metadata"]["query_bank_per_modality"]==96
    assert env["metadata"]["real_responses"]==468
    assert env["metadata"]["cover_responses"]==(1260 if profile=="pancake_smooth" else 0)
    full=clq.run_subset_crossleak(env,clq.MODALITY_KEYS,42,return_risk_vectors=True)
    static=clq.run_subset_crossleak(env,("sql","rng","ann"),42,return_risk_vectors=True)
    mask=env["delta_active_mask"][env["eval_idx"]]
    np.testing.assert_array_equal(full["eval_probs_raw"][~mask],static["eval_probs_raw"][~mask])
    np.testing.assert_array_equal(full["y_hat"],full["eval_probs_raw"].argmax(axis=1))
    np.testing.assert_allclose(full["view_posteriors"][3,~mask],1/env["n_classes"],atol=0)


def test_query_transfer_and_joint_fit_exclude_truth_and_heldout_labels():
    configure_threads(1)
    env=simulate_leakage_environment(*load_synthetic(),"sr_dsse",42)
    positions=np.arange(20)
    altered={key:value for key,value in env.items() if not key.startswith("_")}
    altered["y_anchor_obs"]=env["y_anchor_obs"].copy()
    altered["y_anchor_obs"][20:]=(altered["y_anchor_obs"][20:]+1)%env["n_classes"]
    altered["y"]=(env["y"]+1)%env["n_classes"]
    for key in ("insert_mask","delete_mask","dyn_mask"):
        altered[key]=~env[key]
    changed={**altered,"queries":[{**q,"truth":(q["truth"]+1)%env["n_classes"]} for q in env["queries"]]}
    outputs=[]
    for current in (env,changed):
        timers={"propagation_s":0.,"graph_construction_s":0.,"oof_stacking_s":0.}
        model=clq.fit_fusion(current,positions,clq.MODALITY_KEYS,123,clq.ModelOptions(),timers)
        outputs.append(clq.predict_fusion(current,model,clq.MODALITY_KEYS,timers))
    np.testing.assert_array_equal(*outputs)


def test_default_and_weak_generation_are_explicit_and_calibration_uses_raw_counterfactual():
    configure_threads(1)
    from crossleak_q.experiments.ablation import ablation_from_environment
    env=simulate_leakage_environment(*load_synthetic(),"none",42)
    result=ablation_from_environment("Synthetic","none",env,42)["variants"]
    full,raw=result["CrossLeak-Q (Full)"],result["w/o Calibration"]
    assert full["Acc"]==raw["Acc"]
    assert raw["Brier"]==full["Brier_raw"] and raw["ECE"]==full["ECE_raw"]
    assert not np.isclose(full["Brier_cal"],raw["Brier"])
