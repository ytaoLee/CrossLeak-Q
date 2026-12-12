# CrossLeak-Q for IEEE TDSC

Research code for **CrossLeak-Q: Modeling Multi-Source Leakage Amplification and Calibrated Privacy Risk in Hybrid Dynamic Encrypted Search**. The repository provides our inference method, an abstract leakage-profile simulator, and its evaluation framework. Results describe the declared local simulation and target-label task.

## Setup and quick verification

Python 3.12 is the tested environment. CPU execution requires no GPU. Keep the environment and generated artifacts outside the release tree so the complete-tree source audit remains clean; use `-B` during tests to suppress bytecode files.

```bash
python -m venv ../crossleak-q-env
# Activate your environment, then:
pip install -r requirements.txt
python scripts/run_smoke.py

# Development checks:
pip install -r requirements-dev.txt
python -B -m pytest -q -p no:cacheprovider
python scripts/audit_release.py
```

Smoke generates a small fixture and runs all four profiles in under 30 seconds. It prints NMI, Acc, Q_Acc, Adv, ECE and multiclass Brier, followed by PASS. It does not download data or need benchmark files. Numerical worker pools are limited to one thread.

## Data and generator assumptions

Provide external files through `--data-root`, with this layout:

```text
data/
  cifar10/cifar-10-batches-py/data_batch_1 ... data_batch_5
  verdi_features/coco/gallery.npy
  sift1m/sift_base.fvecs
```

Raw data, embedding files and numeric caches are excluded from Git. CIFAR-10 uses native class labels and a 64-dimensional truncated-SVD representation of sampled pixels. COCO-CLIP and SIFT1M use 10-cluster k-means pseudo-labels. Metadata records the label source, sampled size, seed and source-file hashes. CIFAR batch sampling avoids materializing a float32 copy of the entire corpus.

SQL/range attributes are semi-synthetic. Default SQL coupling probabilities are 0.62 and 0.50, range coupling is 1.0 and range noise standard deviation is 1.15. Weak coupling uses SQL 0.35/0.30 and range 0.30. These settings are explicitly exported; they are not naturally measured enterprise attributes.

SQL and Range responses retain at most **60 active matches per query** (`limit=60`) from a stable random ranking; ANN retains **18 neighbors** (`k=18`). Selection precedes the defense transformation and protected-response differencing. The response-limit controls use 60, 200 or `None`, where `None` means all active matches. Default ANN noise standard deviation is 0.04 for `none` and 0.08 for the other profiles. The common-noise control uses 0.04 or 0.08 for both `none` and `sr_dsse`.

Every modality has **96 independently generated query plans and 156 real responses**, at every tested database size. Plans can share predicates or overlaps. A deterministic event order combines repeated active tokens and coverage queries. At the default four update epochs the Pancake profile adds **1,260 cover responses**, giving **1,728 observed responses** in total across modalities; the other profiles expose 468 responses. Cover responses are frequency-equalizing replays under the proxy, not observer-provided fake-query flags. Actual counts and plan/schedule/transcript hashes are exported. Full and controls use the same transcript and anchor budget.

## Abstract leakage-profile simulator

`none`, `seal_pad`, `pancake_smooth` and `sr_dsse` are **abstract leakage-profile simulator** settings, not implementations of SEAL, Pancake or SR-DSSE cryptographic protocols. They assume stable corpus handles and linkable repeated search tokens. The SQL/range/ANN interface is an explicit synthetic extension of encrypted keyword search.

Each epoch's response is protected first; dynamic views then use actual appeared/disappeared sets between observed protected responses for a repeated token. Updates are sampled without target labels. No target-label groups, true update masks, query ground truth or non-anchor target labels enter fitting. Padding resampling and ANN displacement can also cause differences: delta-active is an observational property, not a certified update label.

Forward security restricts linking a new update to earlier keyword searches. Type-I-minus backward security is a distinct leakage classification; it does not mean all update metadata is empty. The SR profile here exposes no direct update messages and models only linked search-result responses. It neither implements nor proves either cryptographic guarantee.

## Inference and nested cross-fitting

Each available static modality retains EBHP and graph-diffusion posteriors. A common context graph includes an optional multiplicative interaction selected on the beta grid {0, 0.65, 1}. A joint discriminative branch concatenates the normalized SQL/range/ANN protected query-record incidence features and fits multi-output L2 Ridge with **alpha=1**, an intercept and one-hot targets. Scores are clipped positive and normalized into a raw branch posterior. This is an additive model over concatenated features; it does not introduce explicit feature-interaction terms.

Static experts and a Query-Posterior Differential Transfer (QPDT) expert use log-linear pooling:

```text
P_stack = softmax(sum_m w_m * log(P_m + 1e-12))
w_m >= 0, sum_m w_m = 1
objective = OOF multiclass NLL + 0.001 * sum_m w_m^2
```

For given OOF expert logits this objective is strictly convex because of the positive quadratic regularizer. Graph construction, base-model fitting and discrete beta selection are separate operations; there is no claim that they form one jointly convex problem. A normalized geometric pool is not a proof of Bayesian conditional independence or guaranteed confidence amplification.

QPDT estimates each query-response posterior from the current training fold's anchors in the full protected response. It transfers entropy-weighted query posteriors only along observed protected-response set differences, including singleton changes. It receives no true query labels. Its OOF predictions exclude the anchor being predicted.

The static stack is fitted on all authorized fitting anchors. A second convex log-linear gate fits the dynamic coefficient only on delta-active OOF anchors, conditional on that frozen static stack. Effective static weights are multiplied by (1-w_dyn). Inactive records use exactly the matched static posterior with dynamic weight zero. Full therefore has five experts: three static propagation experts, Joint-Disc and Dynamic. Subset experiments form the discriminative branch only from the requested available static modalities.

Three outer folds isolate calibration-anchor labels from every fusion weight, channel mix and beta that generated their scores. Inside each outer training fold, up to three inner folds fit the predictor. The final predictor uses all anchors; its postprocessors use the outer-heldout scores. Small classes reduce feasible stratified fold counts. No evaluation label selects a model or hyperparameter. The method does not guarantee a positive dynamic accuracy increment or calibration after distribution shift.

The context and propagation expert definitions are:

```text
S = sym_normalize(sum_m a_m G_m + beta * sum_(m<n) sqrt(a_m*a_n) * (G_m elementwise G_n))
R_m = LogPool([P_EBHP_m, P_diffusion_m], [c_m, 1-c_m])
V_m = LogPool([R_m, P_context(S)], [0.5, 0.5])
```

The context coefficients a and channel coefficients c use inner OOF NLL; the final experts are V_SQL, V_Range, V_ANN, Joint-Disc and gated QPDT.

## Three distinct probability objects

```text
y_hat  = argmax(P_stack)                     # frozen raw top-1 prediction
p_cal  = g_cal(max(P_stack))                 # binary correctness confidence
P_temp = softmax(log(P_stack)/temperature)   # separate multiclass posterior
```

The monotone Platt/isotonic correctness calibrator and multiclass temperature are fitted separately on nested heldout scores. Binary confidence is never written back into the class posterior. NMI, Acc, Q_Acc and Adv retain the raw predictor. ECE, AUROC and Prec@Top-10%/20% use p_cal; multiclass Brier uses P_temp. Brier sums squared class errors and ranges from 0 to 2. Adv subtracts the evaluation majority-class accuracy.

Query-level entropy-gated co-occurrence refinement consumes the current raw record posterior; Q_Acc is recomputed with it, without selecting a query evaluator on test performance. Each profile exports a full ten-bin reliability curve and selected count, coverage, empirical accuracy and mean confidence at p_cal >= 0.7/0.8/0.9. Empty bins/selections have null empirical rates. These are correctness-risk measurements, not information-theoretic privacy bounds.

## Matched controls

| Control | Definition |
|---|---|
| Simple-Core | Two experts: diffusion on the equal additive SQL/Range/ANN graph and alpha=1 Joint-Disc Ridge; inner convex geometric fitting and outer correctness/temperature calibration; no EBHP, multiplicative interaction or QPDT |
| Equal Log-Linear | Same Full expert posteriors and context parameters; equal geometric pool over five experts on delta-active records and four static experts otherwise; outer calibration scores use this pool |
| w/o EBHP | Replace the EBHP channel with diffusion; retain the remaining procedure |
| w/o Joint-Disc | Remove only the discriminative expert and refit remaining fusion parameters |
| w/o Dynamic | Same static expert system, transcript, anchors and evaluator subsets; exclude QPDT |
| w/o LogLinear-Stack | Equal **arithmetic** average of the same Full expert posteriors; five active experts, four static experts otherwise; identical Full context parameters |
| w/o Synergy-Gate | Set only beta=0 |
| w/o Calibration | Identical raw prediction; raw max confidence for ECE and raw P_stack for Brier |
| Naive-Joint | Separate uniform arithmetic control using only three static propagation views, no Joint-Disc or Dynamic, beta=0 |

Static-CSI and Full-CSI subtract the strongest static single-modality NMI from the respective fused NMI. They are reported separately. CSI measures prediction performance, not information-theoretic superadditivity or independence of leakage channels. Learned weights retain full floating precision plus four-decimal display strings. Boundary weights are not forced positive. SR dynamic controls match update subset, query plan, event schedule, response budget and evaluation records for T={1,2,4,8,12}, with delta-active, inserted, deleted, unchanged and global metrics.

## Reproduce experiments

Use a clean committed checkout and an unused output directory for the full suite:

```bash
# Full own-method suite, serial, one numerical thread, 5,000 records and seeds 42..46
python scripts/run_full_experiments.py --data-root data --output-dir ../fresh_results

# Individual suites
python scripts/run_evaluation.py --data-root data --seed 42 --output ../results/evaluation.json
python scripts/run_ablation_and_sensitivity.py --data-root data --seed 42 --output ../results/ablation.json
python scripts/run_deep_mechanisms.py --data-root data --seed 42 --output ../results/mechanisms.json
python scripts/run_pareto.py --input ../results/ablation.json --output ../results/pareto.json
```

Own-method controls use a serial, one-thread entry point:

```bash
# Generated fixture for all controls, without benchmark files
python scripts/run_controls_and_diagnostics.py --synthetic --records 180 --seeds 42 --output ../results/controls_fixture.json

# Three datasets, 5,000 records and five seeds
python scripts/run_controls_and_diagnostics.py --data-root data --output ../results/controls.json

# Response limits and common ANN noise
python scripts/run_controls_and_diagnostics.py --data-root data --studies limits noise --limits 60 200 None --ann-noise 0.04 0.08 --output ../results/observation_controls.json
```

Available studies are `architecture`, `ann`, `limits`, `noise`, `dependence` and `queries`. The architecture study compares Full, Simple-Core and Equal Log-Linear. The ANN control removes the modality from EBHP, diffusion, the context graph, Joint-Disc and QPDT response/difference messages, and exports context coefficients `(a_SQL, a_Range, a_ANN)` alongside expert weights. Limit and dependency studies use `none` and `seal_pad`; the noise study compares `none` with `sr_dsse`. Output files use exclusive creation. Per-setting summaries use sample standard deviation with `ddof=1`; a one-seed fixture has an undefined standard deviation (`null`).

The independent nested-OOF gating diagnostic compares the two-stage gate with a gate whose complete static fitting pipeline excludes each gate-heldout fold. Both arms share the protected trajectory, anchors, outer/inner fold indices, evaluation set and final static/dynamic experts; only the gate-training static logits differ. Each arm uses its own outer-heldout scores for correctness and temperature calibration. All computation is serial with one numerical thread.

```bash
# Three datasets, five seeds, SR-DSSE, 5,000 records; 45 matched pairs
python -B scripts/run_nested_gating_diagnostic.py --data-root data --datasets CIFAR-10 COCO-CLIP SIFT1M --seeds 42 43 44 45 46 --update-intervals 1 4 8 --output-dir ../nested-gating-results

# One matched pair, including 12 strict fold and counterfactual checks
python -B scripts/run_nested_gating_diagnostic.py --data-root data --datasets CIFAR-10 --seeds 42 --update-intervals 4 --output-dir ../nested-gating-one-pair
```

The default configuration checks 540 strict gate folds, 540 cold counterfactual label refits and 1,620 nested subfold exclusions. It exports a default **T=4** comparison and a matched **T in {1,4,8}** scan at the same 96-plan/156-real-response budget per modality. Metrics include `w_dyn` (nonzero when >1e-8), each arm's delta-active anchor static/gated NLL, delta-active accuracy and Full-minus-Static gain, global Acc, ECE and multiclass Brier. NLL excludes the solver's weight penalty. Paired differences are **Strict minus Current**; accuracy differences use percentage points. Macro statistics average datasets within each seed, then report five-seed mean and sample SD (`ddof=1`). A one-seed check reports an undefined SD. Larger gate weights do not guarantee accuracy gains, and strict gate folds use fewer fitting anchors than the shared final predictor.

Use a new or empty output directory; the script never overwrites existing outputs. Aggregate measurements and check counts are in [the nested-gating summary](results/nested_gating_diagnostic_summary.txt). The [Verification Supplement](docs/VERIFICATION_SUPPLEMENT.md) provides the artifact traceability matrix, comparator specifications and paired measurements.

Recorded evidence is available directly in [verification_artifacts/](verification_artifacts/). Recompute all nested-gating tables and check the stored statistics, input receipts, outer-fold receipts and core fingerprints with one command; this step uses only the Python standard library and performs no model fitting:

```bash
python -B scripts/summarize_nested_gating_diagnostic.py --input verification_artifacts/nested_gating --check

# Print Tables S1-S2 and the complete dataset-level scan
python -B scripts/summarize_nested_gating_diagnostic.py --input verification_artifacts/nested_gating

# Write a separate recomputed report
python -B scripts/summarize_nested_gating_diagnostic.py --input verification_artifacts/nested_gating --output ../nested-gating-recomputed.txt
```

The evidence includes [45 paired seed records](verification_artifacts/nested_gating/per_seed/paired_metrics.csv), [recomputed tables](verification_artifacts/nested_gating/summary.txt), [runtime fingerprints](verification_artifacts/nested_gating/runtime_fingerprints.json), [300 protected-input matches](verification_artifacts/baseline_receipts/input_matches.csv) and [180 outer-fold matches](verification_artifacts/baseline_receipts/outer_fold_matches.csv). CSV accuracies retain their unit scale; the printed tables convert accuracies to percent and accuracy differences to percentage points. The runtime receipt identifies six inference dependencies that were byte-identical at publication and separately lists unused export wrappers with descriptive section-name differences; LF-content hashes support checkout normalization.

The [Executed Baseline Adaptation Specification](docs/BASELINE_ADAPTATION_SPEC.md) provides source-derived algorithms, dimensions, complete estimator settings, calibration/query-readout rules and reimplementation pseudocode. The recorded fifth comparator is ALERT+OOF; the name Obfuscation-Aware has no established mapping to an executed method. Comparator executable code remains outside this repository. The [source/result consistency receipt](verification_artifacts/baseline_receipts/source_result_consistency.json) binds the inspected source hashes to the measured main table and preserves that naming distinction.

The dependency study uses the untruncated response layer in both conditions, with the same query counts and paired response cardinalities. Redundant SQL and point-range predicates share a noisy latent category with error probability 0.22. Complementary Range handles are permuted within category, availability and anchor-status strata; anchor IDs and labels remain the same while joint dependence changes in both fitting and evaluation records. Categories are used only by this offline, semi-synthetic generator. Predictors and dynamic differencing receive protected observations and authorized anchors. The output reports actual single-view accuracy gaps and the one-percentage-point matching criterion; finite-sample fitting and numerical ties do not guarantee every pair meets it. This control is not natural-attribute validation.

For Pancake, `queries` exports **Q_Acc (All Observed Events)** over **1,728 events** and **Q_Acc (Real Queries Only)** over **468 user-response events**, excluding 1,260 cover replays only from the evaluation denominator. Both scores use the same all-event query prediction vector; the generator's real/cover role is not an inference feature. The labels are synthetic predicate target categories or the ANN query-seed record category, rather than plaintext keyword identities. Other profiles have 468 events under both denominators.

Core control timings exclude data loading, observation generation and base leakage-graph construction. Equal Log-Linear retains Full's expert/context fitting cost to hold the expert posteriors constant. Simple-Core uses only its two experts and the same nested calibration-anchor budget.

The full suite covers all three datasets and four profiles. Anchor fractions are 2/5/10/15/20%, noise is 0/5/10/20/30%, and skew is 0/0.5/1/2. SEAL padding Pareto targets 1/1.5/2/3/4 times response volume and records actual overhead. Scaling tests N=1,000/2,500/5,000/10,000 for every dataset/profile with the same 96-plan/156-response workload. Weak coupling, modality progression, matched SR dynamics and threshold reliability use all five seeds.

JSONL files contain seed records plus scenario summaries; standard deviations use **ddof=1**. Every export binds frozen_exec_commit, git_commit, timestamp, seed list, executing script hash, functional/source hashes, CPU model and thread count. There is no result-cache resume path. A fresh process may reuse label-keyed arrays in memory within a matched environment. Old result files are never loaded to compute new metrics.

## Timing, sparsification and provenance

Timings separate loading, attribute/query planning, protected responses, sparse graph construction, propagation/QPDT, OOF/discriminative fitting and calibration. Full is evaluated before controls. Scaling runs use a fresh environment and inference cache and include loading; operating-system file caches are not flushed. All formal jobs use one dataset worker and one numerical thread.

Response cliques are sampled to at most 80 handles before expansion. Directed neighbor caps are 25 for SQL/range and 20 for ANN/dynamic, followed by symmetrization and degree normalization. Final symmetric degree can exceed the directed cap. No unconditional near-linear complexity claim is made.

SOURCE_PROVENANCE.json records release-file SHA-256 digests, LF-normalized Git-blob hashes and content hashes for the five-seed measurements. Negative dynamic gains and unsuccessful defense settings remain in all exports.

## Third-party methods and license

Third-party artifact availability varies. ALERT has an [official evaluated artifact](https://www.usenix.org/system/files/usenixsecurity25-appendix-wang-longxiang.pdf); availability is distinct from the choice to adapt a method to this simulator's record-label task. **This repository publishes only our method, defense-profile simulation and evaluation framework. It excludes all third-party baseline adaptation code and private comparison runners.** Private comparisons label their methods as passive task adaptations, use the same observed transcript and anchor budget, and include an ALERT+OOF calibration control. They do not establish faithful reproduction or superiority over the original algorithms on their native tasks.

Code is MIT licensed. Data and dependencies retain their own terms.

## Measured five-seed threshold reliability

Pooled over all three datasets and five seeds for each profile. These empirical correctness rates do not guarantee reliability after distribution shift.

| Profile | Threshold | Selected | Empirical accuracy | Mean predicted probability |
|---|---:|---:|---:|---:|
| none | 0.7 | 27682 | 0.8635 | 0.8712 |
| none | 0.8 | 21702 | 0.9035 | 0.9052 |
| none | 0.9 | 12195 | 0.9496 | 0.9482 |
| seal_pad | 0.7 | 22647 | 0.8447 | 0.8472 |
| seal_pad | 0.8 | 14952 | 0.9014 | 0.8958 |
| seal_pad | 0.9 | 8008 | 0.9456 | 0.9383 |
| pancake_smooth | 0.7 | 18854 | 0.8095 | 0.8373 |
| pancake_smooth | 0.8 | 10921 | 0.8622 | 0.8959 |
| pancake_smooth | 0.9 | 5474 | 0.9030 | 0.9405 |
| sr_dsse | 0.7 | 27007 | 0.8597 | 0.8705 |
| sr_dsse | 0.8 | 20894 | 0.8996 | 0.9046 |
| sr_dsse | 0.9 | 12301 | 0.9421 | 0.9458 |

Five-seed mean record accuracy leads the declared private task adaptations in 9/12 scenarios. Full results retain every unsuccessful scenario and negative matched dynamic increment.

In phase metadata, calibration_s includes postprocessor fitting and final metric calculation; query refinement and remaining inference work are included in other_inference_and_metrics_s. Label-keyed in-memory reuse covers propagation, features and fitted static models within the same environment; no disk result cache is read.

SHA-256 values identify release-file bytes; separate Git-blob hashes in SOURCE_PROVENANCE.json account for LF/CRLF normalization. Benchmark result hashes identify the measurement files.
