# Executed Baseline Adaptation Specification

This document describes the executable adapters that generated the stored main benchmark. The five recorded comparators are S-Leak*, Mirage+*, REMIN*, ALERT* and ALERT+OOF*. They are record-class task adaptations, rather than official implementations or native-task reproductions of the named papers.

**Naming check.** No executable adapter, method-registry entry or measured result row named **Obfuscation-Aware*** was found in the inspected sources and main benchmark. Its correspondence to a recorded method is **not established**. It must not be substituted for ALERT+OOF* or described as a measured comparator without additional source evidence. The recorded fifth method is `ALERT + OOF Cal. (adapted)`, displayed here as **ALERT+OOF***.

## Executed-method table

Let N=5000, C=10 and A denote the common observed anchor set, normally 500 unique records. The repetition seeds are 42..46. A response is an observed protected response, including repeated events and cover replays. Let Q_SQL count nonempty SQL responses and Q_R count Range responses containing at least two handles. There are at most 156 responses per static modality, or 576 under the default Pancake profile; the input filtering rules below determine the retained rows.

| Executed comparator | Features actually used to predict record classes | Feature dimensions | Fixed model | Calibration | Query readout |
|---|---|---|---|---|---|
| S-Leak* | SQL protected response sets, volumes, anchor hits and pairwise Jaccard overlaps; no Range/ANN/Dynamic fitting input | Q_SQL by C query posteriors; Q_SQL by Q_SQL overlap matrix; N by C output | Top-6 candidate pruning; 15 overlap/assignment updates | None; raw ECE/Brier | Shared entropy-weighted record-to-query readout; QEQ disabled |
| Mirage+* | SQL protected incidence, query volumes and mean query co-occurrence; no Range/ANN/Dynamic fitting input | Two features per SQL response; up to C clusters; N by C output | Seeded KMeans, n_init=10; 0.15 trimming quantile | None; raw ECE/Brier | Same readout; QEQ disabled |
| REMIN* | Range incidence transpose; no SQL/ANN/Dynamic fitting input | N by Q_R binary incidence; d=min(8,max(1,min(N,Q_R)-1)); d=8 in the declared setting | Randomized truncated SVD and 15-neighbor distance-weighted Euclidean KNN | None; raw ECE/Brier | Same readout; QEQ disabled |
| ALERT* | SQL, Range, ANN and observed Dynamic leakage graphs | N by 4N = 5000 by 20000 graph matrix; 24 spectral + 4 standardized degree features = 28 | Histogram gradient boosting: 80 iterations, depth 5, learning rate 0.08, L2=1 | None; raw ECE/Brier | Same readout; QEQ disabled |
| ALERT+OOF* | Exactly the ALERT* graphs, features and full-anchor raw predictor | Same 28 features; three heldout anchor folds for postprocessing | Same classifier; same unique anchor budget | OOF correctness confidence and independent scalar temperature | Copies ALERT* raw Q_Acc exactly; QEQ disabled |

An identical environment receipt does not imply that every adapter consumes every modality. In particular, the first two adapters fit SQL-only predictors, REMIN* fits a Range-only predictor, and ALERT* uses all four graph channels. The common query evaluator reads all observed query-response sets after each record predictor is frozen.

## Precise algorithms and hyperparameters

### S-Leak*: SQL histogram, pruning and overlap propagation

The source is `baselines/passive_adaptations.py::predict_sleak_adapted`, called by `baselines/benchmark_revision.py::run_private_comparison` through `passive_view`. Define the Laplace-smoothed anchor prior pi_c=(count_A(c)+1)/(|A|+C). For each nonempty SQL response R_q, an anchor-hit histogram h_q initializes Q_q=(h_q+0.25)/(sum(h_q)+0.25C). If no anchor is present, initialize Q_q proportional to exp(-15*abs(|R_q|/sum_j|R_j|-pi)). Keep the largest max(2,ceil(0.6C))=6 entries and normalize to obtain Q_pruned. Form a zero-diagonal query graph with Jaccard weights |R_i intersection R_j|/|R_i union R_j| and row-normalize with denominator floor 1e-12. Starting at Q_pruned, perform exactly 15 updates. When Q_SQL>=C, solve a Hungarian assignment on the first C query rows using costs -log(clip(Q,1e-6,1)); set a bonus of 0.15 at those assigned positions, then update Q=0.75Q_pruned+0.25*(0.8*A_qq*Q+0.2*bonus) and row-normalize. If Q_SQL<C, use Q=0.75Q_pruned+0.25*A_qq*Q without assignment. Record scores are 0.5*pi plus the sum of final Q_q over SQL responses containing the record, followed by row normalization with floor 1e-12. **There is no IDF weight, graph diffusion step or multi-modal fusion in this adapter.** The seed argument is unused by this function.

```text
SLEAK(SQL_RESPONSES, ANCHORS, LABELS):
  drop empty SQL responses; estimate pi from anchor counts plus one
  initialize query rows by anchor histograms or normalized response-volume fallback
  prune each query row to the largest max(2,ceil(0.6*C)) entries; normalize
  build the full Jaccard query graph; set diagonal zero; row-normalize
  repeat 15 times:
    message = JaccardGraph * previous_query_rows
    if number_of_queries >= C:
      assignment = Hungarian(-log(clip(previous_query_rows[first C],1e-6,1)))
      bonus[first C, assignment] = 0.15; all other bonus entries = 0
      query_rows = 0.75*pruned + 0.25*(0.8*message + 0.2*bonus)
    otherwise: query_rows = 0.75*pruned + 0.25*message
    normalize query rows
  record_scores = 0.5*pi + incidence_transpose * query_rows
  return normalized record_scores
```

### Mirage+*: SQL volume/overlap clustering

The source is `baselines/passive_adaptations.py::predict_mirage_adapted`, using the same `passive_view` and prior pi. Build binary M with shape Q_SQL by N from nonempty protected SQL responses. Set v=M*1 and o=mean_rows(M*M^T), **including the diagonal contribution**. The two query features are v/max(max(v),1) and o/max(max(o),1); there is no cosine-similarity matching or record-feature L2 normalization. Cluster these two-dimensional rows using KMeans with n_clusters=min(C,Q_SQL), init="k-means++", n_init=10, max_iter=300, tol=1e-4, algorithm="lloyd", copy_x=True, verbose=0 and random_state=seed. Within each cluster, sum incidence columns to obtain record frequency f. Compute the 0.15 quantile of its strictly positive entries using NumPy's default linear quantile; retain frequencies at or above that threshold. The cluster class vector is the frequency-weighted anchor-label histogram, normalized, or pi if the anchor mass is zero. Sum retained_frequency*cluster_class_vector across clusters, add 0.35*pi, and row-normalize with denominator floor 1e-12. Range, ANN and Dynamic inputs are not used by this predictor.

```text
MIRAGE(SQL_RESPONSES, ANCHORS, LABELS, seed):
  drop empty SQL responses; build binary query-record incidence M; estimate pi
  features = [row_sum(M)/max_volume, row_mean(M*M^T)/max_mean_overlap]
  clusters = seeded KMeans(features, min(C,query_count), n_init=10)
  scores = zero matrix with shape N by C
  for each cluster:
    f = sum of its incidence rows
    threshold = quantile(f[f>0],0.15), or zero when no positive frequency exists
    retained = f where f>=threshold, zero elsewhere
    class_vector = weighted anchor-label histogram, or pi when its mass is zero
    scores += retained * normalized(class_vector)
  return row_normalize(scores + 0.35*pi)
```

### REMIN*: passive Range SVD and distance-weighted KNN

The source is `baselines/benchmark_revision.py::predict_remin_passive_adapted`. Use the public simulator's Range incidence matrix B_R, which retains only responses with at least two handles, and fit TruncatedSVD to B_R^T. There is no extra centering, scaling or row normalization. Set d=min(8,max(1,min(shape(B_R^T))-1)), hence d=8 for the declared benchmark. TruncatedSVD uses algorithm="randomized", n_iter=5, n_oversamples=10, power_iteration_normalizer="auto", tol=0 and random_state=seed; its fit_transform returns the N by d representation U*Sigma. Fit KNeighborsClassifier on the anchor rows with K=min(15,|A|), weights="distance", metric="minkowski", p=2, algorithm="auto", leaf_size=30, metric_params=None and n_jobs=None. Thus the effective vote kernel is **1/distance in the SVD embedding**, without a Gaussian/RBF kernel or bandwidth parameter. If any selected neighbors have zero distance, scikit-learn gives weight only to zero-distance neighbors. Expand class probabilities into C columns through `_expand`: unseen classes start at 1e-12, predicted-class columns are overwritten with classifier probabilities, then rows are normalized. No active injection or poisoning occurs.

```text
REMIN(RANGE_INCIDENCE, ANCHORS, LABELS, seed):
  X = transpose(RANGE_INCIDENCE)
  d = min(8,max(1,min(shape(X))-1))
  Z = randomized_truncated_SVD_fit_transform(X, d, seed)
  fit distance-weighted Euclidean KNN(K=min(15,anchor_count)) on Z[anchors]
  return expand_to_C_classes_and_normalize(predict_proba(Z))
```

### ALERT*: four-graph spectral features and histogram gradient boosting

The sources are `baselines/benchmark_revision.py::alert_features`, `alert_probabilities` and `_expand`. Concatenate the four supplied sparse graphs horizontally: H=[G_SQL,G_Range,G_ANN,G_Dynamic], of shape N by 4N. Apply TruncatedSVD with n_components=24 and the same randomized-SVD settings above, using random_state=seed. For each graph compute d_m=G_m*1 and append (d_m-mean(d_m))/max(std(d_m),1e-8), where std uses ddof=0. The feature vector therefore has **28 dimensions**, not 24. Fit HistGradientBoostingClassifier only on authorized anchor rows: loss="log_loss", max_iter=80, max_depth=5, learning_rate=0.08, l2_regularization=1.0 and random_state=seed. Remaining defaults are max_leaf_nodes=31, min_samples_leaf=20, max_bins=255, max_features=1.0, categorical_features="from_dtype", class_weight=None, monotonic_cst=None, interaction_cst=None, early_stopping="auto", validation_fraction=0.1, n_iter_no_change=10, tol=1e-7, scoring="loss", warm_start=False and verbose=0. Under scikit-learn 1.9.1, the 500-anchor training sets are below the automatic early-stopping size threshold. Spectral features use all unlabeled records; no non-anchor class labels enter feature construction or fitting. Probabilities use the same `_expand` rule as REMIN*.

```text
ALERT_FEATURES(GRAPHS, seed):
  H = horizontal_stack(SQL, Range, ANN, Dynamic)
  spectral = randomized_truncated_SVD_fit_transform(H,24,seed)
  degrees = standardized row sums of each of the four graphs
  return column_stack(spectral,degrees)
ALERT(FEATURES, FIT_ANCHORS, LABELS, seed):
  fit the specified histogram-gradient classifier on FIT_ANCHORS
  return expand_to_C_classes_and_normalize(predict_proba(FEATURES))
```

### ALERT+OOF*: same-budget correctness and temperature calibration

The source is `baselines/benchmark_revision.py::run_private_comparison`, calling public `crossleak_q/engine.py::_folds`, `compute_method_metrics` and `fit_and_apply_calibration`. Reuse the exact full-anchor ALERT* raw posterior and the same label-free 28-dimensional features. Split the existing anchor labels with three stratified shuffled folds, random_state=seed; feasible fold count can decrease for small classes. In each fold, fit the same classifier with random_state=seed on training anchors and collect predictions for heldout anchors. No additional labeled records are acquired. For correctness confidence, fit a nonnegative-slope Platt model on logit(clip(max(P_OOF),1e-6,1-1e-6)), with initial slope/intercept (1,0), mean logistic loss plus 0.001*(slope^2+intercept^2), slope bounds [0,20], intercept bounds [-20,20] and L-BFGS-B. Independently fit isotonic regression on max(P_OOF), with y_min=0, y_max=1 and out_of_bounds="clip". The final correctness confidence is the clipped equal blend 0.5*Platt+0.5*Isotonic. If all OOF correctness labels are equal, use the constant (correct_count+1)/(|A|+2). Independently minimize multiclass OOF NLL over log-temperature in [log(0.1),log(15)] using bounded scalar optimization with xatol=1e-6. ECE uses correctness confidence; Brier uses softmax(log(P_raw)/temperature). The public metric function floors class probabilities at 1e-12 before normalization. **Raw top-1 predictions remain frozen, and Q_Acc is copied directly from ALERT*.** This is a calibration control, not evidence for a separately implemented Obfuscation-Aware method.

```text
ALERT_OOF(FEATURES, ANCHORS, LABELS, seed):
  raw = ALERT(FEATURES,all anchors,labels,seed)
  for train,heldout in public_stratified_folds(labels,3,seed):
    OOF[heldout] = ALERT(FEATURES,train,labels[train],seed)[heldout]
  temperature_posterior, correctness_confidence = public_calibration(OOF,labels,raw)
  retain raw record argmax and the raw ALERT query predictions
  report ECE(correctness_confidence), Brier(temperature_posterior)
```

## Shared graph construction, query evaluation and budgets

ALERT graph inputs come from `crossleak_q/simulation.py::_build_sparse_cooccurrence`. Protected response cliques are sampled to at most 80 handles with a local RNG seeded 12345. A sampled edge receives weight 1/(log2(m+1)*(sample_size-1)), where m is the original protected response size. Duplicate edges are summed and self-edges removed. Directed top-neighbor caps are 25 for SQL/Range and 20 for ANN/Dynamic, then (W+W^T)/2 is normalized as D^(-1/2)*W*D^(-1/2). Final symmetric degrees may exceed those directed caps. Dynamics are derived only after per-epoch defense transformation. SQL/Range raw response limit is 60 and ANN k=18 under the declared workload. Every static modality has 96 query plans and 156 real responses; default Pancake adds 420 cover events per modality. These graph volume weights are not an IDF operation inside S-Leak*.

All five adapters use `raw_metrics` and the same public `crossleak_q/propagation.py::evaluate_query_recovery` readout with `use_qeq_refinement=False`. Clip record probabilities to [1e-9,1], overwrite authorized anchor rows with their observed one-hot labels, square and row-normalize them, then weight each record by (1-H(P)/log(C))^2+1e-4; anchor weights are 2.5. Sum weighted sharpened posteriors over each observed response, normalize with floor 1e-12, and take the class argmax. Empty responses retain the uniform class vector. QEQ's three query-query propagation iterations are disabled for every comparator. Main Q_Acc includes all events: 468 normally, 1728 for default Pancake. The real-query-only denominator is an auxiliary reporting choice, not a fitting feature. ALERT+OOF* reuses ALERT* query predictions rather than using its temperature-scaled posterior for a new readout.

S-Leak*, Mirage+*, REMIN* and ALERT* report ECE on raw max-class confidence with ten equal-width bins and multiclass Brier on the raw posterior. There are zero evaluation-label hyperparameter searches for any comparator. All use the same unique anchor IDs and observed labels; transductive unlabeled graph/incidence construction does not consume non-anchor target labels. Library versions are pinned by the runtime receipts; complete estimator defaults are also recorded in [estimator_parameters.json](../verification_artifacts/baseline_receipts/estimator_parameters.json).

## Source/result binding and public evidence

The formal execution path is the serial full-suite driver -> `collect_dataset_suite` -> `run_private_comparison` -> the adapter functions above. The observed four local baseline-source SHA-256 values and driver SHA-256 match those embedded in every stored main-result row. The five published result-file fingerprints match their local files. All 300 comparator-case metric vectors (1800 scalar values) match the independently recorded query-denominator study, with maximum absolute difference 0. Main-table aggregate means and sample standard deviations also match their 60 seed rows. These checks concern the recorded five-comparator suite; they establish no code/result binding for the unrecorded Obfuscation-Aware label.

The adapters remain outside the public executable tree. The complete procedures above and the pinned estimator configuration provide an independent reimplementation specification without distributing the local comparison harness. Relative source identifiers refer to the author's inspected local files, not bundled public implementations.

- [Source/result consistency receipt](../verification_artifacts/baseline_receipts/source_result_consistency.json)
- [300 input matches](../verification_artifacts/baseline_receipts/input_matches.csv) and [60 expected protected-input receipts](../verification_artifacts/baseline_receipts/input_receipts.json)
- [180 outer-fold matches](../verification_artifacts/baseline_receipts/outer_fold_matches.csv), comparing ALERT+OOF* against stored Full folds
- [Core runtime fingerprints](../verification_artifacts/nested_gating/runtime_fingerprints.json)
- [45 paired gating records](../verification_artifacts/nested_gating/per_seed/paired_metrics.csv)

Baseline input receipts certify the shared protected environment, trajectory, anchors and evaluation set. The 180 OOF receipts apply specifically to ALERT+OOF*; the other four comparators do not claim an OOF calibration stage. The runtime fingerprint receipt separately identifies six byte-identical inference dependencies and three unused export wrappers whose section names differ; whole-package byte identity is not claimed.
