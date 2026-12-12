# CrossLeak-Q Verification Supplement (IEEE TDSC)

**Manuscript:** *CrossLeak-Q: Modeling Multi-Source Leakage Amplification and Calibrated Privacy Risk in Hybrid Dynamic Encrypted Search*

**Public repository:** `https://github.com/ytaoLee/CrossLeak-Q`

**Measurement source commit:** `bfedc180ad2fd73232fbfa2c6e473f843c2b32d2` (`bfedc180`)

**Hardware / Runtime Environment:** 13th Gen Intel Core i7-13700KF, serial single-thread (`OMP_NUM_THREADS=1`, 1 dataset worker), Python 3.12.10, NumPy 2.5.1, SciPy 1.18.1, scikit-learn 1.9.1, FAISS-CPU 1.16.1, `N=5,000`, `K=10`, seeds `42..46`, sample std `ddof=1`.

---

## 1. Artifact Traceability Matrix

Core inference and simulation modules (`crossleak_q/engine.py`, `crossleak_q/propagation.py`, `crossleak_q/simulation.py`) are byte-identical across main-benchmark and mechanism-control runs.

| Manuscript Item | Experiment / Claim | Public Entry Point | Key Configuration | Verification Receipts |
|---|---|---|---|---|
| **Tables IV–V, Fig. 2** | 12-scenario main benchmark (3 datasets $\times$ 4 profiles, 5 seeds) | `scripts/run_full_experiments.py` (own method); task-adapted comparator specifications (Section 2 below) | `N=5000`, `rho=0.10`, `limit=60`, `k=18`, `96` plans / `156` real resp. (+1,260 Pancake cover), seeds `42..46` | `300/300` trajectory/anchor hash matches; `180/180` outer-fold ID matches (`ALERT+OOF*` vs `CrossLeak-Q`) |
| **Table VI, Fig. 3(a)** | Context weights `(a_S/a_R/a_A)`, expert weights `w_*`, modality progression, full-path ANN removal | `scripts/run_deep_mechanisms.py` & `scripts/run_controls_and_diagnostics.py` (`crossleak_q/controls.py`) | Default workload; full-path ANN excised from EBHP, diffusion, context, Joint-Disc, QPDT across all 60 runs | `60/60` matched pairs; conditional `+0.41±0.23 pp` across `50/60` runs with `w_ANN <= 1e-8` |
| **Fig. 3(b), §VII-B** | Matched SR-DSSE dynamics (`T in {1,2,4,8,12}`) & paired nested-gating diagnostic (`T in {1,4,8}`) | `scripts/run_deep_mechanisms.py` & `scripts/run_nested_gating_diagnostic.py` | Fixed 96 plans / 156 real resp. per modality; Arm 1 (`Two-Stage Current`) vs Arm 2 (`Strict Nested-OOF Gate`) | `45/45` replay matches; `540/540` fold-isolation & counterfactual label checks; `1,620/1,620` inner-subfold checks |
| **Table VII, Fig. 3(c)–(d)** | 10-bin reliability, Top-10%/20% auditing, per-seed tail bias at `p_cal>=0.9`, outer vs final raw shift | `scripts/run_full_experiments.py` & `scripts/run_controls_and_diagnostics.py` | 3-fold outer / 3-fold inner nested cross-fitting; separated `y_hat`, `p_cal`, `P_temp` | Pooled + per-seed (`ddof=1`) bias logged across all 12 regimes; outer vs final shift on same 4,500 non-anchor records |
| **Fig. 4(a)–(d), §VII-D** | Anchor ratio (`2%–20%`), label noise (`0%–30%`), non-IID `skew=2.0`, SEAL Pareto (`1x–4x`), cold scaling (`N=1k..10k`) | `scripts/run_ablation_and_sensitivity.py`, `scripts/run_pareto.py` | Fresh inference cache, 1-thread CPU; `calibration_s` timed separately from outer-OOF core | 5 seeds (`42..46`) across all 3 datasets; `skew=2.0` exports full Acc/ECE/Brier/`p>=0.9` |
| **§VII-D (Response-Cap & ANN-Noise)** | `limit in {60, 200, None}` on None & SEAL; fixed `sigma_ANN in {0.04, 0.08}` on None vs SR-DSSE | `scripts/run_controls_and_diagnostics.py` (`crossleak_q/controls.py`) | Separate 3-dataset macro means for `None` and `SEAL`; matched fixed-noise pairs | `30/30` fixed-ANN-noise `None` vs `SR-DSSE` pairs have identical trajectories & metrics |
| **Table VIII, Fig. 5(a)–(b)** | Component ablation + `Simple-Core` + `Equal Log-Linear` + `Equal Arithmetic` | `scripts/run_ablation_and_sensitivity.py` & `scripts/run_controls_and_diagnostics.py` | `Simple-Core` = equal-sum diffusion + Ridge + inner convex fusion + outer calibration (`0.54 s`) | Paired 5-seed `Full - Control` (`ddof=1`) across all 12 scenarios & SEAL-only |
| **Table IX, §VII-E** | Weak coupling (`SQL=0.35/0.30, Range=0.30`) & Redundant vs Complementary control | `scripts/run_ablation_and_sensitivity.py` & `scripts/run_controls_and_diagnostics.py` | Single-view accuracy matched within `1 pp` at `limit=None` (`29/30` pairs `<=1 pp`, max `1.16 pp`) | Uncapped macro `Complementary - Redundant = +4.45±0.46 pp` (`SIFT1M/None = -0.68 pp`) |

---

## 2. Executed Baseline Adaptation Specifications

The source-derived [Baseline Adaptation Specification](BASELINE_ADAPTATION_SPEC.md)
is the executable-method reference. It gives complete algorithms, pinned estimator
parameters, calibration and query-readout rules, local source identifiers and
reimplementation pseudocode. The recorded five-comparator suite is:

| Comparator | Actual fitting input and model | Declared source-method context |
|---|---|---|
| S-Leak* | SQL only; smoothed anchor histograms, top-six pruning, 15 Jaccard/Hungarian updates; no IDF | IEEE TDSC 2026 task adaptation |
| Mirage+* | SQL only; two volume/overlap features, KMeans and trimmed cluster aggregation | IEEE TIFS 2026 task adaptation |
| REMIN* | Range only; eight-dimensional truncated SVD and 15-neighbor inverse-distance Euclidean KNN; no RBF bandwidth | NDSS 2026 passive task adaptation |
| ALERT* | SQL/Range/ANN/Dynamic graphs; 24 spectral plus four degree features; histogram gradient boosting | USENIX Security 2025 task adaptation |
| ALERT+OOF* | Same 28 ALERT features and raw predictor; same-anchor OOF correctness and temperature calibration | Calibration control |

No implementation or measured result named Obfuscation-Aware was found; no
equivalence to a recorded comparator is asserted. All five recorded comparators
use the same protected environment, anchors and evaluation set, with zero
evaluation-label hyperparameter searches. Their common query evaluator uses
entropy-weighted record-to-query aggregation with QEQ disabled. ALERT+OOF*
retains the raw ALERT* query predictions and record top-1 predictions.

[Input receipts](../verification_artifacts/baseline_receipts/input_matches.csv)
cover 300/300 comparator-case pairs. The
[outer-fold receipts](../verification_artifacts/baseline_receipts/outer_fold_matches.csv)
cover 180/180 ALERT+OOF* folds matched to stored Full folds.
The [source/result receipt](../verification_artifacts/baseline_receipts/source_result_consistency.json)
records source-hash agreement and exact agreement of 1800 comparator metric
values with the stored main benchmark. These are task adaptations rather than
official native-task reproductions; executable comparator code remains outside
the public repository.

---

## 3. Nested-OOF Gating Diagnostic (45 Runs, SR-DSSE, `N=5,000`)

**Protocol:** Shared protected transcripts, anchor sets, outer/inner splits, and final static/dynamic experts (`45/45` replay matches, `180/180` shared final-expert matches, `540/540` fold-isolation and counterfactual label invariance checks, `1,620/1,620` inner-subfold exclusions).
- **Arm 1 (`Two-Stage Current`):** Current `engine.py` stage-2 gate using inner meta-fitted static logits alongside fold-OOF `V_dyn`.
- **Arm 2 (`Strict Nested-OOF Gate`):** Refits the entire static pipeline (`c, a, beta, Joint-Disc, w_static`) strictly outside each gate fold before fitting `w_dyn`.

### Table S1: Default $T=4$ Paired Comparison (`SR-DSSE`, 5-Seed `Mean ± Std`, `ddof=1`)

| Dataset | Arm | $w_{\mathrm{dyn}}$ (Nonzero) | Static NLL (Act.) | Gate NLL (Act.) | $\mathrm{Acc}_\delta$ (%) | $\mathrm{Full}-\mathrm{Static}_\delta$ (pp) | Global Acc (%) | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | Current | `0.1056 ± 0.0934` (4/5) | `1.2111` | `1.2053` | `64.71 ± 1.34` | `+0.39 ± 0.43` | `54.89 ± 0.52` | `0.5565` | `0.0340` |
| CIFAR-10 | Strict | `0.1150 ± 0.0971` (4/5) | `1.2160` | `1.2093` | `64.58 ± 1.44` | `+0.26 ± 0.49` | `54.87 ± 0.53` | `0.5566` | `0.0340` |
| COCO-CLIP | Current | `0.0323 ± 0.0571` (2/5) | `1.2089` | `1.2079` | `63.88 ± 2.75` | `-0.13 ± 0.29` | `54.16 ± 1.53` | `0.5734` | `0.0435` |
| COCO-CLIP | Strict | `0.0442 ± 0.0663` (2/5) | `1.2202` | `1.2186` | `63.93 ± 2.76` | `-0.08 ± 0.26` | `54.17 ± 1.53` | `0.5734` | `0.0444` |
| SIFT1M | Current | `0.1082 ± 0.1104` (5/5) | `1.1406` | `1.1344` | `64.34 ± 3.49` | `-0.05 ± 0.28` | `56.72 ± 1.35` | `0.5610` | `0.0531` |
| SIFT1M | Strict | `0.1261 ± 0.0995` (5/5) | `1.1531` | `1.1462` | `64.52 ± 3.39` | `+0.13 ± 0.69` | `56.75 ± 1.36` | `0.5610` | `0.0535` |
| **Macro-3** | **Current** | **`0.0820 ± 0.0654` (11/15)** | **`1.1868`** | **`1.1825`** | **`64.31 ± 1.35`** | **`+0.07 ± 0.12`** | **`55.26 ± 0.67`** | **`0.5636`** | **`0.0435`** |
| **Macro-3** | **Strict** | **`0.0951 ± 0.0684` (11/15)** | **`1.1964`** | **`1.1914`** | **`64.34 ± 1.29`** | **`+0.11 ± 0.21`** | **`55.26 ± 0.66`** | **`0.5637`** | **`0.0439`** |

### Table S2: Paired Differences (`Strict - Current`, Macro-3 Across $T \in \{1, 4, 8\}$)

| Rounds $T$ | $\Delta w_{\mathrm{dyn}}$ | $\Delta(\mathrm{Full}-\mathrm{Static})_\delta$ (pp) | $\Delta\mathrm{Acc}_{\mathrm{global}}$ (pp) | $\Delta\mathrm{Brier}$ | $\Delta\mathrm{ECE}$ |
|---|---:|---:|---:|---:|---:|
| $T=1$ | `+0.0068 ± 0.0070` | `+0.007 ± 0.056` | `+0.001 ± 0.010` | `+0.00001 ± 0.00004` | `-0.00010 ± 0.00119` |
| $T=4$ | `+0.0130 ± 0.0086` | `+0.035 ± 0.126` | `+0.006 ± 0.021` | `+0.00002 ± 0.00012` | `+0.00041 ± 0.00041` |
| $T=8$ | `+0.0135 ± 0.0078` | `+0.055 ± 0.160` | `+0.009 ± 0.025` | `+0.00005 ± 0.00014` | `-0.00025 ± 0.00087` |


The default and interval-scan aggregate statistics and validation counts are
available in [the diagnostic summary](../results/nested_gating_diagnostic_summary.txt).
The independent [diagnostic entry point](../scripts/run_nested_gating_diagnostic.py)
uses only the public `crossleak_q` modules. Run it from the repository root:

```bash
python -B scripts/run_nested_gating_diagnostic.py --data-root data --datasets CIFAR-10 COCO-CLIP SIFT1M --seeds 42 43 44 45 46 --update-intervals 1 4 8 --output-dir ../nested-gating-results
```

The two arms share each protected trajectory, anchor and evaluation set, outer
and gate-fold indices, and final static/dynamic experts. The strict arm refits
the entire static pipeline outside each gate fold before fitting the dynamic
coefficient. Separate outer-heldout scores fit each arm's correctness and
multiclass-temperature postprocessors. NLL is measured on each arm's own
delta-active gate-training inputs; the solver also includes the same quadratic
weight penalty. Strict gate-fold static fits use fewer anchors than the shared
final static fit, so the contrast includes that training-size transfer boundary.

Changes in the dynamic coefficient do not imply uniform accuracy or calibration
gains. Brier uses the separately temperature-scaled class posterior; ECE uses
binary correctness confidence. Raw top-1 predictions remain unchanged by either
postprocessor. Five-seed macro statistics average datasets within each seed,
then compute sample standard deviation across seeds (`ddof=1`).
