# STATUS.md

## Current Objective

Revise the ADMET active-learning manuscript in response to the mentor's major-review concerns. Work through the ordered task queue below **one task at a time**. Do not begin a later task until the active task is completed, validated, and recorded here, or is explicitly marked blocked.

The locked benchmark protocol and scientific invariants remain defined in `AGENTS.md`. The new sensitivity studies are protocol extensions and must use separate split/output/analysis roots; they must not overwrite or silently modify the validated benchmark artifacts.

## User-Directed Targeted Transform Sensitivity — ANALYSIS COMPLETE 2026-12-19

The user authorized a small targeted run to assess how the original
training-pool target-transform fit and target-informed initialization affect
the acquisition conclusions. `TARGETED_TRANSFORM_SENSITIVITY.md` prespecifies
two transformed endpoints (HLM CLint and Efflux), ten paired seeds, both
backends, and Random/Epistemic/Core-set acquisition. The new 40 cells keep the
locked strict-cluster partition and target-stratified initial 200 molecules,
but fit transform parameters only on those 200 labels. The original benchmark
and completed Task 10 cluster arm provide the two comparison arms. This
isolates transform fit scope in the original-versus-new comparison; the
new-versus-uniform comparison tests the complete initialization workflow.
Endpoint-wide transform-family choice remains a disclosed caveat.

The group script `slurm/transform_fit_sensitivity/run_group.sbatch` maps 40
cells into five sequential eight-cell array tasks, throttled to one active
task and capped at 24 hours per task. Split identity, availability of all
original and Task 10 comparison prediction files, 40 empty unique output
roots, shell/Python syntax, and `sbatch --test-only` passed. Submitted as
SLURM array **4600** on `openlab-queue`; at submission it was pending for
resources. New outputs are isolated under ignored
`out_transform_fit_sensitivity/target_stratified_initial_fit/`. The paired
analysis is implemented in `code/shared/transform_fit_sensitivity_analysis.py`;
no result is claimed before all cells and metadata pass validation.

All five SLURM groups finished with exit code 0 by 09:22 CET on December 18.
The 40 cells produced 120 method metrics files and 1,320 test prediction files.
The prespecified validation and paired analysis passed on December 19, yielding
7,920 curve rows and 96 tests. None of the 16 primary contrasts survived BH
correction (minimum q = 0.453). No secondary contrast survived correction in
its family. No test prediction in the compared cluster runs reached the
inverse-transform cap. Outputs are in `analysis/transform_fit_sensitivity/`.
The manuscript now reports the study in Results and discusses its scope in
Limitations. The supplement includes all 16 primary contrasts with their
intervals and adjusted q-values. The internal response map was updated for
the two transform comments.

## User-Directed JCIM Review Response — IN PROGRESS 2026-12-03

The user asked for a point-by-point review response and careful verification of disputed comments. The local confidential response map now records the completed Task 10 results as well as the remaining experiments. The manuscript and reviewer-response work remains in progress.

- Corrected the prior-work characterization of Bailey, Masood, Yang, Yin, and Chen against their primary publications. The reviewer is right that the old two-strategy/two-endpoint generalization was false; the review's separate count of five datasets for Masood is not supported by Masood's paper, which reports Tox21 and ClinTox.
- Clarified that the original benchmark fits target transforms on all training-pool labels, including not-yet-acquired labels, but not validation or test labels. This is retrospective pool-label leakage and remains a scientific limitation until a corrected eight-endpoint rerun. The completed similarity study uses initial-label-only fitting. Added per-seed power parameters and a seed-0 before/after distribution figure to the supplement.
- Clarified the organizer blind-test distinction, fixed hyperparameters, batch-size choice, single-task rationale, descriptor choices, and NLL equation. Added acquisition-signal and mean-rank summaries. Qualified the released `covdrop` implementation as a greedy COVDROP-style variant rather than Bailey's exact optimizer. Replaced Figure 1's molecule icon and the ambiguous UMAP panel; regenerated the remaining KSOL cluster-size figure from locked split artifacts.
- Wrote `jcim_review_response.tex` as a local, Git-excluded confidential response map. It distinguishes completed manuscript edits from open RF-AL, fusion/single-head, training-error, independent-dataset, policy-schedule, and original-transform-rerun experiments. It must not be published or submitted as a completed rebuttal while those points remain open.

## User-Directed Task 10 Similarity Gradient — COMPLETED 2026-12-10

The user selected the random → Bemis–Murcko scaffold → strict cluster
sensitivity study as the next task. This explicit direction supersedes the
queue order while Task 9 remains blocked.

- Prespecified the three-endpoint, two-backend, ten-seed design in
  `TASK10_SIMILARITY_GRADIENT.md`. Each mode has uniform, label-free initial
  selection of 200 molecules, ten rounds of 48, and the same three methods:
  random, Epistemic Top-k, and Core-set.
- Added label-free random and whole-scaffold partitioning, a dedicated split
  builder, and structure-only test/train overlap diagnostics. All 90 split
  bundles were generated under ignored `outputs_splits_similarity/` and
  validated for disjoint partitions, no scaffold/cluster crossover in their
  respective modes, consistent endpoint populations, initial budget, and
  sufficient ten-round acquisition pool. The locked benchmark roots were not
  edited.
- Structure-only diagnostics over all 90 cells confirm that median nearest-
  train ECFP similarity decreases random → scaffold → cluster for every
  endpoint/seed pair (30/30). The scaffold arm has zero train/test Murcko
  scaffold overlap, whereas the cluster arm can retain scaffold overlap;
  this distinction is documented in the study plan.
- Added an explicit target-transform fitting scope to both backend entrypoints.
  The study will fit transform parameters on initial labeled data only and
  hold them fixed across rounds; the default legacy behavior remains available
  for reproduction of the original benchmark. This avoids fitting on labels
  of unacquired pool molecules in the new study.
- Prepared `slurm/similarity/run_cell.sbatch` and seed-paired learning-curve,
  final-round, and split-interaction analysis. The original array and recovery
  arrays completed all 180 model cells by 2026-12-10. The full joint validator
  passed all 90 paired split/seed/endpoint cells, including acquisition identity.
  All 540 method trajectories reached round 10. The analysis produced 11,880
  curve rows, 2,160 per-seed summaries, and 288 paired tests.
- The prespecified primary RMSE rounds-1--10 analysis found no BH-significant
  split interaction among 36 comparisons (minimum q=0.650). Three of 36
  within-split acquisition comparisons beat matched random after correction:
  Deep-Ensemble Core-set and Epistemic on cluster Efflux (q=0.035 each) and
  MC-Dropout Core-set on scaffold KSOL (q=0.047). These do not establish
  similarity-dependent acquisition benefit.
- A single MC-Dropout random-split Efflux seed-3, random-policy round-6 test
  prediction was capped at 1,000,000 during inverse Box--Cox transformation;
  round RMSE reached 48,112.24. This dominates the corresponding mean AL-minus-
  random effects. The manuscript/supplement disclose it and the full-scale
  curve includes an ordinary-range inset. The original locked benchmark was
  not changed. Validated figures, CSVs, and split artifacts were subsequently
  published to GitHub at commit `32ff359`; full raw run trees remain local.
- Added the completed study to `paper.tex`, `supplementary.tex`, and the local
  confidential response map. All three TeX sources compile with Tectonic.
- A one-seed, one-endpoint, one-round CPU smoke for both backends passed on the
  HLM CLint scaffold split with initial-label-only transform fitting. Both
  output schemas and the joint backend validator passed; run metadata records
  the transform fit scope and the 200 → 232 labeled-count change. Focused
  split tests (3), analysis arithmetic tests (1), existing paired-analysis
  tests (6), Python compilation, shell syntax, and `sbatch --test-only` passed.
  The smoke used a two-member ensemble and fast mode; the later full paper-mode
  CUDA cells all completed as described above.

## User-Directed Manuscript Revision — Completed 2026-09-18

The user's explicit manuscript-edit request takes precedence over the queued experimental work for this revision; Task 9 remains blocked pending recovery authorization.

- Restored the pre-stress-test question title, “When Does Active Learning Improve ADMET Prediction?”, as documented in Task 6's history.
- Simplified the abstract and balanced the Introduction, Results, endpoint interpretation, and Conclusion around endpoint-specific acquisition patterns, backend comparisons, and predictor strengths.
- Replaced the custom extrapolation label with “Strict Chemotype Cluster Split”; removed stress-test framing while retaining the held-out-cluster design and scope qualifications.
- Retained statistical Methods and numerical result tables; consolidated repeated discussion of correction-related limitations into a brief Limitations paragraph. Moved the detailed Efflux interval caveat alongside interval interpretation.
- Updated the included overview figure (`toc.tex`) to match the terminology and narrative. Scientific outputs, protocol, and supplementary source were not changed.
- Validation: wording audit, exact comparison of all four numerical result-table bodies against the pre-edit manuscript, bibliography check, and targeted `git diff --check` passed. Tectonic compilation succeeded (21 pages); targeted visual inspection of the title/abstract and overview figure found no clipping or layout issues. One minor overfull box (2.93 pt) and bibliography underfull warnings remain. Generated validation files are isolated under `/tmp/manu_tone_check/`.

## Mentor-Version Follow-up — Completed 2026-09-18

After the user replaced `paper.tex` with the mentor's version, reviewed that file afresh against the six editorial notes. This follow-up supersedes the earlier manuscript revision above wherever the mentor's text differs.

- Already addressed: the mentor removed the stress-test title and added “A Multi-Endpoint Benchmark”; the Introduction now has three explicit research questions and a shorter benchmark explanation. Preserved that title, research questions, Introduction structure, and editorial comments.
- Remaining items fixed: simplified the technical abstract; balanced the Results and Conclusion; removed repeated correction caveats from the opening narrative; added a brief statistical-resolution limitation; standardized the rendered split name to “Strict Chemotype Cluster Split”; removed residual rendered stress-test framing.
- Preserved the statistical Methods and all four numerical result-table bodies. Kept the mentor's commented-out earlier prose as non-rendering editing history. Corrected a missing verb and a typographic apostrophe that the TeX font could not render.
- Only `paper.tex` and this status record changed during the follow-up. No scientific artifacts, protocol, or supplementary source changed; the existing updated `toc.tex` remains compatible.
- Validation: checks confirmed the mentor's title and research questions are preserved, numerical tables and bibliography are unchanged, and the remaining editorial requirements are satisfied in rendered prose. Tectonic compilation and rendered-PDF wording checks passed; title/abstract visual inspection found no clipping. Only the minor 2.93 pt overfull box and bibliography underfull warnings remain. Validation artifacts are isolated in `/tmp/manu_mentor_followup_check/`. Task 9 remains blocked pending recovery authorization.

## Final Manuscript Pass — Completed 2026-09-18

User requested a final error check of the current manuscript; Task 9 remains blocked pending recovery authorization.

- Corrected grammar, an ambiguous initialization pronoun, and an unnumbered-section reference. Preserved the mentor's title, research questions, and Introduction structure.
- Checked calibration against `mc_dropout/mc_predict.py`, `ensemble/ensemble_calibration.py`, and the locked endpoint/config definitions. Corrected the Methods to distinguish bin-specific bisection scales from Efflux's transformed-scale c--tau calibration (including its 1.10 safety multiplier), and disclosed sparse-bin fallback behavior. Removed the incorrect claim that Efflux's c is bounded by 32 and the unsupported “super-exponential” characterization. This is a documentation correction; no calibration code or scientific protocol changed.
- Corrected metric-scale reporting: RMSE/MAE/width in original units, NLL on the transformed target scale. Corrected actionability captions to define raw differences, next-round differences of changes, and final-round differences separately; noted that pooled medians span heterogeneous endpoint units.
- Removed the claims that all acquisition functions consume uncertainty, that high mutual information guarantees error reduction, and that model count directly implies the wall-clock overhead. Removed unsupported target-normality/bimodality assertions and distinguished chemical clusters from scaffold partitions.
- All 96 main RMSE table entries match the canonical paired CSVs to displayed precision. Recomputed headline within-backend, cross-backend, and RF comparison counts; all match. All four numerical table bodies are unchanged. Citation keys and reference targets resolve with no duplicate labels.
- Tectonic compile and full-document contact-sheet inspection passed (22 pages). No missing figures, malformed layout, or broken references were found. Validation artifacts are isolated under `/tmp/manu_final_pass/`; no generated outputs were added to git. Only manuscript text and this status record changed.

## Current Scientific State

Paper-ready benchmark roots:

```text
out_mc_dropout_paper_ready/
out_ensemble_paper_ready/
outputs_splits_final/
analysis/final_paper_ready/
```

These roots contain the eight paper endpoints under the matched final configuration (`initial_labeled_size=200`, `dropout=0.20`). Schema validation and joint-backend validation passed through the final common round. MBPB seeds 0, 5, and 6 lack round-10 artifacts for every method in both backends, so the existing analysis uses the final common available round for those matched cases.

The corrected paper-ready analysis treats the ten paired seeds as experimental replicates, uses seed-bootstrap confidence intervals and exact paired sign-flip tests, and applies Benjamini--Hochberg correction within prespecified families. For final RMSE, no acquisition-versus-random comparison survives the adjusted threshold across 48 tests per backend. The earlier molecule-bootstrap results below are historical and must not be used as current inference:

```text
                         Existing CI-significant   Raw sign-flip p<0.05   BH q<0.05/48
MC Dropout                         26                       5                  0
Deep Ensemble                     19                       2                  0
```

The manuscript and supplement use the corrected analysis. Scientific limitations still include the original benchmark's training-pool transform fitting, target-informed initialization, one architecture and dataset, and non-identical BADGE/Core-set implementations across backends.

## Submission Assets

Current manuscript sources and staged assets:

```text
paper.tex
supplementary.tex
toc.tex
supplementary/
clusters.png
uncertainty_quality_vs_acquisition_gain.png
batch_diversity_vs_next_gain.png
overleaf_upload_2026-12-10.zip
```

The December 10 upload ZIP compiles all three TeX documents locally. The root figures, supplementary assets, split artifacts, and validated analysis snapshots are now versioned in GitHub; the ZIP and confidential internal review-response map remain local. A final author proof is still needed after any further scientific revisions.

## Ordered Task Queue

### Task 1 — Correct inference at the seed level (**COMPLETED 2026-07-29**)

Revise `code/shared/paired_analysis.py` so uncertainty over method comparisons includes the paired seed-level differences rather than conditioning on the ten observed seeds.

Required behavior:

- Preserve molecule alignment and per-seed metric calculation.
- Make the mean paired seed-level difference the primary estimand.
- Add a seed-resampling confidence interval (10,000 resamples by default).
- Add an exact two-sided paired sign-flip/randomization test over seed-level differences.
- Add an exact sign test or exact Wilcoxon test as a sensitivity analysis.
- Retain per-seed differences in machine-readable output.
- Treat MBPB's final-common-round rule explicitly and report the actual round range.
- Clearly distinguish the number of seeds from the number of bootstrap replicates.
- Do not overwrite `analysis/final_paper_ready/` during development; use a temporary analysis root.

Validation:

```bash
python3 -m py_compile code/shared/*.py code/ensemble/*.py code/mc_dropout/*.py
python3 - <<'PY'
import sys; sys.path.insert(0, "code")
import shared; print("shared import OK")
PY
```

Add focused synthetic checks where the seed-resampling and exact-test answers are known. Run the corrected analysis against the existing paper-ready outputs only after those checks pass. Record output shapes and key differences here, then activate Task 2.

Completion evidence:

- `code/shared/paired_analysis.py` now uses the mean of molecule-aligned, paired per-seed metric differences as the estimand. Aggregate uncertainty resamples seeds (`B=10,000`), and aggregate rows include exact two-sided sign-flip p-values, exact sign-test sensitivity p-values, seed IDs/differences, and explicit seed/resample counts.
- Final-round aggregation records `round_selection_rule=per_seed_final_common_round`, actual rounds, round counts, and the minimum/maximum. MBPB correctly reports rounds 9--10 with 3 seeds at round 9 and 7 at round 10 in both within-backend and cross-backend outputs.
- Four focused synthetic tests passed, including known exact-test values and a degenerate seed-bootstrap CI. The required Python compile and shared-import gates passed.
- The corrected analysis was run against the paper-ready roots in the noncanonical temporary root `analysis/task1_seed_level_tmp/`; it did not overwrite `analysis/final_paper_ready/`. Shapes were 2,880 per-seed rows and 288 aggregate rows for each within-backend analysis, 3,360 per-seed and 336 aggregate cross-backend rows, and 9,120 combined per-seed rows.
- For the 48 within-backend final-RMSE comparisons, old molecule-only CIs excluded zero in 26 MC-Dropout and 19 Deep Ensemble cases. Corrected seed-resampling CIs exclude zero in 10 and 4 cases, respectively. Exact sign-flip `p<0.05` occurs in 5 and 2 cases; exact sign-test `p<0.05` occurs in 5 and 0. These are unadjusted Task 1 diagnostics, not final manuscript results.

### Task 2 — Add raw p-values and multiple-testing correction (**COMPLETED 2026-07-29**)

Extend the corrected analysis with raw p-values and Benjamini--Hochberg FDR-adjusted q-values. Define hypothesis families before inspecting adjusted outcomes:

1. primary within-backend RMSE family: 48 acquisition-vs-random tests per backend;
2. sensitivity family: all 96 within-backend RMSE tests together;
3. secondary within-backend families: 48 tests per backend and metric;
4. cross-backend families: 56 tests per metric.

Requirements:

- Store family name, family size, raw p-value, BH q-value, and raw/adjusted decision in every aggregate row.
- Keep ACE95 as the calibration-error comparison; do not interpret larger PICP95 as automatically better.
- Mark interval-width inference as conditional on adequate coverage.
- Report unadjusted and adjusted results side by side.
- Do not describe bootstrap tail proportions as formal p-values unless their construction is justified and named precisely.

Validate BH calculations against a small known example and independently recompute each family from the output CSV. Record the final primary RMSE counts here, then activate Task 3.

Completion evidence:

- Aggregate rows now report the prespecified family name and size, exact sign-flip raw p-value and named test method, BH q-value, decision threshold, and unadjusted/adjusted decisions side by side. Within-backend RMSE rows additionally report the pooled 96-test sensitivity-family q-value and decision.
- Families have the prespecified realized sizes: 48 tests for each backend/metric within-backend family and 56 tests for each metric's cross-backend family. The pooled RMSE sensitivity family has 96 tests.
- ACE95 remains the calibration-error comparison, PICP95 remains marked as closer-to-0.95 rather than larger-is-better, and AvgIntWidth rows now carry `inference_condition=conditional_on_adequate_coverage`.
- Bootstrap tail summaries remain explicitly named seed-resample fractions; formal raw p-values are identified as exact two-sided paired sign-flip p-values.
- Six synthetic tests passed, including the known BH example `p=[0.01,0.04,0.03,0.002] -> q=[0.02,0.04,0.04,0.008]`. Required compile and import gates passed.
- The complete corrected analysis was regenerated in `analysis/task2_multiplicity_tmp/` (912 aggregate rows across 18 primary/secondary/cross families). An independent CSV-level implementation recomputed every family and the pooled sensitivity family and matched all stored q-values to absolute tolerance `1e-14`.
- In the primary final-RMSE families, exact sign-flip raw `p<0.05` counts are 5/48 for MC-Dropout and 2/48 for Deep Ensemble. BH `q<0.05` counts are 0/48 for both backends; the pooled 96-test sensitivity correction also yields zero discoveries for both. These outputs remain temporary pending Task 3 archival and manuscript regeneration.

### Task 3 — Regenerate statistical artifacts and rewrite result claims (**COMPLETED 2026-08-13**)

Archive the current inferential outputs, regenerate the paired analysis and supplementary artifacts from the validated paper-ready roots, and update every affected number in `paper.tex`, `supplementary.tex`, `toc.tex`, tables, captions, and figures.

Requirements:

- Report effect sizes, seed-level uncertainty, raw p-values, and BH q-values.
- Include paired seed-level distributions in the supplement.
- Remove or rewrite claims that depend on the old molecule-only confidence intervals.
- Distinguish descriptive improve/worsen counts from multiplicity-adjusted discoveries.
- Add: “Bootstrap resampling estimates uncertainty over ten paired seed-level differences; B=10,000 controls Monte Carlo precision and does not increase the effective number of experimental replicates.”
- Reassess all claims about Core-set, significant wins/losses, and backend superiority.
- Rebuild generated supplementary inputs and the Overleaf upload archive.

Run all structural TeX checks available locally. Compile and visually inspect both documents in a TeX-enabled environment before marking the task complete.

Implementation and validation evidence (2026-08-13):

- Archived the superseded inferential/actionability/supplementary outputs under `analysis/archive_pre_seed_inference_2026-08-13/`, then regenerated canonical paired analysis, actionability diagnostics, and supplementary artifacts under `analysis/final_paper_ready/` from the validated paper-ready model roots.
- Revised `paper.tex`, `supplementary.tex`, and `toc.tex` to report paired-seed effect sizes and CIs, exact raw p-values, BH q-values, and raw/adjusted decisions. Removed the molecule-only significance claims, the old Core-set reliability claim, and all dagger markers from the main RMSE table.
- Added the required statement that `B=10,000` controls Monte Carlo precision without increasing the ten experimental replicates. Added machine-readable paired seed differences and two supplementary paired-seed distribution figures.
- Independently recomputed manuscript headline counts from the canonical CSVs: within-backend RMSE descriptive negative/positive counts are 14/34 (MC Dropout) and 19/29 (Deep Ensemble), raw rejections are 5/48 and 2/48, and BH discoveries are 0/48 and 0/48. The pooled 96-test sensitivity family has zero discoveries. Cross-backend BH discoveries are RMSE 7/56, MAE 5/56, NLL 29/56, ACE95 0/56, PICP95 0/56, and conditional AvgIntWidth 3/56.
- Regenerated staged supplementary tables/figures and rebuilt `overleaf_upload_2026-07-29.zip` (51 files; ZIP integrity check passed). `umap.png` and `clusters.png` remain unavailable locally and were not present in the prior ZIP.
- Python compile/import gates and all six focused statistical tests passed. TeX brace/environment-stack checks, stale-claim assertions, CSV-to-manuscript count checks, and `git diff --check` passed.
- Installed user-local Tectonic 0.17.0 at `~/.local/bin/tectonic` on 2026-08-13. `supplementary.tex` compiles successfully to a seven-page PDF; its contact-sheet visual inspection found no clipping or malformed pages (only three underfull-box warnings). A 20-page structural paper compile also succeeds when temporary clearly labeled placeholders are supplied for the absent `umap.png` and `clusters.png`; visual inspection found no other layout failure (two minor overfull-box warnings).
- The real `umap.png` and `clusters.png` were restored on 2026-08-13. The unmodified `paper.tex` then compiled successfully with Tectonic to a 20-page PDF. Full contact-sheet visual inspection found no clipping, missing figures, malformed tables, or page-layout failure; the log contains only two minor overfull boxes (2.93 pt and 1.11 pt) and two bibliography underfull boxes. The seven-page supplement was also compiled and visually inspected successfully.
- Rebuilt `overleaf_upload_2026-07-29.zip` with both restored figures and all revised manuscript/supplementary assets; ZIP integrity validation passed. Task 3 is complete.

### Task 4 — Rename the covariance variant in presentation (**COMPLETED 2026-08-13**)

Rename the manuscript-facing method from “BatchBALD” to **Noise-Normalized Covariance Acquisition (NN-Cov)**, while preserving the canonical artifact key `batchbald` for reproducibility.

Requirements:

- Update manuscript prose, headings, tables, captions, diagrams, supplementary material, README documentation, and generated display-label mappings.
- State once that NN-Cov is inspired by BatchBALD's information-gain motivation but is not the original joint-mutual-information algorithm.
- State that released artifacts retain the legacy identifier `batchbald`.
- Do not rename existing output directories or rewrite old result files.
- No model rerun is required.

Completion evidence:

- Renamed the manuscript-facing method to **Noise-Normalized Covariance Acquisition (NN-Cov)** throughout `paper.tex`, `supplementary.tex`, `toc.tex`, staged/generated supplementary TeX tables and figures, and `README.md`.
- Added one explicit Methods disclosure that NN-Cov is inspired by BatchBALD's information-gain motivation but is not the original joint-mutual-information algorithm, and that released directories and machine-readable artifacts retain the legacy key `batchbald` for reproducibility.
- Preserved all canonical code/CLI/artifact identifiers and existing output directories as `batchbald`; no result files or model outputs were renamed or rewritten. Added display-label mappings only in `make_supplementary_artifacts.py` and the actionability heatmap.
- Regenerated the actionability figure set and all supplementary artifacts from the canonical analysis roots, then refreshed staged supplementary assets. A display-label audit confirmed that `supplementary.tex` and `toc.tex` contain no manuscript-facing `BatchBALD` label; remaining occurrences in `paper.tex` refer only to the original algorithm/citation or the disclosed legacy identifier.
- Required Python compile/import gates and all six statistical tests passed. `paper.tex` (20 pages) and `supplementary.tex` (7 pages) compiled successfully with Tectonic and were visually inspected via full contact sheets; no clipping, missing content, or malformed layout was found. Only the previously recorded minor box warnings remain.
- Rebuilt `overleaf_upload_2026-07-29.zip`; integrity validation passed.

### Task 5 — Disclose and justify target-informed initialization (**COMPLETED 2026-08-14**)

Revise Methods, Discussion, Limitations, and the supplement to state explicitly that the initial 200 molecules are selected using train-pool target labels through 12-bin regression stratification.

Required points:

- No validation/test labels are used in initialization.
- The construction reduces target-range imbalance in this retrospective benchmark.
- It is not directly realizable in a prospective unlabeled campaign.
- It may provide an unusually informative starting set and help explain why random acquisition is competitive.
- Do not describe it merely as ensuring target-range coverage without this qualification.

No model rerun is part of this task; the ablation is Task 9.

Completion evidence:

- Revised the main Methods split and acquisition descriptions to state explicitly that each 200-molecule initial set is selected using train-pool target labels through seeded stratification over 12 quantile-style regression bins. The text states that no validation or test labels enter initialization.
- Revised the Discussion to identify the target-informed initial set as potentially unusually informative and as one reason subsequent random acquisition may be competitive.
- Revised Limitations to state that this construction reduces target-range imbalance but is not directly realizable in a prospective genuinely unlabeled campaign; it points to the uniform-random and label-free diversity ablation in Task 9.
- Added the same full disclosure to the supplement and updated the generated locked-protocol table. Regenerated and restaged all supplementary artifacts without changing model outputs or split artifacts.
- A focused wording audit confirmed all required points in both manuscript and supplement. Python compile/import gates and all six statistical tests passed. `paper.tex` and `supplementary.tex` compiled successfully with Tectonic; targeted visual inspection of the revised Methods and supplement pages found no clipping or layout failure. Only previously documented minor box warnings remain.
- Rebuilt `overleaf_upload_2026-07-29.zip`; integrity validation passed. No model rerun was performed.

### Task 6 — Narrow the headline to strict chemotype extrapolation (**COMPLETED 2026-08-14**)

Audit the title, abstract, introduction, Results, Discussion, Conclusion, and cover-letter language so the claim is specific to the evaluation regime.

Preferred scope:

> Under strict chemotype-cluster extrapolation, where held-out test chemotypes are absent from the acquisition pool, uncertainty-guided acquisition does not consistently outperform matched random acquisition.

Requirements:

- Do not generalize the result to all ADMET active learning.
- Explain that no acquisition method can select molecules from the held-out test chemotype clusters.
- Present this as a controlled stress test at the difficult end of the distribution-shift spectrum.
- Preserve the current cautious title unless a demonstrably better scoped title is needed.
- Frame the negative/mixed result as a contribution rather than an experimental failure.

No model rerun is required; the split-shift sensitivity study is Task 10.

Completion evidence:

- Retained the cautious question title and added the scope-defining subtitle “A Stress Test under Strict Chemotype-Cluster Extrapolation” in the manuscript and supplement.
- Revised the abstract, Introduction, Methods split description, Results framing, Discussion, Practical Implications, Limitations, Conclusion, README, and overview diagram to define the benchmark as a controlled stress test at the difficult end of the distribution-shift spectrum.
- Stated explicitly that whole held-out test chemotypes are absent from the train/acquisition pools and that no acquisition method can select molecules from the chemistry on which it is ultimately scored.
- Replaced broad ADMET active-learning conclusions with the scoped headline: under strict chemotype-cluster extrapolation, uncertainty-guided acquisition does not consistently outperform matched random acquisition. The text presents the negative/mixed result as a useful boundary condition on when acquisition complexity is not justified, not as an experimental failure or universal verdict.
- Audited the repository for cover-letter language; no cover-letter source is present, so no cover letter could be revised in this task.
- Scope assertions passed across the manuscript, supplement, README, and diagram. Python compile/import gates and all six statistical tests passed. `paper.tex` (20 pages) and `supplementary.tex` (7 pages) compiled successfully with Tectonic; visual inspection confirmed the revised title/abstract and corrected a too-long supplementary title before final validation. No new layout failures were introduced.
- Rebuilt `overleaf_upload_2026-07-29.zip`; integrity validation passed. No model rerun was performed.

### Task 7 — Audit conformal and causal language (**COMPLETED 2026-08-14**)

Make the manuscript epistemically consistent.

Requirements:

- Use “empirically calibrated intervals” for the reported test intervals.
- Distinguish formal conformal guarantees under exchangeability from empirical coverage under chemotype shift.
- State that validation and test occupy different held-out chemotype clusters, so standard exchangeability guarantees need not apply.
- Replace “We trace this shortfall to” with wording such as “Our post-hoc analyses associate this pattern with.”
- Avoid causal verbs for the post-hoc uncertainty--actionability analysis.
- Soften “the binding constraint ... is which molecules carry labels” to “a major practical constraint ... is which molecules carry reliable labels, in addition to model expressiveness.”
- Emphasize in submission language that the contribution is a controlled benchmark identifying when sophisticated acquisition does not justify its complexity.

After Tasks 1--7, perform a complete manuscript consistency audit and TeX compile before beginning new sensitivity experiments.

Completion evidence:

- Standardized the reported test-interval terminology to “empirically calibrated intervals” and “observed test coverage.” The Introduction, conformal Methods, Results, and supplement now distinguish formal conformal guarantees under exchangeability from empirical coverage under the benchmark's chemotype shift.
- Stated explicitly that validation and test occupy different held-out chemotype clusters, so exchangeability need not hold and the reported test intervals carry no unqualified finite-sample coverage guarantee.
- Audited the post-hoc uncertainty--actionability discussion for causal language. Replaced explanatory/causal formulations with associations and hypotheses, including the required “Our post-hoc analyses associate ...” wording; stated that the diagnostics do not establish a causal pathway or that broader coverage causes improved generalization.
- Preserved and verified the revised label-constraint wording: reliable labels are a major practical constraint in addition to model expressiveness. Updated the overview diagram to say “Empirical intervals / validation-calibrated.”
- Emphasized in README/submission-facing framing that the contribution is a controlled benchmark identifying a boundary condition where sophisticated acquisition does not justify its added complexity over matched random acquisition. No cover-letter source exists locally.
- Performed the required complete post-Tasks-1--7 manuscript consistency audit: required epistemic statements were present; prohibited causal/stale phrases and pre-seed inferential claims were absent; canonical CSV headline counts were independently rechecked; TeX environment structure and `git diff --check` passed.
- Python compile/import gates and all six statistical tests passed. `paper.tex` (22 pages after the added disclosures) and `supplementary.tex` (7 pages) compiled successfully with Tectonic. Full-document contact-sheet inspection found no clipping, missing content, malformed tables, or page-layout failures; only one minor overfull box and bibliography/supplement underfull boxes remain.
- Rebuilt `overleaf_upload_2026-07-29.zip`; integrity validation passed. Tasks 1--7 and the required consistency audit are complete.

### Task 8 — Add a fixed-data classical ADMET baseline (**COMPLETED 2026-08-14**)

Implement an ECFP4 + RDKit-descriptor Random Forest baseline on the exact round-10 random-trajectory labeled set for each endpoint and seed. Compare it with the existing GNN random-baseline predictions at the same label budget and split.

Design requirements before execution:

- Use separate code and output roots; do not modify the locked AL outputs.
- Fit preprocessing only on the labeled training data where applicable.
- Use validation data only for model selection; test data only for final evaluation.
- Prespecify RF hyperparameters or a small validation-only tuning rule.
- Report RMSE and MAE at minimum, paired by endpoint and seed.
- Treat this as a predictor-competitiveness check, not an uncertainty-backend comparison.

Expected compute: approximately 1--4 CPU hours for 80 fits, plus implementation and validation. Stop and report if the run will be long in the current environment.

Completion evidence:

- Added the separate entrypoint `code/classical_baseline/run_fixed_data_rf.py` and pinned runtime requirements in `code/classical_baseline/requirements.txt`. No locked AL code, split artifact, or paper-ready model output was modified.
- The baseline uses chiral ECFP4 (radius 2, 2,048 bits) plus the same nine RDKit descriptors as the GNN auxiliary feature block. It fits a prespecified `RandomForestRegressor` (`n_estimators=500`, `max_features=sqrt`, `min_samples_leaf=1`, bootstrap enabled); there is no test- or validation-driven tuning. Median imputation is fit only on the labeled training set; validation metrics are diagnostic only.
- For every endpoint/seed, the script reconstructs the exact random-trajectory labeled set from the locked initial-set flag plus the selected `pool_idx` artifacts through the final available prediction round. It verifies the reconstructed labeled count against the GNN prediction artifact and aligns test molecules/labels one-to-one. MBPB seeds 0, 5, and 6 explicitly use their documented final common round 9; all other cells use round 10.
- A one-seed LogD smoke completed successfully. The full 80-fit CPU run then completed locally in 3 minutes 39 seconds (maximum RSS 392 MiB) under a separately installed temporary compatible Python dependency target; the existing active-learning container's RDKit build is incompatible with NumPy 2 and was not altered.
- Results are isolated under ignored root `out_classical_rf_fixed_data/`: 80 prediction CSVs, 80 metadata JSONs, `rf_metrics_by_endpoint_seed.csv` (80 rows), `rf_vs_gnn_paired.csv` (320 paired backend/metric rows), and `rf_vs_gnn_endpoint_summary.csv` (32 endpoint/backend/metric rows). All numeric metrics are finite and every endpoint has ten seeds.
- Mean RF test RMSE/MAE by endpoint: LogD 0.890/0.696; KSOL 99.525/86.630; HLM CLint 121.583/48.839; MLM CLint 844.228/473.926; Papp 8.589/6.729; Efflux 7.924/3.366; MPPB 13.983/9.764; MBPB 10.542/6.269.
- Comparisons are explicitly predictor-competitiveness checks on matched random-trajectory data, not uncertainty-backend comparisons. RF-minus-GNN endpoint effects use ten paired seeds, 10,000 seed-bootstrap resamples, exact sign-flip p-values, and BH correction over the prespecified 16 endpoint/backend tests per metric. Adjusted RMSE results favor RF in 5 cells and a GNN in 6; adjusted MAE results favor RF in 1 cell and a GNN in 13. This mixed metric/endpoint pattern does not support a universal architecture ranking.
- Added four focused RF tests (metric calculation, exact sign flip, known BH example, and exact trajectory reconstruction). All ten focused statistical/RF tests pass with the pinned dependencies. Python compile/import gates, independent BH recomputation, output-shape checks, metadata leakage assertions, budget/alignment checks, and `git diff --check` pass.
- Manuscript integration completed 2026-09-04 at the user's request: added the fixed-data design to Methods, a main Results subsection and adjusted-count table, endpoint-level supplement table, machine-readable RF CSVs, abstract/conclusion/limitations context, and generator support in `make_supplementary_artifacts.py`. The text explicitly treats this as predictor competitiveness rather than an uncertainty-backend or RF active-learning comparison. Independent counts match the source CSV (RMSE RF/GNN/null = 5/6/5; MAE = 1/13/2). Main paper (22 pages) and supplement (8 pages) compile; targeted visual inspection of both new result pages found no clipping or malformed layout. The Overleaf ZIP was rebuilt and passed integrity validation.

### Task 9 — Run the initialization ablation (**BLOCKED — INCOMPLETE RUN**)

Compare the existing target-stratified initial set against:

1. uniform random initialization;
2. label-free ECFP/Tanimoto diversity initialization (preferably k-center).

Minimum planned scope:

```text
endpoints: KSOL, HLM CLint, Caco-2 Permeability Efflux
methods: random, epistemic, coreset
backends: mc_dropout, deep_ensemble
seeds: 0-9
rounds: 0-10
```

Requirements:

- Reuse the same train/validation/test partitions and target transforms.
- Generate separately namespaced initial-set artifacts and output roots.
- Validate that random acquisition remains backend-independent.
- Compare AL-minus-random effects across initialization regimes using the corrected seed-level analysis.
- Do not alter `outputs_splits_final/` or either paper-ready output root.

Estimated minimum compute is 40--50 GPU-hours; all seven methods would be about 100 GPU-hours. Prepare and validate scripts first, then wait for explicit user authorization before submitting any SLURM job. Record job IDs, roots, and logs here if authorized.

Run status (2026-08-15; user authorized Task 9 execution after the SLURM plan was stated):

- Added `code/shared/make_initialization_ablation_splits.py`. Uniform initialization uses seeded sampling without replacement; diversity initialization uses a seeded first center followed by exact greedy farthest-first ECFP4/Tanimoto k-center selection. Neither selector receives target values.
- Materialized and validated 60 separately namespaced bundles under ignored root `outputs_splits_initialization_ablation/{uniform_random,ecfp_kcenter}/`. Each has 200 unique initial molecules. Train-pool identities/labels are unchanged, and every validation/test CSV is byte-identical to its corresponding locked `outputs_splits_final/` artifact. Metadata records the label-free algorithm, initialization seed, source root, and source SHA-256 hashes.
- Added the prespecified corrected analysis entrypoint `code/shared/initialization_ablation_analysis.py`. It computes endpoint/seed RMSE and MAE, paired AL-minus-random effects, paired differences of those effects across all initialization-regime pairs, 10,000-resample seed-bootstrap CIs, exact two-sided seed sign-flip p-values, and BH q-values in separately defined metric/comparison families.
- Added `slurm/initialization_ablation/run_chunk.sbatch`. Full jobs use paper mode, the locked architecture/transforms/calibration/acquisition schedule, methods `random,epistemic,coreset`, ensemble size 5, and separate roots under `out_initialization_ablation/<regime>/<backend>/<seed-chunk>/`.
- Added the plain-language guides `TASK9_INITIALIZATION_ABLATION.md` and `TASKS_1_TO_9_SIMPLE_SUMMARY.md`. The latter summarizes the motivation, implementation, validation, and main findings or current status for every reviewer task from 1 through 9.
- One-seed/one-endpoint/one-round fast smokes passed for both backends using uniform initialization. Output schemas passed, the joint validator passed, and all 32 random acquisitions were identical across backends. The smoke used CPU because no GPU was visible in the interactive environment; it does not replace the submitted CUDA runs.
- Five focused initialization/inference tests and the six existing paired-analysis tests pass. Python compile/import gates, shell syntax, split provenance/partition checks, and `git diff --check` pass.
- The first eight-job plan (`23230`--`23237`) incorrectly placed five seeds and all three endpoints in each 24-hour job. At 19:25, job 23230 had completed only seeds 0--1 and part of seed 2. On the user's instruction, all eight jobs were cancelled before timeout. The partial root was isolated under ignored `out_initialization_ablation_cancelled/job23230/` and will not enter analysis.
- Rechunked each backend/regime into a 30-task SLURM array: one seed/endpoint cell per task, each retaining the 24-hour cap. Array throttle `%1` and a strict `afterok` chain preserve the one-active-job account rule and prevent overlapping writes. The analysis path resolver was updated for the cell-level roots.

```text
wave  array_job  regime         backend         tasks   dependency
1     23264      uniform_random mc_dropout      30      none
2     23265      uniform_random deep_ensemble   30      afterok:23264
3     23266      ecfp_kcenter   mc_dropout      30      afterok:23265
4     23267      ecfp_kcenter   deep_ensemble   30      afterok:23266
```

- Shell syntax, Python compile/import gates, focused tests (`6 passed, 5 dependency-skipped`), dependency state, and array throttles were checked before/after submission. Full history and current roots are in `runs/task9_job_manifest.tsv`.
- Status audit on 2026-09-04 found that array 23264 stopped on 2026-08-15: 29/30 uniform-random MC-Dropout cells completed. Task 24 (seed 8, KSOL) was interrupted near epistemic round 10, automatically retried, and then failed safely because the script refuses a non-empty output root. Consequently, dependent arrays 23265--23267 did not run. No Task 9 jobs are currently queued or running. The incomplete cell remains excluded from analysis; recovery requires isolating that cell and explicitly authorizing a replacement submission/chain.

Task 9 remains active but blocked pending recovery authorization. After all jobs complete: validate both regimes jointly, independently confirm random-acquisition identity for every matched round, run `initialization_ablation_analysis.py`, update manuscript/supplement if warranted, and only then mark Task 9 complete.

### Task 10 — Run a distribution-shift sensitivity study (**COMPLETED 2026-12-10**)

Test whether acquisition effectiveness changes across:

```text
random split -> Bemis--Murcko scaffold split -> strict cluster split
```

Minimum planned scope matches Task 9: KSOL, HLM CLint, Efflux; random, Epistemic Top-k, and Core-set; both backends; ten seeds; ten rounds.

Requirements:

- Specify split algorithms and chemical-overlap diagnostics before running.
- Avoid confounding split type with unintended target-informed partitioning.
- Keep label budgets, transforms, architecture, calibration, and acquisition definitions fixed.
- Use separate split and output roots.
- Analyze trends descriptively and with corrected seed-level inference; do not assume monotonicity.

Estimated compute is approximately 70--100 GPU-hours across the 180 serialized tasks, based on prior runs of the same acquisition methods; queue wait is additional.

Run status (2026-12-02; user explicitly authorized submission): submitted `sbatch slurm/similarity/run_cell.sbatch` as array job **3861** on account `cybermacs-users`, partition `openlab-queue`. It contains tasks `0-179%1`, with one seed/endpoint/split/backend cell per task and a 24-hour limit per task. Expected output root: ignored `out_similarity/`; SLURM logs: `logs/similarity/slurm/shift_gradient_3861_<task>.{out,err}`. At submission, the array was pending for resources. After it completes, run the validation and analysis commands in `TASK10_SIMILARITY_GRADIENT.md` before interpreting results.

### Task 11 — Add an alternative-architecture AL sensitivity study

After reviewing Tasks 8--10, select one feasible alternative predictor for a targeted three-endpoint AL study. Preferred options, in increasing cost, are:

1. an independently seeded RF/LightGBM ensemble on ECFP + descriptors;
2. Chemprop/D-MPNN with a matched ensemble uncertainty backend.

Prespecify the architecture, uncertainty definition, acquisition subset, endpoints, seeds, and analysis before training. At minimum include random, uncertainty ranking, and a diversity-aware method. Do not claim exact method equivalence where the alternative architecture cannot reproduce the original acquisition score.

Start with a one-seed/one-endpoint smoke test. Estimate full runtime from the smoke test and obtain explicit user approval before any long or SLURM run. Keep all outputs separate from the locked benchmark.

## Global Execution Rules

1. Work only on the task marked **ACTIVE**.
2. After completing or blocking it, update this file with validation evidence and mark exactly one next task active.
3. Never overwrite the validated paper-ready model roots or shared split artifacts.
4. Archive generated analysis before replacing it.
5. Do not submit SLURM jobs without explicit user authorization.
6. Stop after preparing a long-run script or after submitting an authorized long run; do not continue to later tasks while it is running.
7. Recompute manuscript numbers from machine-readable outputs; never transcribe significance counts by hand without an independent check.
8. Keep generated outputs out of git unless explicitly requested.

## Known Non-Statistical Risks

- `umap.png` and `clusters.png` are not present locally.
- A TeX-enabled compile and visual proof are still required after regenerated manuscript changes.
- Efflux original-unit interval widths can be dominated by the Box--Cox inverse-transform upper tail and must be interpreted only alongside coverage.
- Superseded Efflux/dropout backup roots remain on disk; retain them until the revised PDFs and analyses are validated.
- `compute_report.py` stores a configured MC-Dropout acquisition-pass budget proxy rather than method-specific executed passes; it includes final evaluation-only events and misses some method-specific work. The supplement no longer reports an aggregate acquisition-pass count. Correct the machine-readable report only in a separately authorized compute-reporting task.

## Condensed Completed History

- MC-Dropout and Deep Ensemble paper-ready roots were protocol-matched, schema-validated, and jointly validated for eight endpoints.
- Efflux was rerun at `initial_labeled_size=200` and MC-Dropout `dropout=0.20`; downstream analyses and manuscript values were regenerated.
- The manuscript and supplement were structurally checked, submission assets staged, and actionability/compute/supplementary artifacts generated.
- The remaining work is now governed by the ordered reviewer-response queue above; older day-by-day implementation notes were removed as stale operational detail.

## JCIM reviewer-response manuscript pass (2026-12-03)

Direct user request during active Task 10: the confidential local `jcim_review_response.tex` maps each reviewer point to a change, caveat, or pending experiment and records disputed claims checked against primary sources. The manuscript and supplement clarify prior work, transform fitting and pool-label leakage, target-informed initialization, held-out test provenance, method and model choices, figure/table labels, and study limits. A further citation audit narrowed the PotentialNet, Ovadia, Ryu, and Hirschfeld summaries and removed an unsupported assay-price/turnaround range. The supplementary RMSE figures were regenerated from the existing seed-summary CSVs to show acquisition round and a one-standard-deviation band for random as well as all six other methods. All three TeX sources compile with Tectonic; only existing underfull-box warnings remain in paper/supplement. The similarity array was at task 49 running with later tasks pending at the last check; no new results are claimed. The original eight-endpoint transform and initialization limitations still require reruns or sensitivity analysis.

Follow-up citation audit (2026-12-03): the introduction now limits statements about Bayer's platform, Fang's prospective 120-data-set evaluation, and Kamuntavičius's representation benchmark to what their primary sources report. Corrected the invalid Norinder DOI to 10.1021/ci5001168 and replaced an exchangeability-testing citation with Vovk et al.'s 2005 Mondrian source. All 32 DOI-bearing bibliography entries resolved through OpenAlex and title-matched their manuscript entries. The confidential response map was corrected to identify the revised outcome table as Table 3 in Results. This metadata audit does not certify every inference drawn from every source.

Transform-family audit (2026-12-03): `code/shared/final_protocol.py` hard-codes endpoint transform families before split-specific model runs. The manuscript had described choosing families from endpoint-wide skewness/kurtosis while only discussing parameter-fit leakage. Methods and Limitations now disclose that this exploratory family choice cannot be certified as test-blind, separately from fitting lambda on unacquired training-pool labels and selecting the initial labeled set by target stratification. The response map records all three issues; a clean prospective protocol would fix families from external prior knowledge or available training labels only, then refit parameters without pool or test labels.

Acquisition-implementation audit (2026-12-03): direct inspection of the locked MC-Dropout and Deep-Ensemble selectors found that released BADGE is an uncertainty-weighted embedding variant rather than original gradient-embedding BADGE, and its candidate pool/embedding/optimizer differ across backends. MC-Dropout Core-set weights embedding distance by epistemic variance; Deep-Ensemble Core-set does not. Manuscript, supplement, response map, and Task 10 plan now disclose that non-random cross-backend contrasts compare full predictor-selection workflows, with further algorithm differences for BADGE/Core-set. The original random trajectories remain an identical-selected-molecule predictor comparison; a direct ordered-row audit of all 797 matched acquisition CSV pairs found zero differences. Independently checked the locked cross-backend RMSE CSV: Deep Ensemble has lower mean RMSE in 45/56 cells, comprising 33/40 for the five other named policies and 12/16 for BADGE/Core-set. The Task 10 split metadata also confirms uniform, label-free 200-molecule initialization, correcting an earlier mistaken sentence in the confidential response map. No benchmark output or live job was altered.

Compute-table source audit (2026-12-03): the supplement's aggregate acquisition-pass numbers were not actual method-specific counts. MC-Dropout compute-report metadata applied the 96-pass budget to all methods and to evaluation-only events, omitted NN-Cov's second shortlist call, and overstated BADGE/Core-set refinement; the ensemble figure omitted Core-set labeled-set embedding extraction. Removed the unsupported acquisition-pass column and retained measured wall-clock values plus defined training/test-evaluation counts. No analysis output was changed.

Deep-Ensemble covariance-rank audit (2026-12-03): the five-member COVDROP/NN-Cov selector has centered covariance rank at most four, then fills remaining batch slots from epistemic-shortlist order after residual collapse. Added read-only `code/shared/audit_covariance_rank.py`; running it on the locked paper-ready acquisition root found, for each method, 797 batches and 37,920 selected rows, with exactly four conditional-variance values above 1e-12 in 787 batches and 34,628 selected rows (91.3%) at or below that threshold. Manuscript, supplement, and confidential response map now disclose that these DE results cannot validate full 48-way covariance selection. The underlying locked outputs and selector code were not changed.

Train/validation/test trajectory audit (2026-12-03): locked round `metrics.csv` files contain test-set metrics, but no saved model checkpoints or train/validation error histories were found in either backend output tree. Reviewer 1's requested three-way error trajectory cannot be reconstructed from the retained artifacts; it requires an instrumented rerun for at least one endpoint. The confidential response map states this explicitly.

Task 10 run check (2026-12-05): array 3861 is no longer queued. `sacct` records tasks 0–134 as COMPLETED with exit 0, and the corresponding 135 cells have all three `metrics.csv` files each; all 405 files contain rounds 0–10, expected 200-to-680 label counts, and finite RMSE. Tasks 135–179 have no accounting records or output files. No completed task approached its 24-hour limit. The current cluster scheduler has `max_array_tasks=5`, so the attempted 45-task restart was rejected. The user had authorized the full run; submitted tasks 135–139 as array 4076 and tasks 140–144 as dependent array 4077, both pending at the check. Submission of a third five-task array was rejected by `QOSMaxSubmitJobPerUserLimit`. Tasks 145–179 still need submission as earlier arrays finish, then the full validation and analysis in `TASK10_SIMILARITY_GRADIENT.md`.

Task 10 run check (2026-12-06): task 4076_135 completed with exit 0 in 34 minutes, producing the expected three complete round-0-to-10 metric files; the study is 136/180 cells complete with 408/540 method metric files passing the basic schema/round/finite-RMSE check. At 04:55:10, SLURM marked the still-pending 4076 tasks 136–139 and all dependent 4077 tasks 140–144 CANCELLED. Accounting exposes no administrator comment or explicit cause; sitewide cancellation visibility is restricted by SLURM `PrivateData`. No Task 10 job was queued at that check. Clarification was requested from the user before another restart because a deliberate cancellation would change the prior authorization.

Task 10 continuation (2026-12-06): the user confirmed they did not cancel the jobs and explicitly asked to continue. A scheduler test predicted an earlier start on `cybermacs-queue` than `openlab-queue`; all observed completed cells run under one hour, so the queue's four-hour per-task limit is sufficient. Submitted task IDs 136–140 as array **4101** on `cybermacs-queue` with `%1` throttle and four-hour task limit. It is pending for resources. QOS `normal` allows only five submitted tasks per user, so an attempted second five-task dependent array was rejected; remaining IDs 141–179 must be submitted as slots become available. The cancellation cause remains unknown.

Task 10 scheduler investigation (2026-12-06): the original Dec 2 command was exactly `sbatch slurm/similarity/run_cell.sbatch`; its committed header requested `0-179%1`, so the missing IDs 135–179 were not an intended 135-task submission. `sacct` retains only successful tasks 0–134 for job 3861, with no failure or cancellation entry for higher IDs. `sacctmgr` transaction history records root reducing `normal` QOS `max_submit_jobs_per_user` to 10 at 04:42:55 and five at 04:50:25 on Dec 5, before task 134 ended at 05:36:16. On Dec 6 root set association shares to zero for many users, including this user's association ID 51, at 04:52:25; pending 4076/4077 tasks were cancelled at 04:55:10. `/etc/slurm/slurm.conf` was rewritten at 05:01:37 and `slurmctld` restarted at 05:01:40. The current config also limits arrays to five tasks. This timing strongly implicates site maintenance or policy enforcement rather than model execution, but the accounting `kill_request_user`, administrator/system comment, and reason fields do not identify who issued the cancellation. The controller log `/var/log/slurmctld.log` is root-only; an administrator would need to inspect it for a definitive cause. The QoS and array limits explain why the earlier 45-task restart and subsequent second five-task array submissions were rejected.

Task 10 continuation (2026-12-07): all five tasks in cybermacs-queue array 4101 (IDs 136–140) completed with exit 0 in 20–36 minutes each. The study is now 141/180 cells; all 423 method metric files have rounds 0–10, expected label counts, and finite RMSE. Submitted next five task IDs 141–145 as array **4133** on the same partition with `%1` throttle and four-hour per-task limit. The remaining 34 IDs (146–179) need submission as the five-task QoS quota frees. No complete study analysis has been run.

Task 10 continuation (2026-12-09): all five tasks in array 4133 (IDs 141–145) completed with exit 0. The study is 146/180 cells complete, with all 438 method metrics files passing round-coverage, label-count, and finite-RMSE checks. Submitted recovery array **4293** on `cybermacs-queue` using new `slurm/similarity/run_remaining_groups.sbatch`: five `%1` groups of six or seven sequential original cells cover exactly IDs 146–179 within the site's five-task submission cap, with four hours per group. Prior Deep-Ensemble cells were 20–38 minutes; estimated groups are about three hours. Shell syntax, exact ID mapping, empty output roots, and `sbatch --test-only` passed. Full study validation and analysis remain pending until every cell finishes.
