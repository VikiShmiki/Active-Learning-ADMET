# Task 10: chemical-similarity gradient — completed 2026-12-10

This study asks whether Epistemic Top-k and Core-set change their advantage over
matched random acquisition as the test molecules become less similar to the
available training pool. It is a targeted sensitivity study, not a replacement
for the eight-endpoint benchmark. No monotonic outcome is assumed.

## Prespecified design

- Endpoints: KSOL, HLM CLint, Caco-2 Permeability Efflux.
- Seeds: 0–9. Both backends read the same split artifacts for every cell.
- Split regimes: seeded, unstratified random partition; canonical RDKit
  Bemis–Murcko scaffold groups assigned whole to test, validation, and train;
  and the existing ECFP4/SVD64/MiniBatchKMeans cluster partition copied from
  the locked benchmark. The random target is 20% test and 12% validation.
  Whole-group partitions can deviate from those percentages; actual counts
  are recorded for every cell. Acyclic molecules have empty Murcko scaffolds,
  so each distinct canonical acyclic molecule is a separate group. Molecular
  labels determine endpoint eligibility only, never partition assignment.
- The cluster arm copies the existing locked train/validation/test membership
  exactly. All arms reconstruct the same endpoint molecule population from
  those locked artifacts. Each arm selects 200 initial labels uniformly without
  replacement using seed `1_000_003 * experiment_seed + 190_001`, without
  reading target values. New artifacts live in `outputs_splits_similarity/`.
- The target-transform *family* remains endpoint-specific. For this study, its
  fitted parameters come only from the 200 initially labeled molecules and
  remain fixed through all rounds. The existing paper benchmark instead fitted
  transforms on the full train pool; its results cannot be pooled with this
  study. Both study backends use `--transform_fit_scope initial_labeled`.
- MC-Dropout and Deep Ensemble use the existing paper-mode model, calibration,
  and acquisition implementations. Ensemble size is 5. Methods are Random,
  Epistemic Top-k, and Core-set; ten acquisition rounds of 48 molecules each.
  Each method is compared with random acquisition on its *same* test set.
  The Core-set implementations differ across backends: MC Dropout weights
  graph-embedding distance by epistemic variance, while Deep Ensemble uses
  unweighted distance. Split effects must therefore be interpreted within
  each backend; a cross-backend Core-set contrast does not isolate the
  uncertainty estimator.
- Primary outcome: the per-seed mean test RMSE over rounds 1–10 (area under the
  learning curve divided by ten). Final-round RMSE is a second prespecified
  outcome. MAE is supportive. For each endpoint/backend/method, compare the
  AL-minus-random effect between split regimes, paired by seed. Report the
  observed mean, 10,000 seed-bootstrap 95% interval, exact two-sided seed
  sign-flip p-value, and BH q-value within separately defined
  comparison/metric/summary families. Shaded learning curves show the 10th–90th
  percentile of seeds, not a confidence interval.
- Chemical-separation diagnostics use label-free ECFP4 Tanimoto similarity:
  for every test molecule, the maximum similarity to the complete train pool;
  summarize its median, 10th/90th percentiles, and fractions above 0.7, 0.8,
  and 0.9. Also report the fraction of test scaffolds present in train and
  validation. These diagnostics determine whether the three partitions
  actually form the intended similarity gradient before interpreting AL effects.

The split regimes change both chemical separation and the identity/size of the
train and test sets. The paired comparison is the *difference in AL effect*
between regimes, not a direct comparison of raw RMSE values on different tests.
The design remains limited to one dataset, three endpoints, and one predictor
architecture per uncertainty backend.

The generated split diagnostics confirm the intended **ECFP similarity** order
for every one of the 30 endpoint/seed combinations. Across seeds, the median
test-to-nearest-train similarities are 0.765/0.705/0.568 for Efflux,
0.770/0.714/0.595 for HLM CLint, and 0.775/0.728/0.598 for KSOL
(random/scaffold/cluster). The scaffold arm has zero train/test Murcko-scaffold
overlap by construction, while the cluster arm retains some scaffold overlap.
The term “gradient” therefore refers to measured ECFP proximity, not strict
scaffold overlap. Full cell-level diagnostics are in the ignored
`analysis/similarity_study/chemical_overlap.csv`.

## Prepared workflow

The split-generation command below is safe to rerun: completed bundles are
validated and reused; partial bundles cause an error. The 90 generated bundles
are ignored by Git. They do not modify `outputs_splits_final/` or either
paper-ready output root.

```bash
singularity exec -B "$PWD:/work" images/active-learning.sif \
  env PYTHONNOUSERSITE=1 python /work/code/shared/make_similarity_splits.py \
  --locked_root /work/outputs_splits_final \
  --out_root /work/outputs_splits_similarity

singularity exec -B "$PWD:/work" images/active-learning.sif \
  env PYTHONNOUSERSITE=1 python /work/code/shared/similarity_diagnostics.py \
  --split_root /work/outputs_splits_similarity \
  --out_csv /work/analysis/similarity_study/chemical_overlap.csv
```

The prepared SLURM script is `slurm/similarity/run_cell.sbatch`. Its 180 array
tasks cover 3 splits × 2 backends × 10 seeds × 3 endpoints, each with the three
acquisition methods and eleven evaluations (rounds 0–10). Array throttle `%1`
keeps one active task on the account. It refuses an existing nonempty output
root. The user authorized the full run on 2026-12-02; array job **3861** was
submitted with `sbatch slurm/similarity/run_cell.sbatch` and was pending for
resources at submission.

Status check, 2026-12-05: array 3861 left the queue after tasks 0–134. All 135
accounted tasks completed with exit 0 and produced the expected three method
metric files per cell. Tasks 135–179 have neither accounting records nor
outputs. The cluster now reports `SchedulerParameters=max_array_tasks=5`, so a
45-task array override is rejected. With the original user authorization for
the full run, array 4076 was submitted for task IDs 135–139 and dependent array
4077 for 140–144. A third array was rejected by
`QOSMaxSubmitJobPerUserLimit`; submit 145–179 in five-task chunks as quota
frees, with dependencies to retain one active cell and no overlapping output
roots. Do not analyze the study until all 180 cells pass validation.

Second status check, 2026-12-06: task 4076_135 completed successfully (34
minutes), bringing the run to 136/180 cells. All 408 method metric files pass a
basic check for rounds 0–10, expected label counts, and finite RMSE. At
04:55:10, SLURM cancelled pending tasks 4076_136–139 and dependent array
4077_140–144; the accounting record gives no explicit cause or administrator
comment. No study job remains queued. The author was asked whether this was an
intentional cancellation before further submissions; 44 cells remain.

The author confirmed on 2026-12-06 that they did not cancel either array and
asked to continue. Array **4101** now covers task IDs 136–140 on
`cybermacs-queue`, with one active task and a four-hour limit per task; it was
pending for resources at submission. This partition gave an earlier scheduler
estimate than `openlab-queue`, and all completed study tasks have taken less
than one hour. The `normal` QOS currently allows five submitted tasks per user,
so a dependent array for 141–145 was rejected. Submit the remaining IDs in
five-task chunks as quota frees. The cause of the two earlier array
cancellations is still unknown.

### SLURM interruption audit, 2026-12-06

- The original submission command in the local session record was `sbatch
  slurm/similarity/run_cell.sbatch`, and the committed script requested task
  IDs `0-179%1`. Accounting retained successful task records only for 0–134;
  the absent 135–179 were not an intended 135-task submission.
- SLURM accounting transactions show root reducing `normal` QOS's
  `max_submit_jobs_per_user` to 10 at 04:42:55 and five at 04:50:25 on Dec 5.
  Task 134 completed at 05:36:16. The current controller also reports
  `SchedulerParameters=max_array_tasks=5`, although its exact introduction
  time is unavailable from the current configuration file.
- On Dec 6, root changed association shares for many users, including this
  user's association ID 51, at 04:52:25. The pending 4076/4077 tasks were
  cancelled at 04:55:10. The site configuration file was rewritten at
  05:01:37 and the SLURM controller restarted at 05:01:40.
- These near-synchronous administrative changes strongly suggest cluster
  maintenance or policy enforcement, not failure of the model jobs. The
  accounting `kill_request_user` and administrator/system comments are blank;
  the reason fields retain only `JobArrayTaskLimit` and `Dependency`. The
  root-only controller log is needed to identify the exact cancellation
  command and actor. SLURM `PrivateData` limits visibility of other users'
  accounting records, so this audit cannot establish sitewide impact.
- The five-task QOS and array limits explain the later submission rejections.
  They do not by themselves prove why the already queued arrays were
  cancelled. Recovery continued through five-task arrays.

Status check, 2026-12-07: all five tasks in array 4101 (136–140) completed
successfully, bringing the study to 141/180 cells. The 423 method metric files
all pass a basic round, label-count, and finite-RMSE check. Array **4133** was
submitted on `cybermacs-queue` for task IDs 141–145 with `%1` throttle and
four-hour per-task limit. IDs 146–179 remain to be queued as the current
five-task QOS submission quota frees. No study-level analysis is yet valid.

Status check, 2026-12-09: array 4133 completed all five cells (141–145) with
exit 0. The study is 146/180 cells complete; all 438 method metric files pass
round, label-count, and finite-RMSE checks. To fit the site's five submitted
tasks per user while completing the original authorized run, added
`slurm/similarity/run_remaining_groups.sbatch` and submitted recovery array
**4293** on `cybermacs-queue`. Its five serial groups cover exactly IDs
146–179 as 146–152, 153–159, 160–166, 167–173, and 174–179, with one group
running at a time and a four-hour limit per group. Each invokes the existing
single-cell script with its original cell ID. Prior completed Deep-Ensemble
cells averaged 20–36 minutes by endpoint, with a 37.8-minute maximum; the
seven-cell groups are projected at roughly three hours from those observations.
`bash -n`, exact ID-coverage and empty-output-root checks, and
`sbatch --test-only` passed before submission. Group runtime and completion
still need to be observed; no study-level analysis is yet valid.

Preflight completed: a one-seed/one-endpoint/one-round CPU smoke on scaffold
HLM CLint passed for MC-Dropout and a two-member fast Deep Ensemble. Both
schemas and the joint backend validator passed; `sbatch --test-only` accepted
the array script. This checks wiring, not paper-mode CUDA runtime or results.

After all 180 cells finish, validate schemas, complete round coverage,
initial-label transform fitting, paired backend outputs, and random-acquisition
identity for each split/seed/endpoint cell. Then run:

```bash
singularity exec -B "$PWD:/work" images/active-learning.sif \
  env PYTHONNOUSERSITE=1 python /work/code/shared/validate_similarity_runs.py \
  --run_root /work/out_similarity

singularity exec -B "$PWD:/work" images/active-learning.sif \
  env PYTHONNOUSERSITE=1 python /work/code/shared/similarity_analysis.py \
  --run_root /work/out_similarity \
  --out_dir /work/analysis/similarity_study
```

`similarity_analysis.py` requires complete rounds 0–10 for all cells and
verifies test-set alignment across methods before calculating effects. Figures
and machine-readable analysis files stay under the ignored analysis root.

## Final run and interpretation

The original job 3861 and recovery arrays 4076, 4101, 4133, and 4293 produced
all 180 split/backend/endpoint/seed cells. The final recovery group ended on
2026-12-10 at 09:09 CET. All 540 method-level trajectories contain rounds
0–10. The full Singularity validation command above passed all 90 paired
cells, including random-acquisition identity across backends. The prescribed
analysis command completed with 11,880 learning-curve rows, 2,160 per-seed
summaries, and 288 tests. Its outputs are under ignored
`analysis/similarity_study/`.

For the prespecified primary outcome, 36 seed-paired split interactions were
tested and none survived BH adjustment (minimum q=0.650). Of the separate 36
within-split acquisition-versus-random tests, three survived: Deep-Ensemble
Core-set and Epistemic Top-k in cluster Efflux (effects -0.053 and -0.071 RMSE;
q=0.035 each), and MC-Dropout Core-set in scaffold KSOL (effect -1.830;
q=0.047). These are not evidence that an acquisition effect changes across
split regimes. The study has limited resolution with ten seeds and remains
restricted to one source dataset, three endpoints, and one predictor
architecture per backend.

One numerical outlier must accompany any summary of the Efflux random split:
MC-Dropout seed 3, random acquisition, round 6 has a test prediction capped
at 1,000,000 by the inverse Box–Cox implementation; the observed value is
5.94 and round RMSE is 48,112.24. The resulting roughly -483 mean
acquisition-minus-random effects in that split are dominated by this one
prediction. Exploratory median seed effects are -0.412 (Core-set) and -0.151
(Epistemic), and no post-hoc value replaces the prespecified analysis. The
published curve preserves the spike and adds an ordinary-range inset. The
main manuscript and supplement disclose this limitation.
