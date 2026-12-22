# Item 6 handoff for Jana

Item 6 can begin while Viktor's prospective ExpansionRx benchmark is
ongoing. The independent run can use the finalized labeling protocol now.
The comparison with the prospective ExpansionRx results comes after Viktor's
jobs finish.

## Start from GitHub on your HPC account

Use your own checkout for the independent dataset and its SLURM jobs. The
project container is readable by your HPC account.

```bash
git switch main
git pull --ff-only origin main
git switch -c jana/item-6-independent-replication
export ADMET_SIF=/home/hpc/users/viktor.najdovski/manu/images/active-learning.sif
test -r "$ADMET_SIF"
mkdir -p data/independent logs/replication
```

## Choose and document the first assay

Start with one sufficiently large public regression assay that matches a
paper endpoint, such as LogD measured at the same pH. Record the dataset
release, link, assay definition, units, preprocessing, and replicate
handling in the replication analysis. Use one finite target per structure.
Make any documented unit conversion before creating splits.

Prepare a CSV with `smiles` and `y_true` columns. Prepare a reference CSV
with a `SMILES` column from the full ExpansionRx training and teaser
releases. The split tool records the reference checksum and removes overlaps
by canonical non-isomeric SMILES, treating stereoisomers as overlapping.
Keep the reference and input release provenance with the results.

## Prepare and run a pilot

These commands show the LogD path. Set `RELEASE_NAME` and `RELEASE_URL`
to the independent dataset's release and archive link. The preparation
command preserves the input and uses the existing split schema. Training
starts from a uniform sample of 200 molecules and fits the selected target
transform to those labels. The validation and test partitions are shared
by the policies.

```bash
singularity exec -B "$PWD:/work" "$ADMET_SIF" \
  python code/shared/prepare_replication_splits.py \
  --input data/independent/logd.csv --endpoint LogD \
  --dataset "$RELEASE_NAME" --dataset-source "$RELEASE_URL" \
  --target-units 'unitless' \
  --overlap-reference data/independent/expansionrx_reference.csv \
  --split-mode cluster --seeds 0,1,2,3,4,5,6,7,8,9 \
  --out-root outputs_splits_independent/logd

ADMET_MODE=fast ADMET_ROUNDS=1 \
  sbatch --partition=openlab-queue slurm/replication/run_endpoint.sbatch \
  mc_dropout outputs_splits_independent/logd LogD 0 out_independent/logd_smoke
```

After the job finishes, run `python code/shared/schema_validator.py --out_root
out_independent/logd_smoke` in the project container and check that each
policy has the same label budget. Before the full run, record the final seeds, split regime, policies, rounds, and
primary comparison. Random, Epistemic Top-k, and Core-set give a focused
scope with a shared control. The launcher defaults to these policies and
ten rounds. Use a fresh output directory for each endpoint and backend.

```bash
sbatch --partition=openlab-queue slurm/replication/run_endpoint.sbatch \
  mc_dropout outputs_splits_independent/logd LogD \
  0,1,2,3,4,5,6,7,8,9 out_independent/logd_mc_dropout
```

Use `deep_ensemble` and a separate output root for the ensemble run. The
launcher uses the submitting HPC account and a 12-hour per-job limit. Add
your SLURM account flag if your account requires it.

## Report the independent result

Use [the joint validator](../code/shared/joint_validator.py) for both
backends and [paired analysis](../code/shared/paired_analysis.py) for
seed-paired final RMSE versus matched random. Record the achieved
test-to-training chemical overlap, seed-specific label budgets, uncertainty
in the paired effects, and the predeclared comparison family. Compare
the direction and size of the effects with the same endpoint and policies
in Viktor's prospective run. Document any differences in assay, chemical
overlap, or budget that affect interpretation.

Share the dataset provenance, split audit, and compact analysis results
through a pull request on your branch. The raw runs, SLURM logs, and
container are available on HPC.
