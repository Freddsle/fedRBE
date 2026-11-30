# Downstream utility under sample imbalance

Three scenarios (balanced, mild and strong imbalance) × ten datasets × five learner
seeds. Random forests (RF) use training-only correction and MCC. K-means uses joint
correction and ARI on all samples.
[Study protocol](../../README.md#confounding-downstream-evaluation)

## Saved outputs

Unsuffixed files contain leave-one-lab-out RF and all-sample k-means.
[Metrics](metrics.tsv.gz) · [Dataset means](generated_run_means.tsv) · [Summary](summary.tsv)

Files with the `_within_lab_70_30` suffix contain the within-lab 70:30 RF.
[Metrics](metrics_within_lab_70_30.tsv.gz) · [Dataset means](generated_run_means_within_lab_70_30.tsv) · [Summary](summary_within_lab_70_30.tsv)

## Reproduce

Run from the repository root with pixi and use a fresh output directory.

```bash
pixi run --frozen python evaluation_data/simulated/downstream_simulation.py \
  --scenarios balanced mild_imbalanced strong_imbalanced \
  --rf-protocols loco within_lab_70_30 \
  --runs 1,2,3,4,5,6,7,8,9,10 --learner-seeds 101,211,321,431,541 \
  --reference evaluation_data/simulated/robustness/run_metrics.tsv.gz \
  --out /tmp/fedrbe_imbalance_rf
```

For k-means, replace `--rf-protocols loco within_lab_70_30` with
`--correction joint --tasks kmeans` and use a separate output directory.
