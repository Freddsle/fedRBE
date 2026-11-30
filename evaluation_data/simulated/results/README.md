# Controlled simulation study: results

Find the figures, tables, and rebuild command in the [report index](reported/README.md).
For experiment design and reruns, see the [simulation protocol](../README.md).

| Analysis | Saved results |
| --- | --- |
| Three-client biological recovery | [Summary](../robustness/summary.tsv), [run-level metrics](../robustness/run_metrics.tsv.gz), [fedRBE–limma agreement](../robustness/equivalence.tsv) |
| Three-client variance partitioning | [Lab and condition fractions of the A and B features](variance_fractions.tsv.gz) |
| Five-client missingness and overlap | [Feature retention, recovery, and random forests](missingness_overlap/README.md) |
| Downstream learning under sample imbalance | [Random forests and k-means](imbalance_downstream/README.md) |
| Downstream learning under confounding | [Random forests and k-means](confounding_downstream/README.md) |
| Sample-size scaling | [fedRBE–limma summary across four sample sizes](../sample_size_scaling/summary.tsv) |
| Contrast slopes by missing fraction | [Masked-truth and corrected slopes for the partially overlapping five-client panels](missing_fraction_slopes.tsv) |

## Sample-level predictions

The confounding and missingness folders each have a Git LFS archive, `predictions.zip`. To inspect it,
extract it from the repository root. Git ignores the extracted `predictions/` directory.

```bash
pixi run python -m zipfile -e evaluation_data/simulated/results/missingness_overlap/predictions.zip \
  evaluation_data/simulated/results/missingness_overlap/
```

Archived predictions use fedRBE or d-ComBat for both learners on corrected inputs.
Reruns use limma or ComBat for the central learner.
