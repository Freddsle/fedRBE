# Reported simulation figures and tables

| Item | Figure or table | Source or plotted values |
| --- | --- | --- |
| Table SR1, Figure S10 | [Recovery table](sr1_recovery.tsv), [differential expression](../../../../figures/suppl/Figure_S10.png) | [Run summary](../../robustness/summary.tsv), [run metrics](../../robustness/run_metrics.tsv.gz), [plotted means](plotted_values_three_client.tsv) |
| S4 | [FedRBE–limma agreement](s4_agreement.tsv) | [Three-client comparisons](../../robustness/equivalence.tsv), [five-client metrics](../missingness_overlap/informative_metrics.tsv.gz) |
| SR2 table | [Slopes by missing fraction](sr2_missing_fraction.tsv) | [Per-dataset slopes](../missing_fraction_slopes.tsv), [common-cell slopes](../missingness_overlap/informative_common_cell_slopes.tsv) |
| Figure S11 | [Learning under sample imbalance](../../../../figures/suppl/Figure_S11.png) | [Plotted values](sr2a_plotted_values.tsv) |
| Figure S12 | [Learning under confounding](../../../../figures/suppl/Figure_S12.png) | [Plotted values](sr2_plotted_values.tsv) |
| SR3–SR4 tables | [Between-lab error and condition contrasts](sr3_sr4_correction.tsv) | [Five-client scores](../missingness_overlap/README.md#correction-scores-on-shared-measurements) |
| Figure S8 | [Feature retention](../../../../figures/suppl/Figure_S8.png) | [Feature counts](sr3_feature_counts.tsv), [retention by lab count](sr3_retention_by_labs.tsv), [plotted means](sr3_plotted_values.tsv) |
| Figure S9 | [Variance partitioning](../../../../figures/suppl/Figure_S9.png) | [Feature fractions](../variance_fractions.tsv.gz) |
| Figure S13 | [Learning by missing-value route](../../../../figures/suppl/Figure_S13.png) | [Plotted values](sr4_plotted_values.tsv) |
| Complete-feature baseline | [Median RF MCC](complete_feature_baseline.tsv) | 1,800 features assigned to all five labs at 0% missingness, joint correction |
| Figures S14–S15, FedRBE and d-ComBat | [LOCO](../../../../figures/suppl/Figure_S14.png), [within-lab 70:30](../../../../figures/suppl/Figure_S15.png) | [LOCO](sr5_plotted_values.tsv), [70:30](sr6_plotted_values.tsv) |
| Figures S3–S5 | [Three-client scenarios](../../../../figures/suppl/Figure_S3.png), [intensity-dependent shifts](../../../../figures/suppl/Figure_S4.png), [five-client panels and missingness](../../../../figures/suppl/Figure_S5.png) | Toy data |

The tables give unrounded values. A blank dataset count means the comparison is
inapplicable. A blank value with zero datasets means all slopes are undefined.

Random forest (RF) plots average MCC over five seeds. In Figures S11 and S12 a
leave-one-lab-out (LOCO) box holds the three held-out labs of each dataset; the other LOCO
panels average across held-out labs. Within-lab 70:30 scores use the pooled test set.
Figures S11 and S12 fit RF correction on training samples. Their k-means panels and
Figures S13–S15 correct all samples.

## Rebuild the results

Run from the repository root with Poppler (`pdftoppm`) installed.

```bash
pixi run --frozen python evaluation_data/simulated/reporting/build_report.py
```

Figures S8–S15 go to `figures/suppl/`. TSVs go here. To rebuild
only the tables, pass an output directory to the [table builder](../../reporting/table_values.py).
For regenerating experiment inputs, see the [simulation protocol](../../README.md).

## Inputs to the design and interpretation

The five-client design targets a ratio of 10 for the SD of feature means divided
by the median within-feature SD. Calibration uses features with at least ten log
intensities per lab. [E. coli calibration](ecoli_spread.tsv)

To compare noise and correction by lab, join `root` to `run` and match the lab.
[Lab noise scales](noise_scales.tsv) · [LOCO dataset means](../missingness_overlap/informative_dcombat_generated_run_means.tsv)

```bash
pixi run --frozen python evaluation_data/simulated/reporting/ecoli_spread.py /path/to/ecoli_spread.tsv
pixi run --frozen Rscript evaluation_data/simulated/reporting/noise_scales.R \
  /path/to/informative_missingness_campaign/runs /path/to/noise_scales.tsv
```
