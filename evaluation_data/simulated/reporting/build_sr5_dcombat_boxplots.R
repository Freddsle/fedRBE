#!/usr/bin/env Rscript
# Figures S14 and S15 from the saved results.
# Five-client RF after FedRBE or d-ComBat, corrected on all samples.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
repo <- normalizePath(file.path(here, "..", "..", ".."))
results <- file.path(repo, "evaluation_data/simulated/results/missingness_overlap")
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply an output directory")
out <- args[1]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
suppressPackageStartupMessages(library(ggplot2))
source(file.path(repo, "evaluation_utils/figure_aggregate_utils.R"))
source(file.path(here, "figure4_panels.R"))
grDevices::pdf(NULL)
truth_label <- "limmaRBE / FedRBE keep (median)"

levels <- c("0" = "0%", "0.1" = "10%", "0.3" = "30%", "0.5" = "50%")
methods <- c(no_label = "limmaRBE / FedRBE", dcombat = "ComBat / d-ComBat")
# One figure per RF protocol, from the scores of its scoring population.
figures <- list(
  list(stem = "Figure_S14", values = "sr5_plotted_values.tsv",
       table = "informative_dcombat_generated_run_means.tsv", labs = paste0("batch", 1:5),
       metric = "MCC, mean of five labs", lab = "held-out labs"),
  list(stem = "Figure_S15", values = "sr6_plotted_values.tsv",
       table = "informative_dcombat_generated_run_means_within_lab_70_30.tsv", labs = "pooled",
       metric = "MCC, pooled test set", lab = "pooled test set"))
# Panel a shows the keep route. Panels b-e compare the methods on the drop and impute
# routes; the keep-route scores of the same datasets give each learner's reference bar.
routes <- list(c("keep", "no_label"), c("drop", "no_label"), c("drop", "dcombat"),
               c("impute", "no_label"), c("impute", "dcombat"))

for (figure in figures) {
  scores <- read.delim(file.path(results, figure$table), check.names = FALSE)
  scores <- rf_dataset_means(scores, figure$labs)
  stopifnot(all(scores$panel == "overlap"),
            all(table(scores$target, scores$state, scores$learner) == 10L))
  scores$metric <- figure$metric
  scores$lab <- figure$lab

  rows <- lapply(seq_along(routes), function(i) {
    route <- routes[[i]][1]
    method <- routes[[i]][2]
    prefix <- if (route == "keep") "" else paste0(route, "_")
    selected <- scores[scores$state %in% c("no_label", paste0(prefix, c("uncorrected", method))), ]
    if (route != "keep") selected$state[selected$state == "no_label"] <- "keep_no_label"
    selected$scenario <- paste("overlap", route, selected$target)
    title <- sprintf("%s) %s route: %s", letters[i], tools::toTitleCase(route), methods[[method]])
    list(row = panel_row(letters[i], title, selected, "target", levels),
         after = paste0(prefix, method), before = paste0(prefix, "uncorrected"),
         truth = if (route == "keep") "no_label" else "keep_no_label")
  })
  drawn <- lapply(rows, function(item) {
    figure4_panel(item$row, after = item$after, before = item$before, truth = item$truth)
  })

  # The keep route stands alone in the first row.
  layout <- append(drawn, list(list(plot = ggplot() + theme_void())), after = 1L)
  save_result_png(file.path(out, paste0(figure$stem, ".png")), 180, 164, draw_columns(layout))
  values <- do.call(rbind, lapply(seq_along(drawn), function(i) {
    cbind(panel = rows[[i]]$row$letter, drawn[[i]]$values)
  }))
  write_values(unique(values), file.path(out, figure$values))
}
