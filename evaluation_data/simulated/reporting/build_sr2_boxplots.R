#!/usr/bin/env Rscript
# Figures S11 and S12 from the saved results. K-means and RF under sample imbalance
# and under confounding.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
repo <- normalizePath(file.path(here, "..", "..", ".."))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply an output directory")
out <- args[1]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
suppressPackageStartupMessages(library(ggplot2))
source(file.path(repo, "evaluation_utils/figure_aggregate_utils.R"))
source(file.path(here, "figure4_panels.R"))
grDevices::pdf(NULL)

figures <- list(
  list(stem = "Figure_S11", values = "sr2a_plotted_values.tsv", height = 119,
       results = "imbalance_downstream",
       designs = c(balanced = "Balanced\nη² = 0",
                   mild_imbalanced = "Mild imbalance\nη² = 0.025",
                   strong_imbalanced = "Strong imbalance\nη² = 0.044")),
  list(stem = "Figure_S12", values = "sr2_plotted_values.tsv", height = 114,
       results = "confounding_downstream",
       designs = c(confounded_p50 = "p = 0.50\nη² = 0",
                   confounded_p30 = "p = 0.30\nη² = 0.16",
                   confounded_p15 = "p = 0.15\nη² = 0.49",
                   confounded_p05 = "p = 0.05\nη² = 0.80")))
arms <- c(no_label = "No-label correction", label_aware = "Label-aware correction")
labs <- paste0("batch", 1:3)
dataset_means <- function(results, file, task, metric, lab) {
  scores <- read.delim(file.path(repo, "evaluation_data/simulated/results", results, file),
                       check.names = FALSE)
  scores <- scores[scores$task == task & scores$metric == metric & scores$lab %in% lab, ]
  stopifnot(all(scores$n_learner_seeds == 5L), all(is.finite(scores$mean)))
  scores
}
# Panel rows of a figure: k-means on all samples, the three held-out labs of a dataset in
# one leave-one-lab-out box, and the pooled test set of the within-lab 70:30 split.
panel_rows <- function(results, designs) {
  kmeans <- dataset_means(results, "generated_run_means.tsv", "kmeans", "ARI", "pooled")
  loco <- dataset_means(results, "generated_run_means.tsv", "rf", "MCC", labs)
  loco$test_lab <- loco$lab
  loco$lab <- "held-out labs"
  split <- dataset_means(results, "generated_run_means_within_lab_70_30.tsv", "rf", "MCC",
                         "pooled")
  list(panel_row("a", "a) k-means clustering", kmeans, "scenario", designs),
       panel_row("b", "b) RF leave-one-lab-out", loco, "scenario", designs),
       panel_row("c", "c) RF within-lab 70:30", split, "scenario", designs))
}

# One panel of an arm. The uncorrected boxes recur in both arms.
panel <- function(row, arm) {
  built <- figure4_panel(row, after = arm,
                         title = if (arm == names(arms)[1]) row$title else " ",
                         runs = rep(1:10, each = if (row$letter == "b") length(labs) else 1L))
  list(plot = built$plot, values = cbind(panel = row$letter, arm = arm, built$values))
}

# Arm headers, one stack of panels per arm with equal plotting heights, shared legend.
draw <- function(panels) {
  grid::grid.newpage()
  rows <- grid::unit.c(grid::unit(6, "mm"), grid::unit(1, "null"), grid::unit(8, "mm"))
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(3, length(arms), heights = rows)))
  for (column in seq_along(arms)) {
    grid::pushViewport(grid::viewport(layout.pos.row = 1, layout.pos.col = column))
    grid::grid.text(arms[[column]], gp = grid::gpar(fontsize = 9.5, fontface = "bold"))
    grid::popViewport()
    grid::pushViewport(grid::viewport(layout.pos.row = 2, layout.pos.col = column))
    grid::grid.draw(do.call(rbind, lapply(panels[[column]], function(item) {
      ggplotGrob(item$plot + theme(legend.position = "none"))
    })))
    grid::popViewport()
  }
  grid::pushViewport(grid::viewport(layout.pos.row = 3))
  legend_plot <- panels[[1]][[1]]$plot
  # Keep the four correction states before the batch-free reference.
  fill_guide <- legend_plot$scales$get_scales("fill")$guide
  fill_guide$params$order <- 1L
  grid::grid.draw(extract_plot_legend(legend_plot + guides(fill = fill_guide)))
  grid::popViewport(2)
}

for (figure in figures) {
  rows <- panel_rows(figure$results, figure$designs)
  panels <- lapply(names(arms), function(arm) lapply(rows, panel, arm = arm))
  save_result_png(file.path(out, paste0(figure$stem, ".png")), 180, figure$height, draw(panels))
  values <- do.call(rbind, lapply(panels, function(arm) {
    do.call(rbind, lapply(arm, `[[`, "values"))
  }))
  write_values(values, file.path(out, figure$values))
}
