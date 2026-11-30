#!/usr/bin/env Rscript
# Figure S9 from the saved results. Three-client variance partitioning of the A and B
# features by scenario and correction state.

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))))
repo <- normalizePath(file.path(here, "..", "..", ".."))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Supply an output directory")
out <- args[1]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(grid)
})
setDTthreads(1L)

states <- c(uncorrected = "Uncorrected", no_label = "No-label",
            label_aware = "Label-aware", truth = "Truth")
panels <- data.table(
  scenario = c("balanced", "mild_imbalanced", "strong_imbalanced",
               "confounded_p50", "confounded_p30", "confounded_p15", "confounded_p05",
               "intensity_lower", "intensity_dependent"),
  title = paste0(letters[1:9], ") ", c(
    "Balanced", "Mild imbalance", "Strong imbalance",
    "Confounding, p = 0.50", "Confounding, p = 0.30",
    "Confounding, p = 0.15", "Confounding, p = 0.05",
    "Intensity-dependent, λ = 0.5", "Intensity-dependent, λ = 1")),
  row = rep(1:3, c(3, 4, 2)),
  first = c(1, 5, 9, 1, 4, 7, 10, 3, 7),
  width = c(4, 4, 4, 3, 3, 3, 3, 4, 4)
)
fills <- c(condition = "#F8766D", lab = "#00BFC4")
font <- "Liberation Sans"

scenario_plot <- function(data, title) {
  values <- melt(data, id.vars = "state", measure.vars = names(fills),
                 variable.name = "component", variable.factor = FALSE)
  values[, x := match(state, names(states)) + c(condition = -0.235, lab = 0.235)[component]]
  medians <- values[, .(label = sprintf("%.2f", median(value))), by = .(component, x)]
  median_y <- -0.093
  rules <- expand.grid(state = 1:4, value = seq(0, 1, 0.25))

  ggplot() +
    geom_segment(data = rules, aes(x = state - 0.46, xend = state + 0.46,
                                   y = value, yend = value),
                 colour = "grey88", linewidth = 0.24) +
    annotate("segment", x = c(1.5, 2.5, 3.5), xend = c(1.5, 2.5, 3.5),
             y = 0, yend = 1, colour = "grey85", linewidth = 0.18) +
    geom_boxplot(data = values,
                 aes(x, value, fill = component, group = interaction(state, component)),
                 width = 0.26, linewidth = 0.28, outlier.size = 0.34, outlier.stroke = 0.08) +
    geom_text(data = medians, aes(x, y = median_y, label = label, colour = component),
              family = font, size = 2.42) +
    scale_colour_manual(values = c(condition = "#91372E", lab = "#00656A"), guide = "none") +
    scale_fill_manual(values = fills, guide = "none") +
    scale_x_continuous(breaks = 1:4, labels = NULL, expand = expansion(0),
                       sec.axis = dup_axis(breaks = 1:4, labels = unname(states), name = NULL)) +
    scale_y_continuous(breaks = c(median_y, 0, 0.5, 1),
                       labels = c("Median", "0.0", "0.5", "1.0"),
                       expand = expansion(0)) +
    coord_cartesian(xlim = c(0.5, 4.5), ylim = c(-0.15, 1.035)) +
    labs(title = title, x = NULL, y = NULL) +
    theme_minimal(base_size = 8, base_family = font) +
    theme(panel.grid = element_blank(),
          plot.title = element_text(size = 9.3, face = "bold", margin = margin(b = 4)),
          axis.text.y = element_text(size = 7.2, colour = "black", margin = margin(r = 2)),
          axis.text.x.top = element_text(size = 6.8, colour = "black", margin = margin(b = 3)),
          plot.margin = margin(t = 5, r = 7, b = 4, l = 4))
}

figure_legend <- function() {
  keys <- data.frame(key = factor(names(fills), levels = names(fills)))
  plot <- ggplot(keys, aes(1, 1, fill = key)) +
    geom_point(shape = 22, size = 3, stroke = 0.3, colour = "grey20") +
    scale_fill_manual(values = fills, labels = c("Condition", "Lab"), name = NULL) +
    guides(fill = guide_legend(nrow = 1)) +
    theme_void(base_family = font, base_size = 8) +
    theme(legend.position = "bottom", legend.key.width = unit(5, "mm"),
          legend.key.spacing.x = unit(2, "mm"))
  gtable::gtable_filter(ggplotGrob(plot), "^guide-box-bottom$")
}

data <- fread(file.path(repo, "evaluation_data/simulated/results/variance_fractions.tsv.gz"))
# Features per dataset and state.
n <- data[, .N, by = .(scenario, run, state)]$N[1]
title <- sprintf("Three-client simulated data. A and B features (N = %s)",
                 format(n, big.mark = ","))
ragg::agg_png(file.path(out, "Figure_S9.png"), width = 250, height = 174, units = "mm",
              res = 600, background = "white")
grid.newpage()
layout <- grid.layout(
  nrow = 5, ncol = 14,
  widths = unit.c(unit(6, "mm"), unit(rep(1, 12), "null"), unit(3, "mm")),
  heights = unit.c(unit(10, "mm"), unit(rep(1, 3), "null"), unit(9, "mm")))
pushViewport(viewport(layout = layout))
pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 2:13))
grid.text(title, x = unit(4, "pt"), just = "left",
          gp = gpar(fontfamily = font, fontface = "bold", fontsize = 11))
popViewport()
pushViewport(viewport(layout.pos.row = 2:4, layout.pos.col = 1))
grid.text("Variance fraction", rot = 90, gp = gpar(fontfamily = font, fontsize = 8))
popViewport()
for (i in seq_len(nrow(panels))) {
  spec <- panels[i]
  cols <- seq.int(from = spec$first + 1L, length.out = spec$width)
  plot <- scenario_plot(data[scenario == spec$scenario], spec$title)
  print(plot, vp = viewport(layout.pos.row = spec$row + 1L, layout.pos.col = cols))
}
pushViewport(viewport(layout.pos.row = 5, layout.pos.col = 2:13))
grid.draw(figure_legend())
popViewport(2)
invisible(dev.off())
