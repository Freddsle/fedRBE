# Run from the repository root with the project's R environment.
source("evaluation_utils/figure_aggregate_utils.R")
suppressPackageStartupMessages(source_plotting_utils())

figure3_datasets <- list(
  ecoli   = list(load = load_ecoli_data,   model = ~ condition + lab,   shape = "lab"),
  ovarian = list(load = load_ovarian_data, model = ~ Status + Dataset, shape = "Dataset"),
  ccrcc   = list(load = load_ccrcc_data,   model = ~ condition + lab,   shape = "lab"),
  quartet = list(load = load_quartet_data, model = ~ condition + batch, shape = "batch_code")
)

# Use the evaluation's aligned, complete features, PCA and variancePartition fits.
# Each feature has its own model, so its variance fractions can be fitted in blocks.
collect_figure3_panel <- function(dataset) {
  gc()
  spec <- figure3_datasets[[dataset]]
  aligned <- prepare_plot_matrices(spec$load("label_aware"))
  metadata <- aligned$metadata
  matrices <- aligned$plot_matrices
  rm(aligned)
  gc()
  terms <- attr(terms(spec$model), "term.labels")
  lapply(matrices, function(measurements) {
    pca <- gram_pca_scores(measurements)
    samples <- metadata[rownames(pca$scores), , drop = FALSE]
    scores <- data.frame(pca$scores, group = samples[[terms[1]]], batch = samples[[spec$shape]])
    blocks <- split(seq_len(nrow(measurements)), (seq_len(nrow(measurements)) - 1L) %/% 512L)
    fractions <- do.call(rbind, lapply(blocks, function(rows) {
      variance_partition_long(measurements[rows, , drop = FALSE], metadata, spec$model)
    }))
    fractions$variable <- factor(fractions$variable, levels = terms)
    list(scores = scores, percent = 100 * pca$var_expl[1:2], fractions = fractions)
  })
}

group_colours <- c(Glu = "#0072B2", Pyr = "#C55702", normal = "#0072B2",
                   "ovarian tumour" = "#C55702", Normal = "#0072B2", Tumor = "#C55702",
                   D5 = "#0072B2", D6 = "#C55702", F7 = "#009E73", M8 = "#764A92")
group_labels <- c(Glu = "Glucose", Pyr = "Pyruvate", normal = "Control", "ovarian tumour" = "Tumor",
                  Normal = "Normal", Tumor = "Tumor", D5 = "D5", D6 = "D6", F7 = "F7", M8 = "M8")
term_labels <- c(condition = "Condition", Status = "Condition", lab = "Dataset",
                 Dataset = "Dataset", batch = "Batch")
figure_font <- "Liberation Sans"

scatter_plot <- function(state, title, dataset) {
  axis_titles <- sprintf("PC%d [%.2f%%]", 1:2, state$percent)
  ggplot(state$scores, aes(PC1, PC2, colour = group, shape = batch)) +
    geom_point(size = 0.9, stroke = 0.32) +
    scale_color_manual(values = group_colours, labels = group_labels) +
    scale_x_continuous(breaks = scales::breaks_pretty(n = 4), guide = guide_axis(check.overlap = TRUE)) +
    scale_y_continuous(breaks = scales::breaks_pretty(n = 4)) +
    labs(title = title, x = axis_titles[1], y = axis_titles[2], colour = "Condition",
         shape = if (dataset == "quartet") "Batch" else "Dataset") +
    guides(colour = guide_legend(order = 1, override.aes = list(size = 1.9)),
           shape = guide_legend(order = 2, nrow = if (dataset == "ovarian") 2 else 1,
                                override.aes = list(size = 1.9))) +
    theme_classic(base_size = 8, base_family = figure_font) +
    theme(plot.title = element_text(size = 8.5, hjust = 0.5, margin = margin(b = 2)),
          axis.title = element_text(size = 8), axis.text = element_text(size = 7.5, colour = "black"),
          axis.ticks.length = unit(1, "mm"), axis.line = element_line(linewidth = 0.28),
          axis.ticks = element_line(linewidth = 0.28), plot.margin = margin(1, 3, 2, 1),
          legend.position = "bottom", legend.box = "vertical", legend.direction = "horizontal",
          legend.box.just = "left", legend.title.position = "left", legend.byrow = TRUE,
          legend.title = element_text(size = 8), legend.text = element_text(size = 7.8),
          legend.key.width = unit(3.5, "mm"), legend.key.height = unit(3.1, "mm"),
          legend.key.spacing.x = unit(1.6, "mm"), legend.spacing.y = unit(0.6, "mm"),
          legend.margin = margin(0, 0, 0, 0))
}

variance_plot <- function(fractions) {
  medians <- tapply(fractions$value, fractions$variable, median)
  labels <- sprintf("%s\n%.2f", term_labels[names(medians)], medians)
  ggplot(fractions, aes(variable, value, fill = variable)) +
    geom_boxplot(width = 0.60, linewidth = 0.32, outlier.size = 0.42, outlier.stroke = 0.1) +
    scale_fill_manual(values = c("#F8766D", "#00BFC4"), guide = "none") +
    scale_x_discrete(labels = setNames(labels, names(medians))) +
    scale_y_continuous(breaks = c(0, 0.5, 1), minor_breaks = c(0.25, 0.75)) +
    coord_cartesian(ylim = c(0, 1)) +
    labs(x = NULL, y = "Variance fraction") +
    theme_minimal(base_size = 8, base_family = figure_font) +
    theme(axis.title = element_text(size = 8), axis.text = element_text(size = 7.5, colour = "black"),
          axis.text.x = element_text(lineheight = 0.95), panel.grid.major.x = element_blank(),
          panel.grid.major.y = element_line(colour = "grey82", linewidth = 0.26),
          panel.grid.minor.y = element_line(colour = "grey90", linewidth = 0.2),
          plot.margin = margin(3, 3, 1, 1))
}

figure3_panel_grob <- function(data, dataset, title) {
  before <- scatter_plot(data$uncorrected, "Before correction", dataset)
  after <- scatter_plot(data$fed_corrected, "After FedRBE", dataset)
  legend <- extract_plot_legend(after)
  legend$vp <- NULL
  legend <- gtable::gtable_add_cols(legend, unit(1, "null"))
  legend <- gtable::gtable_add_rows(legend, unit(1, "null"))
  charts <- patchwork::wrap_plots(
    before + theme(legend.position = "none"), after + theme(legend.position = "none"),
    variance_plot(data$uncorrected$fractions), variance_plot(data$fed_corrected$fractions),
    ncol = 2, heights = c(1.15, 1)
  )
  heading <- textGrob(title, x = 0, just = "left",
                      gp = gpar(fontfamily = figure_font, fontface = "bold", fontsize = 10))
  gtable::gtable_col(dataset, list(heading, patchwork::patchworkGrob(charts), legend),
                     width = unit(1, "null"),
                     heights = unit.c(unit(5.7, "mm"), unit(1, "null"), unit(13, "mm")))
}

write_figure3 <- function(data, directory) {
  titles <- list(ecoli = expression(bold("a) ") * bolditalic("E. coli") * bold(" (proteomics)")),
                 ovarian = "b) Ovarian cancer (microarrays)", ccrcc = "c) ccRCC (proteomics)",
                 quartet = "d) Quartet (multi-omics)")
  draw <- function() {
    grid.newpage()
    panels <- Map(figure3_panel_grob, data[names(titles)], names(titles), titles)
    figure <- gtable::gtable_matrix("Figure 3", matrix(panels, nrow = 2, byrow = TRUE),
                                   widths = unit(c(1, 1), "null"), heights = unit(c(1, 1), "null"))
    figure <- gtable::gtable_add_col_space(figure, unit(4, "mm"))
    figure <- gtable::gtable_add_row_space(figure, unit(3, "mm"))
    grid.draw(gtable::gtable_add_padding(figure, unit(2, "mm")))
  }
  dir.create(directory, recursive = TRUE, showWarnings = FALSE)
  staging <- withr::local_tempfile(tmpdir = directory, fileext = ".png")
  save_grid_png(draw, staging, 18.5 / 2.54, 18 / 2.54, dpi = 600)
  stopifnot(file.rename(staging, file.path(directory, "Figure_3.png")))
}

if (sys.nframe() == 0L) {
  data.table::setDTthreads(1L)
  # Read the largest input before loading the variance-fitting package.
  dataset_order <- c("ovarian", "ccrcc", "ecoli", "quartet")
  data <- setNames(lapply(dataset_order, collect_figure3_panel), dataset_order)
  gc()
  write_figure3(data, "figures/main")
}
