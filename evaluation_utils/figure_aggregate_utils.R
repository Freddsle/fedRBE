require_figure_packages <- function(required = c("tidyverse", "ggplot2", "grid", "gtable", "rlang", "dplyr", "tidyr", "tibble", "glue")) {
  missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing) > 0) {
    stop("Missing required R packages: ", paste(missing, collapse = ", "), call. = FALSE)
  }
}


require_figure4_packages <- function(required = c("coin", "ggplot2", "grid", "gtable", "rlang")) {
  require_figure_packages(required)
}


# Paths in this file are relative to the repository root, the working directory
# of the evaluation scripts.
source_plotting_utils <- function() {
  source(file.path("evaluation_utils", "plots_eda.R"))
  source(file.path("evaluation_utils", "evaluation_funcs.R"))
}


correction_arm_titles <- c(label_aware = "Label-aware correction", no_label = "Label-free correction",
                           label_free = "Label-free correction")


# CORRECTION_ARM selects the corrected outputs under after/<arm>/.
correction_arm <- function() {
  match.arg(Sys.getenv("CORRECTION_ARM", "label_aware"), names(correction_arm_titles))
}


# Path of paper figure `number` (e.g. "4", "S2"): figures/<section>/Figure_<number>
# for the arm the paper reports, figures/candidate/Figure_<number>_<arm> otherwise
# (reported_arm = NULL when the paper reports other artwork).
paper_figure_path <- function(number, section, reported_arm, suffix = ".png") {
  arm <- correction_arm()
  if (identical(arm, reported_arm)) {
    return(file.path("figures", section, paste0("Figure_", number, suffix)))
  }
  file.path("figures", "candidate", paste0("Figure_", number, "_", arm, suffix))
}


# Run by Rscript without CORRECTION_ARM, a figure script draws both arms: this
# runs the calling script once per arm, each in its own environment, and then
# exits. An error in an arm stops the run. A sourced script, or one with
# CORRECTION_ARM set, continues with that single arm. arm_specific names
# environment variables (e.g. output paths) that fit only one arm; setting them
# requires CORRECTION_ARM.
run_each_correction_arm <- function(figure, arm_specific = character()) {
  if (sys.nframe() != 1L || nzchar(Sys.getenv("CORRECTION_ARM"))) {
    return(invisible(NULL))
  }
  if (length(arm_specific) > 0L && any(nzchar(Sys.getenv(arm_specific)))) {
    stop(paste(arm_specific, collapse = " and "), " fit only one arm; set CORRECTION_ARM",
         call. = FALSE)
  }
  script_path <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
  for (arm in c("label_aware", "no_label")) {
    cat("==", figure, arm, "==\n")
    Sys.setenv(CORRECTION_ARM = arm)
    source(script_path, local = new.env())
  }
  quit(save = "no")
}


read_matrix_table <- function(path, zip_inner_file = NULL) {
  read_with_base <- function(table_path, inner_file = NULL) {
    if (file.exists(table_path)) {
      return(utils::read.delim(table_path, header = TRUE, row.names = 1, check.names = FALSE))
    }

    zip_candidates <- unique(c(
      paste0(table_path, ".zip"),
      sub("\\.[^.]+$", ".zip", table_path)
    ))
    zip_path <- zip_candidates[file.exists(zip_candidates)][1]
    if (!is.null(inner_file) && !is.na(zip_path)) {
      connection <- unz(zip_path, inner_file)
      return(utils::read.delim(connection, header = TRUE, row.names = 1, check.names = FALSE))
    }

    stop("Matrix file not found: ", table_path, call. = FALSE)
  }

  if (!requireNamespace("data.table", quietly = TRUE)) {
    return(read_with_base(path, zip_inner_file))
  }

  if (file.exists(path)) {
    table <- data.table::fread(path, data.table = FALSE, check.names = FALSE)
  } else {
    zip_candidates <- unique(c(
      paste0(path, ".zip"),
      sub("\\.[^.]+$", ".zip", path)
    ))
    zip_path <- zip_candidates[file.exists(zip_candidates)][1]
    if (is.null(zip_inner_file) || is.na(zip_path) || !nzchar(Sys.which("unzip"))) {
      return(read_with_base(path, zip_inner_file))
    }
    table <- data.table::fread(
      cmd = paste("unzip -p", shQuote(zip_path), shQuote(zip_inner_file)),
      data.table = FALSE,
      check.names = FALSE
    )
  }

  if (ncol(table) < 2) {
    stop("Matrix table must contain row ids and at least one sample column: ", path, call. = FALSE)
  }
  row_ids <- table[[1]]
  table[[1]] <- NULL
  rownames(table) <- row_ids
  table
}


align_matrices_to_metadata <- function(uncorrected, fed_corrected, metadata) {
  sample_order <- rownames(metadata)
  matrices <- list(uncorrected = uncorrected, fed_corrected = fed_corrected)

  for (matrix_name in names(matrices)) {
    missing_samples <- setdiff(sample_order, colnames(matrices[[matrix_name]]))
    if (length(missing_samples) > 0) {
      stop(
        matrix_name,
        " matrix is missing metadata samples: ",
        paste(head(missing_samples), collapse = ", "),
        call. = FALSE
      )
    }
  }

  shared_features <- Reduce(intersect, lapply(matrices, rownames))
  if (length(shared_features) == 0) {
    stop("No shared features across Figure 3 matrices.", call. = FALSE)
  }

  aligned <- lapply(matrices, function(matrix_data) {
    matrix_data[shared_features, sample_order, drop = FALSE]
  })
  aligned$metadata <- metadata
  aligned
}


prepare_plot_matrices <- function(data, matrix_names = c("uncorrected", "fed_corrected")) {
  complete_features <- lapply(matrix_names, function(matrix_name) {
    rownames(data[[matrix_name]])[stats::complete.cases(data[[matrix_name]])]
  })
  names(complete_features) <- matrix_names
  reference_features <- complete_features[[1]]
  for (matrix_name in names(complete_features)[-1]) {
    if (!identical(reference_features, complete_features[[matrix_name]])) {
      stop(
        "Complete plotted feature sets differ between matrices; refusing to silently drop data for ",
        matrix_name,
        ".",
        call. = FALSE
      )
    }
  }
  if (length(reference_features) == 0) {
    stop("No complete features available for plotting.", call. = FALSE)
  }

  data$plot_matrices <- lapply(matrix_names, function(matrix_name) {
    data[[matrix_name]][reference_features, , drop = FALSE]
  })
  names(data$plot_matrices) <- matrix_names
  data
}


# Dataset loaders return the aligned uncorrected and fedRBE matrices of one
# correction arm, with sample metadata.
load_ecoli_data <- function(correction_arm) {
  data_path <- file.path("evaluation_data", "ecoli")
  after_path <- file.path(data_path, "after", correction_arm)
  metadata <- utils::read.delim(
    file.path(data_path, "before", "initial_data", "central_batch_info.tsv"),
    header = TRUE, row.names = 1, check.names = FALSE
  )
  metadata$file <- rownames(metadata)

  align_matrices_to_metadata(
    uncorrected = read_matrix_table(file.path(data_path, "before", "central_intensities_log_UNION.tsv")),
    fed_corrected = read_matrix_table(file.path(after_path, "FedApp_corrected_data.tsv")),
    metadata = metadata
  )
}


load_ovarian_data <- function(correction_arm) {
  data_path <- file.path("evaluation_data", "ovarian_cancer")
  after_path <- file.path(data_path, "after", correction_arm)
  metadata <- utils::read.delim(
    file.path(data_path, "before", "all_metadata.tsv"),
    header = TRUE, row.names = 1, check.names = FALSE
  )
  rownames(metadata) <- gsub("^X", "", rownames(metadata))
  metadata$file <- rownames(metadata)

  align_matrices_to_metadata(
    uncorrected = read_matrix_table(
      file.path(data_path, "before", "central_input.tsv"),
      zip_inner_file = "central_input.tsv"
    ),
    fed_corrected = read_matrix_table(file.path(after_path, "FedApp_corrected_data.tsv")),
    metadata = metadata
  )
}


load_ccrcc_data <- function(correction_arm) {
  data_path <- file.path("evaluation_data", "ccRCC_studies")
  after_path <- file.path(data_path, "after", correction_arm)
  metadata <- do.call(rbind, lapply(c("PDC000127", "PXD030344", "PXD042844"), function(site) {
    design <- utils::read.delim(
      file.path(data_path, "before", site, "design.tsv"), check.names = FALSE
    )
    data.frame(
      file = design$Sample,
      condition = ifelse(design$Tumor == 1, "Tumor", "Normal"),
      lab = site,
      stringsAsFactors = FALSE
    )
  }))
  rownames(metadata) <- metadata$file

  align_matrices_to_metadata(
    uncorrected = read_matrix_table(file.path(data_path, "before", "central_intensities_log_UNION.tsv")),
    fed_corrected = read_matrix_table(file.path(after_path, "FedApp_corrected_data.tsv")),
    metadata = metadata
  )
}


quartet_donor_levels <- c("D5", "D6", "F7", "M8")
quartet_batch_levels <- c("B01", "B02", "B03", "B04")

quartet_condition_palette <- c(D5 = "#44abe7", D6 = "#c55702", F7 = "#009E73", M8 = "#F0E442")


# Joint all-modality k-means matrices of the Quartet evaluation.
load_quartet_data <- function(correction_arm) {
  data_path <- file.path("evaluation_data", "quartet_multiomics")
  after_path <- file.path(data_path, "after", correction_arm)
  metadata <- utils::read.delim(
    file.path(data_path, "all_modalities_metadata.tsv"),
    header = TRUE, check.names = FALSE
  )
  metadata$file <- metadata$pseudo_sample
  metadata$lab <- metadata$client
  # The final pseudo-sample component identifies the batch within each client.
  metadata$batch <- factor(paste0(metadata$client, "_B", sub(".*_", "", metadata$pseudo_sample)))
  metadata$batch_code <- factor(metadata$batch, labels = paste0("B", seq_len(nlevels(metadata$batch))))
  metadata$condition <- factor(metadata$condition, levels = quartet_donor_levels)
  metadata$lab <- factor(metadata$lab)
  rownames(metadata) <- metadata$file

  align_matrices_to_metadata(
    uncorrected = read_matrix_table(file.path(data_path, "before", "all_modalities_before_kmeans_matrix.tsv")),
    fed_corrected = read_matrix_table(file.path(after_path, "all_modalities_fedapp_kmeans_matrix.tsv")),
    metadata = metadata
  )
}


load_quartet_modality_data <- function(modality, correction_arm) {
  modality_before <- file.path("evaluation_data", "quartet_multiomics", "before", modality)
  modality_after <- file.path("evaluation_data", "quartet_multiomics", "after", correction_arm, modality)

  metadata <- utils::read.delim(
    file.path(modality_before, "metadata.tsv"),
    header = TRUE,
    check.names = FALSE
  )
  required_columns <- c("file", "condition", "batch", "batch_code")
  assert_columns(metadata, required_columns, paste(modality, "metadata"))
  if (anyNA(metadata[required_columns]) || anyDuplicated(metadata$file) ||
      any(!metadata$condition %in% quartet_donor_levels) ||
      any(!metadata$batch_code %in% quartet_batch_levels)) {
    stop("Missing, duplicated or unexpected Quartet metadata for ", modality, call. = FALSE)
  }
  batch_codes <- unique(metadata[c("batch", "batch_code")])
  if (anyDuplicated(batch_codes$batch) || anyDuplicated(batch_codes$batch_code)) {
    stop("Each batch must have exactly one short batch code for ", modality, call. = FALSE)
  }
  metadata$file <- as.character(metadata$file)
  metadata$condition <- factor(metadata$condition, levels = quartet_donor_levels)
  metadata$batch <- factor(metadata$batch)
  metadata$batch_code <- factor(metadata$batch_code, levels = quartet_batch_levels)
  rownames(metadata) <- metadata$file

  align_matrices_to_metadata(
    uncorrected = read_matrix_table(file.path(modality_before, "central_intensities_log_UNION.tsv")),
    fed_corrected = read_matrix_table(file.path(modality_after, "FedApp_corrected_data.tsv")),
    metadata = metadata
  )
}


make_dataset_diagnostic_panel <- function(title, pca_before, pca_after, variance_before, variance_after) {
  list(
    title = title,
    plots = list(
      pca_before = pca_before,
      pca_after = pca_after,
      variance_before = variance_before,
      variance_after = variance_after
    )
  )
}


extract_plot_legend <- function(plot) {
  plot_grob <- ggplot2::ggplotGrob(plot)
  legend_indices <- which(vapply(plot_grob$grobs, function(grob) {
    grepl("^guide-box", grob$name) && !inherits(grob, "zeroGrob")
  }, logical(1)))

  if (length(legend_indices) == 0) {
    return(grid::zeroGrob())
  }

  plot_grob$grobs[[legend_indices[1]]]
}


legend_is_present <- function(legend) {
  !inherits(legend, "zeroGrob")
}


plot_legend_width <- function(legend) {
  if (!legend_is_present(legend)) {
    return(grid::unit(0, "cm"))
  }
  if (!is.null(legend$widths)) {
    return(sum(legend$widths))
  }
  grid::grobWidth(legend)
}


max_plot_legend_width <- function(legends, padding = grid::unit(0.12, "cm")) {
  present <- legends[vapply(legends, legend_is_present, logical(1))]
  if (length(present) == 0) {
    return(grid::unit(0, "cm"))
  }

  Reduce(grid::unit.pmax, lapply(present, plot_legend_width)) + padding
}


draw_dataset_diagnostic_panel <- function(
  panel,
  title_fontsize = 12,
  subplot_row_gap = grid::unit(0, "cm"),
  subplot_column_gap = grid::unit(0, "cm"),
  legend_gap = grid::unit(0, "cm")
) {
  legends <- list(
    pca = extract_plot_legend(panel$plots$pca_after),
    variance = extract_plot_legend(panel$plots$variance_after)
  )
  legend_width <- max_plot_legend_width(legends)

  layout <- grid::grid.layout(
    nrow = 4,
    ncol = 5,
    heights = grid::unit.c(
      grid::unit(0.58, "cm"),
      grid::unit(1, "null"),
      subplot_row_gap,
      grid::unit(1, "null")
    ),
    widths = grid::unit.c(
      grid::unit(1, "null"),
      subplot_column_gap,
      grid::unit(1, "null"),
      legend_gap,
      legend_width
    )
  )
  grid::pushViewport(grid::viewport(layout = layout))
  grid::pushViewport(grid::viewport(layout.pos.row = 1, layout.pos.col = 1:5))
  grid::grid.text(
    panel$title,
    x = grid::unit(0, "npc"),
    y = grid::unit(0.48, "npc"),
    just = c("left", "center"),
    gp = grid::gpar(fontface = "bold", fontsize = title_fontsize)
  )
  grid::popViewport()

  plot_positions <- list(
    pca_before = c(2, 1),
    pca_after = c(2, 3),
    variance_before = c(4, 1),
    variance_after = c(4, 3)
  )
  for (plot_name in names(plot_positions)) {
    position <- plot_positions[[plot_name]]
    grid::pushViewport(grid::viewport(layout.pos.row = position[[1]], layout.pos.col = position[[2]]))
    grid::grid.draw(ggplot2::ggplotGrob(panel$plots[[plot_name]] + ggplot2::theme(legend.position = "none")))
    grid::popViewport()
  }

  legend_positions <- list(
    pca = c(2, 5),
    variance = c(4, 5)
  )
  for (legend_name in names(legend_positions)) {
    if (legend_is_present(legends[[legend_name]])) {
      position <- legend_positions[[legend_name]]
      grid::pushViewport(grid::viewport(layout.pos.row = position[[1]], layout.pos.col = position[[2]]))
      grid::grid.draw(legends[[legend_name]])
      grid::popViewport()
    }
  }

  grid::popViewport()
  invisible(panel)
}


interleave_null_units <- function(values, gap) {
  values <- as.numeric(values)
  if (length(values) == 0) {
    return(grid::unit(0, "null"))
  }

  units <- grid::unit(values[[1]], "null")
  if (length(values) == 1) {
    return(units)
  }

  for (index in seq(2, length(values))) {
    units <- grid::unit.c(units, gap, grid::unit(values[[index]], "null"))
  }
  units
}


arrange_dataset_panels <- function(
  panels,
  ncol = 2,
  panel_heights = NULL,
  panel_widths = NULL,
  title_fontsize = 8,
  dataset_row_gap = grid::unit(0, "cm"),
  dataset_column_gap = grid::unit(0, "cm"),
  subplot_row_gap = grid::unit(0, "cm"),
  subplot_column_gap = grid::unit(0, "cm"),
  legend_gap = grid::unit(0, "cm")
) {
  nrow <- ceiling(length(panels) / ncol)
  if (is.null(panel_heights)) {
    panel_heights <- rep(1, nrow)
  }
  if (is.null(panel_widths)) {
    panel_widths <- rep(1, ncol)
  }
  list(
    panels = panels,
    nrow = nrow,
    ncol = ncol,
    panel_heights = panel_heights,
    panel_widths = panel_widths,
    title_fontsize = title_fontsize,
    dataset_row_gap = dataset_row_gap,
    dataset_column_gap = dataset_column_gap,
    subplot_row_gap = subplot_row_gap,
    subplot_column_gap = subplot_column_gap,
    legend_gap = legend_gap
  )
}


draw_dataset_panel_layout <- function(layout) {
  grid::grid.newpage()
  row_heights <- interleave_null_units(layout$panel_heights, layout$dataset_row_gap)
  col_widths <- interleave_null_units(layout$panel_widths, layout$dataset_column_gap)
  grid_layout <- grid::grid.layout(
    nrow = layout$nrow * 2 - 1,
    ncol = layout$ncol * 2 - 1,
    heights = row_heights,
    widths = col_widths
  )
  grid::pushViewport(grid::viewport(layout = grid_layout))
  for (index in seq_along(layout$panels)) {
    row_index <- ((index - 1) %/% layout$ncol) + 1
    col_index <- ((index - 1) %% layout$ncol) + 1
    grid::pushViewport(grid::viewport(layout.pos.row = row_index * 2 - 1, layout.pos.col = col_index * 2 - 1))
    draw_dataset_diagnostic_panel(
      layout$panels[[index]],
      title_fontsize = layout$title_fontsize,
      subplot_row_gap = layout$subplot_row_gap,
      subplot_column_gap = layout$subplot_column_gap,
      legend_gap = layout$legend_gap
    )
    grid::popViewport()
  }
  grid::popViewport()
  invisible(layout)
}


# Writes the grid drawing of draw() to a PNG, or an SVG for a .svg path; width and
# height are in inches. A path without extension is written as .png.
save_grid_png <- function(draw, output_path, width, height, dpi = 600) {
  output_format <- tolower(tools::file_ext(output_path))
  if (!nzchar(output_format)) {
    output_format <- "png"
    output_path <- paste0(output_path, ".png")
  }
  output_format <- match.arg(output_format, c("png", "svg"))

  dir.create(dirname(output_path), recursive = TRUE, showWarnings = FALSE)

  if (identical(output_format, "png")) {
    png_args <- list(filename = output_path, width = width, height = height, units = "in", res = dpi)
    if (isTRUE(capabilities("cairo"))) {
      png_args$type <- "cairo"
    }
    do.call(grDevices::png, png_args)
  } else {
    grDevices::svg(filename = output_path, width = width, height = height)
  }

  on.exit(grDevices::dev.off(), add = TRUE)
  draw()
  normalizePath(output_path, mustWork = TRUE)
}


assert_columns <- function(data, required_columns, source_name) {
  missing_columns <- setdiff(required_columns, names(data))
  if (length(missing_columns) > 0) {
    stop(
      source_name,
      " is missing columns: ",
      paste(missing_columns, collapse = ", "),
      call. = FALSE
    )
  }
}


prepare_figure4a_plot_data <- function(
  ari,
  dataset_order,
  dataset_labels,
  method_labels,
  scenario_order,
  seeds_per_group
) {
  assert_columns(ari, c("Dataset", "Target", "Method", "Seed", "ARI"), "ARI source")
  identity_columns <- c("Dataset", "Target", "Method", "Seed")
  if (anyNA(ari[identity_columns])) {
    stop("Missing ARI experiment keys", call. = FALSE)
  }

  plot_data <- ari[ari$Target == "condition" & ari$Dataset %in% dataset_order, , drop = FALSE]
  if (nrow(plot_data) == 0) {
    stop("No condition-target rows found for Figure 4a", call. = FALSE)
  }
  if (anyDuplicated(plot_data[identity_columns])) {
    stop("Duplicate ARI experiment keys", call. = FALSE)
  }
  for (metric in intersect(c("ARI", "AMI"), names(plot_data))) {
    scores <- suppressWarnings(as.numeric(plot_data[[metric]]))
    if (any(!is.finite(scores) | scores < -1 | scores > 1)) {
      stop(metric, " scores must be finite and between -1 and 1", call. = FALSE)
    }
    plot_data[[metric]] <- scores
  }

  missing_datasets <- setdiff(dataset_order, unique(plot_data$Dataset))
  if (length(missing_datasets) > 0) {
    stop("Figure 4a is missing ARI datasets: ", paste(missing_datasets, collapse = ", "), call. = FALSE)
  }

  unexpected_methods <- setdiff(unique(plot_data$Method), names(method_labels))
  if (length(unexpected_methods) > 0) {
    stop("Unexpected ARI methods: ", paste(unexpected_methods, collapse = ", "), call. = FALSE)
  }

  seed_counts <- table(
    factor(plot_data$Dataset, levels = dataset_order),
    factor(plot_data$Method, levels = names(method_labels))
  )
  if (any(seed_counts != seeds_per_group)) {
    stop(
      "Expected ", seeds_per_group, " seeds in every Figure 4a dataset/method group",
      call. = FALSE
    )
  }

  plot_data$DatasetLabel <- factor(
    unname(dataset_labels[plot_data$Dataset]),
    levels = unname(dataset_labels[dataset_order]),
    ordered = TRUE
  )
  plot_data$Scenario <- factor(
    unname(method_labels[plot_data$Method]),
    levels = scenario_order,
    ordered = TRUE
  )

  plot_data[order(plot_data$DatasetLabel, plot_data$Scenario, plot_data$Seed), , drop = FALSE]
}


map_classification_task_labels <- function(report, task_labels) {
  keys <- paste(report$data_name, report$predicted_target, sep = "|")
  unname(task_labels[keys])
}


map_classification_scenario_labels <- function(report, scenario_labels) {
  keys <- paste(
    tolower(as.character(report$learning_type)),
    tolower(as.character(report$data_preprocessing_name)),
    sep = "|"
  )
  unname(scenario_labels[keys])
}


prepare_figure4_classification_data <- function(
  report,
  cv_method,
  task_labels,
  task_order,
  scenario_labels,
  scenario_order,
  simulated_datasets,
  excluded_datasets,
  average_client_name,
  metric_name = "MCC"
) {
  assert_columns(
    report,
    c(
      "data_name",
      "data_preprocessing_name",
      "metric_name",
      "metric_value",
      "predicted_client_name",
      "cross_validation_method",
      "seed",
      "predicted_target",
      "learning_type"
    ),
    "classification source"
  )

  identity_columns <- c(
    "data_name", "data_preprocessing_name", "metric_name", "predicted_client_name",
    "cross_validation_method", "seed", "predicted_target", "learning_type"
  )
  if (anyNA(report[identity_columns])) {
    stop("Missing classification experiment keys", call. = FALSE)
  }
  subset <- report[
    report$metric_name == metric_name & report$cross_validation_method == cv_method,
    ,
    drop = FALSE
  ]
  subset$Task <- map_classification_task_labels(subset, task_labels)
  subset$Scenario <- map_classification_scenario_labels(subset, scenario_labels)

  unexpected_scenarios <- unique(subset[is.na(subset$Scenario), c("learning_type", "data_preprocessing_name"), drop = FALSE])
  if (nrow(unexpected_scenarios) > 0) {
    stop(
      "Unexpected classification scenarios in Figure 4 source data: ",
      paste(apply(unexpected_scenarios, 1, paste, collapse = "/"), collapse = ", "),
      call. = FALSE
    )
  }

  unmapped_real <- subset[
    is.na(subset$Task) &
      !(subset$data_name %in% simulated_datasets) &
      !(subset$data_name %in% excluded_datasets),
    c("data_name", "predicted_target"),
    drop = FALSE
  ]
  unmapped_real <- unique(unmapped_real)
  if (nrow(unmapped_real) > 0) {
    stop(
      "Unmapped real classification tasks in Figure 4 source data: ",
      paste(apply(unmapped_real, 1, paste, collapse = "/"), collapse = ", "),
      call. = FALSE
    )
  }

  subset <- subset[!is.na(subset$Task) & !is.na(subset$Scenario), , drop = FALSE]
  if (anyDuplicated(subset[identity_columns])) {
    stop("Duplicate classification experiment keys", call. = FALSE)
  }
  subset$metric_value <- suppressWarnings(as.numeric(subset$metric_value))
  lower_bound <- if (metric_name == "MCC") -1 else 0
  if (any(!is.finite(subset$metric_value) |
          subset$metric_value < lower_bound | subset$metric_value > 1)) {
    stop("Classification scores must be finite and within the metric's range",
         call. = FALSE)
  }
  # One score per test cohort and seed for both evaluations and learning
  # methods: the 70:30 test part of a cohort, or the held-out LOCO cohort. The
  # pooled score over all cohorts is left out.
  subset <- subset[subset$predicted_client_name != average_client_name, , drop = FALSE]

  subset$Task <- factor(subset$Task, levels = task_order, ordered = TRUE)
  subset$Scenario <- factor(subset$Scenario, levels = scenario_order, ordered = TRUE)

  subset[order(subset$Task, subset$Scenario, subset$predicted_client_name, subset$seed), , drop = FALSE]
}


prepare_figure4_plot_data <- function(
  ari,
  classification_report,
  dataset_order,
  dataset_labels,
  method_labels,
  task_labels,
  task_order,
  scenario_labels,
  scenario_order,
  simulated_datasets,
  excluded_datasets,
  average_client_name,
  seeds_per_group
) {
  ari_data <- prepare_figure4a_plot_data(
    ari = ari,
    dataset_order = dataset_order,
    dataset_labels = dataset_labels,
    method_labels = method_labels,
    scenario_order = scenario_order,
    seeds_per_group = seeds_per_group
  )
  loo_data <- prepare_figure4_classification_data(
    report = classification_report,
    cv_method = "Leave-One-Cohort-Out",
    task_labels = task_labels,
    task_order = task_order,
    scenario_labels = scenario_labels,
    scenario_order = scenario_order,
    simulated_datasets = simulated_datasets,
    excluded_datasets = excluded_datasets,
    average_client_name = average_client_name
  )
  split_data <- prepare_figure4_classification_data(
    report = classification_report,
    cv_method = "Train-Test-Split",
    task_labels = task_labels,
    task_order = task_order,
    scenario_labels = scenario_labels,
    scenario_order = scenario_order,
    simulated_datasets = simulated_datasets,
    excluded_datasets = excluded_datasets,
    average_client_name = average_client_name
  )

  if (nrow(loo_data) == 0) {
    stop("No Figure 4b MCC rows after filtering", call. = FALSE)
  }
  if (nrow(split_data) == 0) {
    stop("No Figure 4c MCC rows after filtering", call. = FALSE)
  }

  list(
    ari = ari_data,
    leave_one_cohort_out = loo_data,
    train_test_split = split_data
  )
}


observed_levels <- function(values, full_order) {
  full_order[full_order %in% as.character(stats::na.omit(values))]
}


figure4_panel_theme <- function(base_size = 8.5) {
  ggplot2::theme_bw(base_size = base_size) +
    ggplot2::theme(
      panel.grid.major.x = ggplot2::element_blank(),
      panel.grid.minor = ggplot2::element_blank(),
      panel.grid.major.y = ggplot2::element_line(color = "#D7D7D7", linewidth = 0.25),
      panel.border = ggplot2::element_rect(color = "#444444", fill = NA, linewidth = 0.28),
      axis.title.x = ggplot2::element_blank(),
      axis.text.x = ggplot2::element_text(color = "#222222", margin = ggplot2::margin(t = 3)),
      axis.text.y = ggplot2::element_text(color = "#222222"),
      axis.title.y = ggplot2::element_text(color = "#222222", margin = ggplot2::margin(r = 4)),
      axis.ticks.x = ggplot2::element_blank(),
      plot.margin = ggplot2::margin(4, 4, 4, 4),
      plot.title = ggplot2::element_text(face = "bold", size = 11, hjust = 0),
      plot.subtitle = ggplot2::element_text(size = 8.5, color = "#444444",
                                           margin = ggplot2::margin(b = 3)),
      plot.title.position = "plot",
      legend.position = "bottom",
      legend.title = ggplot2::element_blank(),
      legend.key.width = grid::unit(0.72, "cm"),
      legend.key.height = grid::unit(0.28, "cm"),
      legend.text = ggplot2::element_text(size = 8)
    )
}


plot_figure4_box_panel <- function(
  data,
  x_col,
  y_col,
  x_levels,
  y_label,
  panel_tag,
  y_limits,
  y_breaks,
  scenario_order,
  scenario_colors,
  point_size,
  scenario_col = "Scenario",
  annotations = NULL
) {
  box_cluster_width <- 0.68
  within_pair_gap <- 0.03
  before_after_gap <- 0.06
  point_jitter_width <- 0.03
  has_brackets <- !is.null(annotations) && nrow(annotations) > 0
  if (has_brackets) {
    y_limits[[2]] <- max(y_limits[[2]], figure4_bracket_top(annotations))
  }

  box_width <- (box_cluster_width - (2 * within_pair_gap + before_after_gap)) / length(scenario_order)
  scenario_centers <- c(
    0,
    box_width + within_pair_gap,
    2 * box_width + within_pair_gap + before_after_gap,
    3 * box_width + 2 * within_pair_gap + before_after_gap
  )
  scenario_offsets <- stats::setNames(
    scenario_centers - mean(range(scenario_centers)),
    scenario_order
  )
  x_axis_margin <- max(abs(scenario_offsets)) + box_width / 2 + 0.08

  plot_data <- data
  plot_data$Figure4XIndex <- match(as.character(plot_data[[x_col]]), x_levels)

  plot_data$Figure4Scenario <- factor(
    as.character(plot_data[[scenario_col]]),
    levels = scenario_order,
    ordered = TRUE
  )
  plot_data$Figure4XOffset <- unname(scenario_offsets[as.character(plot_data$Figure4Scenario)])

  plot_data$Figure4XPosition <- plot_data$Figure4XIndex + plot_data$Figure4XOffset
  plot_data$Figure4Group <- interaction(plot_data$Figure4XIndex, plot_data$Figure4Scenario, drop = TRUE)

  separator_positions <- if (length(x_levels) > 1) {
    seq(1.5, length(x_levels) - 0.5, by = 1)
  } else {
    numeric(0)
  }
  x_limits <- c(1 - x_axis_margin, length(x_levels) + x_axis_margin)

  plot <- ggplot2::ggplot(
    plot_data,
    ggplot2::aes(
      x = .data$Figure4XPosition,
      y = .data[[y_col]],
      fill = .data[[scenario_col]],
      color = .data[[scenario_col]],
      group = .data$Figure4Group
    )
  ) +
    ggplot2::geom_hline(yintercept = 0, color = "#666666", linewidth = 0.22) +
    ggplot2::geom_vline(
      xintercept = separator_positions,
      color = "#6F6F6F",
      linewidth = 0.22,
      alpha = 0.32
    ) +
    ggplot2::geom_boxplot(
      width = box_width,
      outlier.shape = NA,
      alpha = 0.72,
      linewidth = 0.28,
      color = "#333333",
      key_glyph = "rect"
    ) +
    ggplot2::geom_point(
      position = ggplot2::position_jitter(width = point_jitter_width, height = 0, seed = 17),
      shape = 21,
      size = point_size,
      alpha = 0.65,
      stroke = 0.14,
      color = "white",
      show.legend = FALSE
    ) +
    ggplot2::scale_x_continuous(
      breaks = seq_along(x_levels),
      labels = x_levels,
      limits = x_limits,
      expand = ggplot2::expansion(add = 0)
    ) +
    ggplot2::scale_y_continuous(breaks = y_breaks) +
    ggplot2::scale_fill_manual(
      values = scenario_colors,
      limits = scenario_order,
      drop = FALSE,
      guide = ggplot2::guide_legend(
        override.aes = list(alpha = 1, color = "#333333", linewidth = 0.28)
      )
    ) +
    ggplot2::scale_color_manual(values = scenario_colors, limits = scenario_order, guide = "none") +
    ggplot2::coord_cartesian(ylim = y_limits) +
    ggplot2::labs(y = y_label, title = panel_tag) +
    figure4_panel_theme()
  if (!has_brackets) return(plot)
  plot + figure4_bracket_layers(annotations, x_levels, scenario_offsets)
}


# Significance brackets sit above the score range [-1, 1]: one height per level
# (see figure4_contrasts()), with the label above the bracket.
figure4_bracket_base <- 1.08
figure4_bracket_step <- 0.11
figure4_bracket_tick <- 0.025


figure4_bracket_top <- function(annotations) {
  figure4_bracket_base + (max(annotations$level) - 1) * figure4_bracket_step + 0.1
}


# `annotations` has one row per bracket: x_level, group_a, group_b (scenarios), level, label.
figure4_bracket_layers <- function(annotations, x_levels, scenario_offsets) {
  x_index <- match(annotations$x_level, x_levels)
  if (anyNA(x_index)) {
    stop("Bracket x values outside the panel: ",
         paste(unique(annotations$x_level[is.na(x_index)]), collapse = ", "), call. = FALSE)
  }
  brackets <- data.frame(
    x_start = x_index + unname(scenario_offsets[annotations$group_a]),
    x_end = x_index + unname(scenario_offsets[annotations$group_b]),
    y = figure4_bracket_base + (annotations$level - 1) * figure4_bracket_step,
    label = annotations$label
  )
  ticks <- data.frame(x = c(brackets$x_start, brackets$x_end), y = rep(brackets$y, 2))
  list(
    ggplot2::geom_segment(
      data = brackets,
      ggplot2::aes(x = .data$x_start, xend = .data$x_end, y = .data$y, yend = .data$y),
      inherit.aes = FALSE, color = "#333333", linewidth = 0.25
    ),
    ggplot2::geom_segment(
      data = ticks,
      ggplot2::aes(x = .data$x, xend = .data$x, y = .data$y, yend = .data$y - figure4_bracket_tick),
      inherit.aes = FALSE, color = "#333333", linewidth = 0.25
    ),
    ggplot2::geom_text(
      data = brackets,
      ggplot2::aes(x = (.data$x_start + .data$x_end) / 2, y = .data$y + 0.012, label = .data$label),
      inherit.aes = FALSE, vjust = 0, size = 2.2, color = "#222222"
    )
  )
}


figure4_scenarios <- function() {
  colors <- c(
    "Central before BEC" = "#9E9E9E", "Federated before BEC" = "#D55E00",
    "Central after BEC" = "#0072B2", "Federated after BEC" = "#009E73"
  )
  list(order = names(colors), colors = colors)
}


# RF tasks as data_name|predicted_target, in the dataset order of Figure 4a.
classification_task_labels <- c(
  "E. coli|Pyr" = "E. coli\n(Pyr)",
  "Ovarian cancer|HGSC" = "Ovarian cancer\n(HGSC)",
  "ccRCC|Condition" = "ccRCC\n(condition)",
  "Quartet Multiomics|condition" = "Quartet multiomics\n(condition)"
)


# Maps learning_type|data_preprocessing_name to the four Figure 4 scenarios.
classification_scenario_labels <- function(corrected_name = "corrected") {
  keys <- paste(
    rep(c("centralized", "federated"), 2),
    rep(c("uncorrected", corrected_name), each = 2), sep = "|"
  )
  stats::setNames(figure4_scenarios()$order, keys)
}


export_classification_plots <- function(results_file, plots_dir) {
  require_figure4_packages()
  report <- utils::read.csv(results_file, stringsAsFactors = FALSE, check.names = FALSE)
  task_labels <- classification_task_labels
  required_columns <- c(
    "data_name", "data_preprocessing_name", "metric_name", "metric_value",
    "predicted_client_name", "cross_validation_method", "seed", "predicted_target",
    "learning_type"
  )
  assert_columns(report, required_columns, "RF metric report")
  # Confusion count rows (TP|<class>, ...) are recorded, not plotted
  report <- report[!grepl("^(TP|TN|FP|FN)\\|", report$metric_name), , drop = FALSE]
  report <- report[report$data_name %in% sub("\\|.*$", "", names(task_labels)), , drop = FALSE]
  if (!nrow(report)) stop("No canonical real-data RF tasks in the report", call. = FALSE)
  task_labels <- task_labels[sub("\\|.*$", "", names(task_labels)) %in% report$data_name]
  task_order <- unname(task_labels)
  # data_preprocessing_name of the correction arms, named by their plot folder
  arms <- c(label_aware = "label_aware", label_free = "label_free")
  cv_titles <- c(
    "Leave-One-Cohort-Out" = "RF leave-one-cohort-out",
    "Train-Test-Split" = "RF 70:30 train/test split"
  )
  metric_labels <- c(
    MCC = "MCC", weighted_F1_score = "Weighted F1 score", macro_F1_score = "Macro F1 score"
  )
  if (anyNA(report[required_columns]) ||
      any(!report$data_preprocessing_name %in% c("uncorrected", unname(arms))) ||
      any(!report$learning_type %in% c("centralized", "federated")) ||
      any(!report$metric_name %in% names(metric_labels)) ||
      any(!report$cross_validation_method %in% names(cv_titles))) {
    stop("Missing or unexpected RF values in the report", call. = FALSE)
  }
  report$seed <- suppressWarnings(as.numeric(report$seed))
  if (any(!is.finite(report$seed) | report$seed != floor(report$seed))) {
    stop("RF seeds must contain finite integers", call. = FALSE)
  }
  # Each evaluation has its own repetitions; evaluations not run yet are skipped.
  cv_titles <- cv_titles[names(cv_titles) %in% report$cross_validation_method]
  arms <- arms[arms %in% report$data_preprocessing_name]
  if (!length(arms)) stop("No corrected RF arm found in the report", call. = FALSE)
  style <- figure4_scenarios()
  panels <- list()
  for (arm in names(arms)) {
    arm_data <- report[report$data_preprocessing_name %in% c("uncorrected", arms[[arm]]),
                       , drop = FALSE]
    scenario_labels <- classification_scenario_labels(arms[[arm]])
    for (metric in names(metric_labels)) {
      for (cv in names(cv_titles)) {
        seeds <- sort(unique(report$seed[report$cross_validation_method == cv]))
        data <- prepare_figure4_classification_data(
          arm_data, cv, task_labels, task_order, scenario_labels, style$order,
          simulated_datasets = character(), excluded_datasets = character(),
          average_client_name = "All", metric_name = metric
        )
        if (any(table(data$Task, data$Scenario) == 0L)) {
          stop("Missing RF task/scenario results for ", arm, "/", metric, "/", cv,
               call. = FALSE)
        }
        # Every recorded test cohort must have the same seeds in all scenarios.
        for (task in task_order) {
          task_data <- data[data$Task == task, , drop = FALSE]
          expected <- expand.grid(
            Scenario = style$order, predicted_client_name = unique(task_data$predicted_client_name),
            seed = seeds, stringsAsFactors = FALSE
          )
          key_columns <- c("Scenario", "predicted_client_name", "seed")
          keys <- function(frame) do.call(paste, c(frame[key_columns], sep = "|"))
          if (!setequal(keys(task_data), keys(expected))) {
            stop("Incomplete RF cohort/seed coverage for ", arm, "/", metric, "/", cv,
                 "/", task, "; expected every recorded seed in every scenario", call. = FALSE)
          }
        }
        # The label-free F1 plots are the paper's Figures S16b-c and S17a-b.
        number <- if (arm == "label_free") {
          c("weighted_F1_score|Leave-One-Cohort-Out" = "S16b",
            "weighted_F1_score|Train-Test-Split" = "S16c",
            "macro_F1_score|Leave-One-Cohort-Out" = "S17a",
            "macro_F1_score|Train-Test-Split" = "S17b")[paste(metric, cv, sep = "|")]
        } else NA
        path <- if (is.na(number)) {
          file.path(plots_dir, arm, paste0(
            "classification_", tolower(metric), "_", tolower(cv), "_boxplot.png"
          ))
        } else file.path("figures", "suppl", paste0("Figure_", number, ".png"))
        panels[[path]] <- list(data = data, arm = arm, metric = metric, cv = cv)
      }
    }
  }
  # Validate every panel before replacing any existing plots.
  for (path in names(panels)) {
    item <- panels[[path]]
    metric_min <- min(vapply(
      Filter(function(panel) panel$metric == item$metric, panels),
      function(panel) min(panel$data$metric_value), numeric(1)
    ))
    y_min <- if (item$metric == "MCC") min(-0.25, floor(metric_min * 4) / 4) else -0.02
    y_breaks <- if (item$metric == "MCC") {
      sort(unique(c(-0.2, seq(0, 1, 0.25), if (y_min < -0.25) y_min)))
    } else seq(0, 1, 0.25)
    panel <- plot_figure4_box_panel(
      data = item$data, x_col = "Task", y_col = "metric_value", x_levels = task_order,
      y_label = metric_labels[[item$metric]],
      panel_tag = paste(correction_arm_titles[[item$arm]], cv_titles[[item$cv]], sep = " · "),
      y_limits = c(y_min, 1.05), y_breaks = y_breaks,
      scenario_order = style$order, scenario_colors = style$colors, point_size = 1.05
    ) + ggplot2::guides(fill = ggplot2::guide_legend(nrow = 2, byrow = TRUE))
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    ggplot2::ggsave(path, plot = panel, width = 7.5, height = 3.2,
                    units = "in", dpi = 600, bg = "white")
    message("Saved ", path, " (", nrow(item$data), " seed scores)")
  }
  invisible(names(panels))
}


plot_figure4_clustering_panel <- function(
  data, metric, dataset_levels, title, scenario_order, scenario_colors, point_size,
  annotations = NULL
) {
  plot_figure4_box_panel(
    data = data,
    x_col = "DatasetLabel",
    y_col = metric,
    x_levels = observed_levels(data$DatasetLabel, dataset_levels),
    y_label = metric,
    panel_tag = title,
    y_limits = c(min(-0.25, floor(min(data[[metric]]) * 4) / 4), 1.05),
    y_breaks = c(-0.2, 0, 0.25, 0.5, 0.75, 1),
    scenario_order = scenario_order,
    scenario_colors = scenario_colors,
    point_size = point_size,
    annotations = annotations
  )
}


make_figure4_plot <- function(
  figure4_data,
  dataset_labels,
  dataset_order,
  task_order,
  scenario_order,
  scenario_colors,
  point_size = 1.05,
  panel_heights = c(2.7, 2.7, 2.7, 0.55),
  panel_gap = grid::unit(0.18, "cm"),
  legend_gap = grid::unit(0.08, "cm"),
  clustering_feature_label = NULL,
  classification_feature_label = NULL,
  annotations = NULL,
  annotation_caption = NULL
) {
  # `annotations` optionally holds bracket tables per panel (ari, loo, split); the
  # caption goes below the last panel.
  loo_levels <- observed_levels(figure4_data$leave_one_cohort_out$Task, task_order)
  split_levels <- observed_levels(figure4_data$train_test_split$Task, task_order)

  panel_a <- plot_figure4_clustering_panel(
    data = figure4_data$ari,
    metric = "ARI",
    dataset_levels = unname(dataset_labels[dataset_order]),
    title = "a) k-means clustering",
    scenario_order = scenario_order,
    scenario_colors = scenario_colors,
    point_size = point_size,
    annotations = annotations$ari
  ) + ggplot2::labs(subtitle = clustering_feature_label)
  # Without leave-one-cohort-out results, panel b is left out
  has_loo <- nrow(figure4_data$leave_one_cohort_out) > 0
  panel_b <- if (has_loo) plot_figure4_box_panel(
    data = figure4_data$leave_one_cohort_out,
    x_col = "Task",
    y_col = "metric_value",
    x_levels = loo_levels,
    y_label = "MCC",
    panel_tag = "b) RF leave-one-cohort-out",
    y_limits = c(-0.25, 1.05),
    y_breaks = c(-0.2, 0, 0.25, 0.5, 0.75, 1),
    scenario_order = scenario_order,
    scenario_colors = scenario_colors,
    point_size = point_size,
    annotations = annotations$loo
  ) + ggplot2::labs(subtitle = classification_feature_label)
  panel_c <- plot_figure4_box_panel(
    data = figure4_data$train_test_split,
    x_col = "Task",
    y_col = "metric_value",
    x_levels = split_levels,
    y_label = "MCC",
    panel_tag = "c) RF 70:30 train-test split",
    y_limits = c(-0.25, 1.05),
    y_breaks = c(-0.2, 0, 0.25, 0.5, 0.75, 1),
    scenario_order = scenario_order,
    scenario_colors = scenario_colors,
    point_size = point_size,
    annotations = annotations$split
  ) + ggplot2::labs(subtitle = classification_feature_label, caption = annotation_caption)

  list(
    panels = Filter(Negate(is.null), list(panel_a, panel_b, panel_c)),
    panel_heights = if (has_loo) panel_heights else panel_heights[-2],
    panel_gap = panel_gap,
    legend_gap = legend_gap
  )
}


# Figures S6 and S7: the scores of Figure 4b (leave-one-cohort-out) or 4c (70:30)
# per test cohort, one panel per dataset in Figure 4 order; each box holds the
# seeds of one cohort and scenario. `annotations` optionally maps Task labels to
# bracket tables. The result is drawn with draw_figure4().
make_per_cohort_plot <- function(
  cohort_data,
  task_order,
  scenario_order,
  scenario_colors,
  point_size = 1.05,
  panel_height = 2.4,
  legend_height = 0.45,
  panel_gap = grid::unit(0.18, "cm"),
  legend_gap = grid::unit(0.08, "cm"),
  feature_label = NULL,
  annotations = NULL,
  annotation_caption = NULL
) {
  tasks <- observed_levels(cohort_data$Task, task_order)
  y_min <- min(-0.25, floor(min(cohort_data$metric_value) * 4) / 4)
  panels <- lapply(seq_along(tasks), function(i) {
    data <- cohort_data[as.character(cohort_data$Task) == tasks[[i]], , drop = FALSE]
    plot_figure4_box_panel(
      data = data,
      x_col = "predicted_client_name",
      y_col = "metric_value",
      x_levels = unique(as.character(data$predicted_client_name)),
      y_label = "MCC",
      panel_tag = paste0(letters[[i]], ") ", gsub("\n", " ", tasks[[i]], fixed = TRUE)),
      y_limits = c(y_min, 1.05),
      y_breaks = c(-0.2, 0, 0.25, 0.5, 0.75, 1),
      scenario_order = scenario_order,
      scenario_colors = scenario_colors,
      point_size = point_size,
      annotations = annotations[[tasks[[i]]]]
    )
  })
  panels[[1]] <- panels[[1]] + ggplot2::labs(subtitle = feature_label)
  panels[[length(panels)]] <- panels[[length(panels)]] +
    ggplot2::labs(caption = annotation_caption)

  list(
    panels = panels,
    panel_heights = c(rep(panel_height, length(panels)), legend_height),
    panel_gap = panel_gap,
    legend_gap = legend_gap
  )
}


draw_figure4 <- function(figure_plot) {
  grid::grid.newpage()
  panels <- figure_plot$panels
  # The height after the panel heights is the legend row.
  legend_height <- figure_plot$panel_heights[[length(panels) + 1]]
  panel_heights <- figure_plot$panel_heights[seq_along(panels)]
  legend <- extract_plot_legend(panels[[1]])
  has_legend <- legend_is_present(legend)

  panel_grobs <- lapply(panels, function(plot) {
    ggplot2::ggplotGrob(plot + ggplot2::theme(legend.position = "none"))
  })
  layout_heights <- interleave_null_units(panel_heights, figure_plot$panel_gap)
  if (has_legend) {
    layout_heights <- grid::unit.c(
      layout_heights,
      figure_plot$legend_gap,
      grid::unit(legend_height, "null")
    )
  }
  layout_rows <- length(panels) * 2 - 1 + ifelse(has_legend, 2, 0)
  layout <- grid::grid.layout(
    nrow = layout_rows,
    ncol = 1,
    heights = layout_heights
  )
  grid::pushViewport(grid::viewport(layout = layout))
  for (i in seq_along(panel_grobs)) {
    grid::pushViewport(grid::viewport(layout.pos.row = i * 2 - 1, layout.pos.col = 1))
    grid::grid.draw(panel_grobs[[i]])
    grid::popViewport()
  }
  if (has_legend) {
    grid::pushViewport(grid::viewport(layout.pos.row = layout_rows, layout.pos.col = 1))
    grid::grid.draw(legend)
    grid::popViewport()
  }
  grid::popViewport()
  invisible(figure_plot)
}


# Performance figures from the *_performance_clients.csv tables written by
# generate_fedrbe_corrected_datasets.py (one row per participant and run).

performance_client_columns <- c(
  "dataset", "arm", "client", "coordinator", "smpc", "run_duration", "client_compute",
  "aggregation", "waiting", "n_samples", "n_features", "app_peak_rss_bytes",
  "container_mem_peak_bytes"
)

performance_dataset_order <- c(
  "Simulated Balanced", "Simulated Mildly Imbalanced", "Simulated Strongly Imbalanced",
  "E. coli", "Ovarian cancer", "ccRCC proteomics",
  "Quartet Transcriptomics", "Quartet Proteomics", "Quartet Metabolomics"
)

performance_smpc_colors <- c("Without SMPC" = "#0072B2", "With SMPC" = "#D55E00")

performance_coordinator_colors <- c(
  "Coordinator: client computation" = "#009E73",
  "Coordinator: aggregation" = "#E69F00",
  "Coordinator: waiting & communication" = "#9E9E9E"
)

performance_entries <- c(
  "Total\nruntime", "Client\ncomputation", "Waiting &\ncomm.", "Coordi-\nnator"
)

performance_runtime_caption <- paste(
  "Waiting & comm.: all time a participant does not compute (runtime - client",
  "computation - aggregation),\nincluding data transfer,",
  "waiting for other clients' computation and for the aggregation.\nComputation includes",
  "serializing the sent data. Boxes: all participants incl. the coordinator, label-aware and",
  "no-label runs pooled.\nCoordinator: stacked medians of its runs, points are its runtimes."
)

performance_memory_caption <- paste(
  "Circles: clients, triangles: coordinator (client and aggregator).",
  "\nApp process peak: peak resident memory of the app's Python process during the protocol run.",
  "\nContainer peak: cgroup memory.peak of the app container, incl. file cache, nginx and",
  "supervisord."
)


# Reads and combines all *_performance_clients.csv tables below data_dir.
read_performance_clients <- function(data_dir) {
  paths <- list.files(data_dir, pattern = "_performance_clients\\.csv$",
                      recursive = TRUE, full.names = TRUE)
  if (length(paths) == 0) {
    stop("No *_performance_clients.csv found below ", data_dir, call. = FALSE)
  }
  tables <- lapply(paths, function(path) {
    table <- utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
    assert_columns(table, performance_client_columns, path)
    table[, performance_client_columns]
  })
  do.call(rbind, tables)
}


# Orders the datasets: known datasets first, others alphabetically after them.
performance_dataset_levels <- function(datasets) {
  datasets <- unique(as.character(datasets))
  c(performance_dataset_order[performance_dataset_order %in% datasets],
    sort(setdiff(datasets, performance_dataset_order)))
}


# Adds the plot labels SMPC ("With SMPC"/"Without SMPC") and Role
# ("Coordinator"/"Client") to a performance clients table and shortens the
# Quartet dataset names ("Quartet Multiomics X" to "Quartet X") to fit the
# panel titles.
prepare_performance_clients <- function(clients) {
  assert_columns(clients, performance_client_columns, "performance clients table")
  clients$dataset <- sub("^Quartet Multiomics ", "Quartet ", clients$dataset)
  clients$coordinator <- as.logical(clients$coordinator)
  clients$SMPC <- ifelse(as.logical(clients$smpc), "With SMPC", "Without SMPC")
  clients$Role <- ifelse(clients$coordinator, "Coordinator", "Client")
  clients
}


# Medians of the coordinator's parts per dataset and SMPC setting, stacked up to
# the median runtime. Expects a table of prepare_performance_clients and returns
# one row per stacked part with ymin/ymax.
performance_coordinator_stack <- function(clients) {
  coordinators <- clients[clients$coordinator, , drop = FALSE]
  groups <- split(coordinators, list(coordinators$dataset, coordinators$SMPC), drop = TRUE)
  stacks <- lapply(groups, function(group) {
    parts <- c(
      stats::median(group$client_compute),
      stats::median(group$aggregation)
    )
    total <- stats::median(group$run_duration)
    remainder <- total - sum(parts)
    if (remainder < 0) {
      warning("Median coordinator parts exceed the median runtime for ", group$dataset[1],
              " (", group$SMPC[1], "), the waiting part is set to 0", call. = FALSE)
      remainder <- 0
    }
    heights <- c(parts, remainder)
    data.frame(
      dataset = group$dataset[1],
      SMPC = group$SMPC[1],
      Part = names(performance_coordinator_colors),
      ymin = cumsum(heights) - heights,
      ymax = cumsum(heights),
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, stacks)
}


# Runtime figure: per dataset boxes of the participants' total runtime, client
# computation and waiting time, and the coordinator's stacked runtime parts.
plot_performance_runtime <- function(clients) {
  clients <- prepare_performance_clients(clients)
  dataset_levels <- performance_dataset_levels(clients$dataset)
  as_dataset_factor <- function(table) {
    table$dataset <- factor(table$dataset, levels = dataset_levels)
    table
  }

  bar_width <- 0.32
  smpc_offsets <- c("Without SMPC" = -0.18, "With SMPC" = 0.18)

  boxes <- do.call(rbind, lapply(seq_len(3), function(entry) {
    column <- c("run_duration", "client_compute", "waiting")[entry]
    data.frame(dataset = clients$dataset, SMPC = clients$SMPC, Entry = entry,
               Time = clients[[column]], stringsAsFactors = FALSE)
  }))
  boxes$X <- boxes$Entry + unname(smpc_offsets[boxes$SMPC])
  boxes$Group <- interaction(boxes$dataset, boxes$Entry, boxes$SMPC, drop = TRUE)
  boxes <- as_dataset_factor(boxes)

  stack <- performance_coordinator_stack(clients)
  stack$X <- 4 + unname(smpc_offsets[stack$SMPC])
  stack <- as_dataset_factor(stack)
  coordinator_points <- clients[clients$coordinator, c("dataset", "SMPC", "run_duration")]
  coordinator_points$X <- 4 + unname(smpc_offsets[coordinator_points$SMPC])
  coordinator_points <- as_dataset_factor(coordinator_points)

  fill_colors <- c(performance_smpc_colors, performance_coordinator_colors)

  ggplot2::ggplot() +
    ggplot2::geom_vline(xintercept = 3.5, color = "#6F6F6F", linewidth = 0.22, alpha = 0.32) +
    ggplot2::geom_boxplot(
      data = boxes,
      ggplot2::aes(x = .data$X, y = .data$Time, fill = .data$SMPC, group = .data$Group),
      width = bar_width, outlier.shape = NA, alpha = 0.72, linewidth = 0.28,
      color = "#333333", key_glyph = "rect"
    ) +
    ggplot2::geom_point(
      data = boxes,
      ggplot2::aes(x = .data$X, y = .data$Time, fill = .data$SMPC),
      position = ggplot2::position_jitter(width = 0.03, height = 0, seed = 17),
      shape = 21, size = 1.05, alpha = 0.65, stroke = 0.14, color = "white",
      show.legend = FALSE
    ) +
    ggplot2::geom_rect(
      data = stack,
      ggplot2::aes(xmin = .data$X - bar_width / 2, xmax = .data$X + bar_width / 2,
                   ymin = .data$ymin, ymax = .data$ymax,
                   fill = .data$Part, color = .data$SMPC),
      alpha = 0.85, linewidth = 0.35
    ) +
    ggplot2::geom_point(
      data = coordinator_points,
      ggplot2::aes(x = .data$X, y = .data$run_duration, fill = .data$SMPC),
      shape = 21, size = 1.05, alpha = 0.65, stroke = 0.14, color = "white",
      show.legend = FALSE
    ) +
    ggplot2::facet_wrap(~dataset, scales = "free_y", ncol = 3) +
    ggplot2::scale_x_continuous(
      breaks = seq_along(performance_entries), labels = performance_entries,
      limits = c(0.5, 4.5), expand = ggplot2::expansion(add = 0)
    ) +
    ggplot2::scale_y_continuous(limits = c(0, NA),
                                expand = ggplot2::expansion(mult = c(0, 0.05))) +
    ggplot2::scale_fill_manual(
      values = fill_colors, limits = names(fill_colors),
      guide = ggplot2::guide_legend(
        nrow = 2, override.aes = list(alpha = 1, color = "#333333", linewidth = 0.28)
      )
    ) +
    ggplot2::scale_color_manual(values = performance_smpc_colors, guide = "none") +
    ggplot2::labs(y = "Time (s)", caption = performance_runtime_caption) +
    figure4_panel_theme() +
    ggplot2::theme(
      strip.background = ggplot2::element_rect(fill = "#F2F2F2", color = "#444444",
                                               linewidth = 0.28),
      strip.text = ggplot2::element_text(face = "bold", size = 8.5),
      axis.text.x = ggplot2::element_text(color = "#222222", size = 6.5, lineheight = 0.9,
                                          margin = ggplot2::margin(t = 3)),
      plot.caption = ggplot2::element_text(size = 7, color = "#444444", hjust = 0),
      plot.caption.position = "plot"
    )
}


# Memory figure: peak memory against the size of a participant's data, two
# points (container and app process peak) per participant and run.
plot_performance_memory <- function(clients) {
  clients <- prepare_performance_clients(clients)
  metric_columns <- c(
    "App process peak" = "app_peak_rss_bytes",
    "Container peak" = "container_mem_peak_bytes"
  )
  memory <- do.call(rbind, lapply(names(metric_columns), function(metric) {
    data.frame(DataSize = clients$n_samples * clients$n_features,
               Point = paste0(metric, ", ", tolower(clients$Role)),
               MB = clients[[metric_columns[[metric]]]] / 1e6,
               stringsAsFactors = FALSE)
  }))
  missing <- is.na(memory$MB)
  if (any(missing)) {
    message("Skipping ", sum(missing), " memory values that were not recorded")
    memory <- memory[!missing, , drop = FALSE]
  }
  # One legend key per metric and role: colour shows the metric, shape the role.
  point_fills <- c(
    "App process peak, client" = "#D55E00", "App process peak, coordinator" = "#D55E00",
    "Container peak, client" = "#0072B2", "Container peak, coordinator" = "#0072B2"
  )
  point_shapes <- stats::setNames(c(21, 24, 21, 24), names(point_fills))

  ggplot2::ggplot(
    memory,
    ggplot2::aes(x = .data$DataSize, y = .data$MB, fill = .data$Point, shape = .data$Point)
  ) +
    ggplot2::geom_point(size = 1.8, alpha = 0.8, stroke = 0.2, color = "white") +
    ggplot2::scale_x_log10(labels = scales::label_number(scale_cut = scales::cut_short_scale())) +
    ggplot2::scale_y_continuous(limits = c(0, NA), breaks = scales::breaks_width(100),
                                labels = scales::label_number(big.mark = ","),
                                expand = ggplot2::expansion(mult = c(0, 0.05))) +
    ggplot2::scale_fill_manual(values = point_fills, limits = names(point_fills), name = NULL) +
    ggplot2::scale_shape_manual(values = point_shapes, limits = names(point_fills), name = NULL) +
    ggplot2::guides(fill = ggplot2::guide_legend(nrow = 2, byrow = TRUE,
                                                 override.aes = list(size = 2.4))) +
    ggplot2::labs(x = "Data size of the participant (samples x features)",
                  y = "Peak memory (MB)", caption = performance_memory_caption) +
    figure4_panel_theme() +
    ggplot2::theme(
      axis.title.x = ggplot2::element_text(color = "#222222", margin = ggplot2::margin(t = 4)),
      panel.grid.major.x = ggplot2::element_line(color = "#D7D7D7", linewidth = 0.25),
      plot.caption = ggplot2::element_text(size = 7, color = "#444444", hjust = 0),
      plot.caption.position = "plot"
    )
}
