#!/usr/bin/env Rscript
# Variance partitioning of the three-client datasets before and after correction
# (Figure S9); see README.md, "Variance partitioning".

script <- if (sys.nframe() == 0L) {
  sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
} else sys.frame(1)$ofile
# The datasets and corrections of the recovery study, used unchanged.
study <- new.env()
source(file.path(dirname(normalizePath(script)), "robustness_simulation.R"), local = study)

vp_states <- c("uncorrected", "no_label", "label_aware", "truth")
vp_arms <- c(no_label = "without_condition", label_aware = "with_condition")

# Common features and observed cells of both arms' native inputs, applied after the
# corrections so that neither fit population changes. `native` has elements no_label and
# label_aware, each with the filtered `input` and its `corrected` matrix.
matched_states <- function(native, truth) {
  features <- intersect(rownames(truth),
                        intersect(rownames(native$no_label$input),
                                  rownames(native$label_aware$input)))
  observed <- !is.na(native$no_label$input[features, colnames(truth), drop = FALSE]) &
    !is.na(native$label_aware$input[features, colnames(truth), drop = FALSE])
  mask <- function(x) {
    x <- x[features, colnames(truth), drop = FALSE]
    x[!observed] <- NA_real_
    x
  }
  list(uncorrected = mask(native$no_label$input),
       no_label = mask(native$no_label$corrected),
       label_aware = mask(native$label_aware$corrected),
       truth = mask(truth))
}

# Fractions of each feature's variance explained by lab and condition, and the residual
# fraction: ~ lab + condition by least squares on the feature's observed samples, as
# variancePartition fits fixed effects (the real-data Figure 3 model). calcVarPart() gives
# the variance of each term's fitted contribution and the residual variance as fractions
# of their sum; it rejects designs that are not of full rank or are nearly collinear.
fit_fractions <- function(x, meta) {
  data <- data.frame(lab = factor(meta$lab), condition = factor(meta$condition))
  t(apply(x, 1, function(y) {
    model <- stats::lm(y ~ lab + condition, droplevels(cbind(data, y)[!is.na(y), ]))
    variancePartition::calcVarPart(model)[c("lab", "condition", "Residuals")]
  }))
}

# A run's file marks it complete, so files are published only when fully written.
write_table <- function(table, path) {
  connection <- gzfile(paste0(path, ".partial"), "w")
  write.table(table, connection, sep = "\t", row.names = FALSE, quote = FALSE)
  close(connection)
  if (!file.rename(paste0(path, ".partial"), path)) stop("Could not publish ", path)
}

main <- function(args = commandArgs(trailingOnly = TRUE)) {
  # parse_options() would default to the saved recovery results.
  if (!"--out" %in% args) stop("Supply --out DIR")
  opts <- study$parse_options(args)
  dir.create(file.path(opts$out, "runs"), recursive = TRUE, showWarnings = FALSE)
  path <- function(scenario, run) {
    file.path(opts$out, "runs", sprintf("%s_run%03d.tsv.gz", scenario, run))
  }
  for (mode in names(study$derived)) {
    for (run in opts$runs) {
      todo <- intersect(study$derived[[mode]], opts$scenarios)
      todo <- todo[!file.exists(path(todo, run))]
      if (!length(todo)) next
      base <- study$simulate_base(mode, run)
      for (scenario in todo) {
        started <- Sys.time()
        d <- switch(scenario, intensity_lower = study$add_intensity_offset(base, 0.5),
                    intensity_dependent = study$add_intensity_offset(base), base)
        native <- lapply(vp_arms, function(arm) study$correct_both(d$observed, d$meta, arm))
        states <- matched_states(native, d$truth)
        # The figure shows the A and B features.
        role <- d$role[match(rownames(states$truth), rownames(d$truth))]
        signal <- role %in% c("A_DE", "B_DE")
        meta <- d$meta[colnames(states$truth), ]
        write_table(do.call(rbind, lapply(vp_states, function(state) {
          fractions <- signif(fit_fractions(states[[state]][signal, , drop = FALSE], meta), 7)
          data.frame(scenario, run, state, fractions[, c("lab", "condition"), drop = FALSE],
                     row.names = NULL)
        })), path(scenario, run))
        cat(sprintf("%s run %d: %.1f s\n", scenario, run,
                    as.numeric(difftime(Sys.time(), started, units = "secs"))))
      }
    }
  }
  runs <- path(rep(opts$scenarios, each = length(opts$runs)), opts$runs)
  write_table(do.call(rbind, lapply(runs, read.delim)),
              file.path(opts$out, "variance_fractions.tsv.gz"))
}

if (sys.nframe() == 0L) main()
