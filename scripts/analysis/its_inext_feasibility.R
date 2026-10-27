#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(iNEXT)
  library(readr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("Usage: its_inext_feasibility.R ITS_OTU_table ITS_feature_metadata AMF_OTU_table OUTPUT_CSV")
}

its_path <- args[[1]]
metadata_path <- args[[2]]
amf_path <- args[[3]]
output_path <- args[[4]]
groups <- c("ectomycorrhizal", "plant_pathogen", "soil_saprotroph")
targets <- c(0.80, 0.90, 0.95)

clean_labels <- function(x) {
  x <- trimws(as.character(x))
  x <- gsub("\\.", "", x)
  sub("[cC]$", "", x)
}

its <- read_tsv(its_path, show_col_types = FALSE)
sample_ids <- its[[1]]
counts <- as.matrix(its[, -1])
storage.mode(counts) <- "numeric"
counts[is.na(counts) | counts < 0] <- 0
counts <- round(counts)
colnames(counts) <- clean_labels(names(its)[-1])

feature_meta <- read_tsv(metadata_path, show_col_types = FALSE)
feature_meta$SH <- clean_labels(feature_meta$SH)
rows <- list()
row_id <- 1
tables <- list()
tables[["ITS"]] <- list(counts = counts, sample_ids = sample_ids, groups = groups, feature_meta = feature_meta)
amf <- read_tsv(amf_path, show_col_types = FALSE)
amf_counts <- as.matrix(amf[, -1])
storage.mode(amf_counts) <- "numeric"
amf_counts[is.na(amf_counts) | amf_counts < 0] <- 0
amf_counts <- round(amf_counts)
tables[["AMF"]] <- list(counts = amf_counts, sample_ids = amf[[1]], groups = "AMF", feature_meta = NULL)
for (dataset in names(tables)) {
  input <- tables[[dataset]]
  for (group in input$groups) {
  if (dataset == "ITS") {
  features <- intersect(feature_meta$SH[feature_meta$primary_lifestyle == group], colnames(counts))
  group_counts <- input$counts[, features, drop = FALSE]
  } else {
    group_counts <- input$counts
  }
  for (sample_index in seq_len(nrow(group_counts))) {
    abundance <- group_counts[sample_index, ]
    abundance <- abundance[abundance > 0]
    reads <- sum(abundance)
    richness <- length(abundance)
    if (reads == 0 || richness == 0) {
      for (target in targets) {
        rows[[row_id]] <- data.frame(
          dataset = dataset, sample_id = input$sample_ids[[sample_index]], group = group, target_coverage = target,
          reads = reads, richness = richness, observed_coverage = NA_real_,
          estimate_available = FALSE, target_requires_extrapolation = NA,
          target_sample_size = NA_real_, target_to_reference_size_ratio = NA_real_,
          within_two_x_reference_size = NA, stringsAsFactors = FALSE
        )
        row_id <- row_id + 1
      }
      next
    }
    info <- tryCatch(iNEXT::DataInfo(abundance, datatype = "abundance"), error = function(e) NULL)
    observed_coverage <- if (is.null(info)) NA_real_ else as.numeric(info$SC[[1]])
    for (target in targets) {
      estimate <- tryCatch(
        iNEXT::estimateD(abundance, q = c(0, 1), datatype = "abundance", base = "coverage", level = target),
        error = function(e) NULL
      )
      estimate_available <- !is.null(estimate) && nrow(estimate) > 0 && all(is.finite(estimate$qD))
      target_m <- if (estimate_available) as.numeric(estimate$m[[1]]) else NA_real_
      rows[[row_id]] <- data.frame(
        dataset = dataset, sample_id = input$sample_ids[[sample_index]], group = group, target_coverage = target,
        reads = reads, richness = richness, observed_coverage = observed_coverage,
        estimate_available = estimate_available,
        target_requires_extrapolation = ifelse(is.na(observed_coverage), NA, target > observed_coverage),
        target_sample_size = target_m,
        target_to_reference_size_ratio = ifelse(reads > 0, target_m / reads, NA_real_),
        within_two_x_reference_size = ifelse(is.na(target_m), NA, target_m <= 2 * reads), stringsAsFactors = FALSE
      )
      row_id <- row_id + 1
    }
  }
}
}
write_csv(do.call(rbind, rows), output_path)
