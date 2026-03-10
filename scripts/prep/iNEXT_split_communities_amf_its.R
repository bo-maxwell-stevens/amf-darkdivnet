#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(purrr)
  library(stringr)
  library(iNEXT)
  library(rlang)
  library(tibble)
})

WORKDIR <- normalizePath(file.path(getwd()), winslash = "/", mustWork = TRUE)
AMF_OTU_FP <- file.path(WORKDIR, "AMF_OTU_table_final.tsv")
ITS_OTU_FP <- file.path(WORKDIR, "ITS_OTU_table_final.tsv")
ITS_META_FP <- file.path(WORKDIR, "ITS_feature_metadata.tsv")
OUT_DIR <- file.path(WORKDIR, "data", "derived", "iNEXT")
OUT_FILE <- file.path(OUT_DIR, "inext_amf_its_q1_coverage.csv")

dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

MIN_READS <- 100
DROP_SINGLETON_ONLY <- TRUE
Q_VAL <- 1

clean_labels <- function(x) {
  x <- as.character(x)
  x <- trimws(x)
  x <- gsub("\\.", "", x)
  x <- sub("[cC]$", "", x)
  x
}

make_safe_ids <- function(v) {
  ids <- clean_labels(v)
  ids[is.na(ids)] <- ""
  empty_idx <- which(ids == "")
  if (length(empty_idx)) ids[empty_idx] <- paste0("UNK_", empty_idx)
  make.unique(ids, sep = "_")
}

to_numeric_matrix <- function(df) {
  df[] <- lapply(df, function(col) suppressWarnings(as.numeric(col)))
  df[is.na(df)] <- 0
  as.data.frame(df, check.names = FALSE)
}

features_x_samples <- function(df) {
  rownames(df) <- make_safe_ids(rownames(df))
  colnames(df) <- make_safe_ids(colnames(df))
  X <- to_numeric_matrix(df)
  X <- X[rowSums(X) > 0, , drop = FALSE]
  X <- X[, colSums(X) > 0, drop = FALSE]
  X <- round(X)
  X[X < 0] <- 0
  X
}

assemblages_from_matrix <- function(X, keep_cols = NULL) {
  if (!is.null(keep_cols)) X <- X[, keep_cols, drop = FALSE]
  if (nrow(X) == 0 || ncol(X) == 0) return(list())
  lapply(seq_len(ncol(X)), function(j) {
    v <- as.numeric(X[, j])
    v <- v[v > 0]
    if (!length(v)) v <- numeric(0)
    v
  }) |> set_names(colnames(X))
}

choose_target_coverage <- function(dinfo) {
  if (is.null(dinfo) || !"SC" %in% names(dinfo)) return(0.80)
  sc <- suppressWarnings(as.numeric(dinfo$SC))
  sc <- sc[is.finite(sc)]
  if (!length(sc)) return(0.80)
  pmin(0.95, pmax(0.50, min(sc)))
}

estimate_at_coverage_q1 <- function(assemblages, coverage_level) {
  if (!length(assemblages) || !is.finite(coverage_level)) {
    return(tibble(
      SampleID = character(),
      Coverage = numeric(),
      Diversity_hat = numeric(),
      s.e = numeric(),
      LCL = numeric(),
      UCL = numeric()
    ))
  }

  est <- iNEXT::estimateD(
    assemblages,
    q = Q_VAL,
    datatype = "abundance",
    base = "coverage",
    level = coverage_level
  )

  nm <- names(est)
  div_col <- if ("qD" %in% nm) "qD" else if ("Diversity" %in% nm) "Diversity" else stop("No diversity column")
  lev_col <- if ("Level" %in% nm) "Level" else if ("SC" %in% nm) "SC" else stop("No coverage column")

  tibble(
    SampleID = est$Assemblage,
    Coverage = est[[lev_col]],
    Diversity_hat = est[[div_col]],
    s.e = est[["s.e"]] %||% NA_real_,
    LCL = est[["LCL"]] %||% NA_real_,
    UCL = est[["UCL"]] %||% NA_real_
  )
}

process_group_matrix <- function(raw_sxf, dataset, group_type, group_name, source_name) {
  raw_fxs <- as.data.frame(t(raw_sxf), check.names = FALSE)
  X <- features_x_samples(raw_fxs)
  if (nrow(X) == 0 || ncol(X) == 0) return(tibble())

  samples0 <- colnames(X)
  reads <- colSums(X)
  obs_rich <- colSums(X > 0)

  sample_stats <- tibble(
    SampleID = samples0,
    Reads = as.integer(reads),
    Richness_obs = as.integer(obs_rich)
  )

  drop_depth <- sample_stats %>% filter(Reads < MIN_READS) %>% pull(SampleID)
  keep_after_depth <- setdiff(samples0, drop_depth)
  sample_stats2 <- sample_stats %>% filter(SampleID %in% keep_after_depth)
  drop_singletons <- if (DROP_SINGLETON_ONLY) {
    sample_stats2 %>% filter(Richness_obs <= 1) %>% pull(SampleID)
  } else {
    character(0)
  }

  keep_final <- setdiff(keep_after_depth, drop_singletons)
  assm <- assemblages_from_matrix(X, keep_cols = keep_final)
  if (!length(assm)) return(tibble())

  dinfo <- iNEXT::DataInfo(assm, datatype = "abundance")
  target_cov <- choose_target_coverage(dinfo)
  est <- estimate_at_coverage_q1(assm, target_cov)

  est %>%
    left_join(sample_stats, by = "SampleID") %>%
    mutate(
      Dataset = dataset,
      GroupType = group_type,
      GroupName = group_name,
      q = Q_VAL,
      TargetCoverage = target_cov,
      SourceFile = source_name
    ) %>%
    select(
      Dataset, GroupType, GroupName, SampleID,
      q, TargetCoverage, Coverage,
      Diversity_hat, s.e, LCL, UCL,
      Reads, Richness_obs, SourceFile
    )
}

if (!file.exists(AMF_OTU_FP)) stop("Missing AMF table: ", AMF_OTU_FP)
if (!file.exists(ITS_OTU_FP)) stop("Missing ITS table: ", ITS_OTU_FP)
if (!file.exists(ITS_META_FP)) stop("Missing ITS metadata: ", ITS_META_FP)

message("Processing AMF and ITS iNEXT (q=1)")

amf_df <- read_tsv(AMF_OTU_FP, show_col_types = FALSE, progress = FALSE, name_repair = "minimal")
amf_ids <- amf_df[[1]]
amf_mat <- as.data.frame(amf_df[, -1, drop = FALSE], check.names = FALSE)
rownames(amf_mat) <- make_safe_ids(amf_ids)
colnames(amf_mat) <- make_safe_ids(colnames(amf_mat))

res_amf <- process_group_matrix(
  raw_sxf = amf_mat,
  dataset = "AMF",
  group_type = "Community",
  group_name = "AMF",
  source_name = basename(AMF_OTU_FP)
)

its_df <- read_tsv(ITS_OTU_FP, show_col_types = FALSE, progress = FALSE, name_repair = "minimal")
its_ids <- its_df[[1]]
its_mat <- as.data.frame(its_df[, -1, drop = FALSE], check.names = FALSE)
rownames(its_mat) <- make_safe_ids(its_ids)
colnames(its_mat) <- make_safe_ids(colnames(its_mat))

its_meta <- read_tsv(
  ITS_META_FP,
  col_types = cols_only(
    SH = col_character(),
    primary_lifestyle = col_character()
  ),
  show_col_types = FALSE,
  progress = FALSE
)
if (!all(c("SH", "primary_lifestyle") %in% colnames(its_meta))) {
  stop("ITS metadata must contain SH and primary_lifestyle columns")
}

its_meta <- its_meta %>%
  mutate(
    SH = make_safe_ids(SH),
    primary_lifestyle = as.character(primary_lifestyle)
  )

target_groups <- c(
  "animal_parasite",
  "arbuscular_mycorrhizal",
  "dung_saprotroph",
  "ectomycorrhizal",
  "foliar_endophyte",
  "lichen_parasite",
  "lichenized",
  "litter_saprotroph",
  "mycoparasite",
  "nectar/tap_saprotroph",
  "plant_pathogen",
  "pollen_saprotroph",
  "root_endophyte",
  "soil_saprotroph",
  "sooty_mold",
  "wood_saprotroph"
)

res_its <- map_dfr(target_groups, function(group_name) {
  group_features <- its_meta %>%
    filter(primary_lifestyle == group_name) %>%
    pull(SH)
  group_features <- intersect(group_features, colnames(its_mat))
  if (!length(group_features)) return(tibble())

  group_mat <- its_mat[, group_features, drop = FALSE]
  process_group_matrix(
    raw_sxf = group_mat,
    dataset = "ITS",
    group_type = "FunctionalGroup",
    group_name = gsub("/", "_", group_name),
    source_name = basename(ITS_OTU_FP)
  )
})

results <- bind_rows(res_its, res_amf)
write_csv(results, OUT_FILE)

message("Wrote: ", OUT_FILE)
message("Rows: ", nrow(results))
