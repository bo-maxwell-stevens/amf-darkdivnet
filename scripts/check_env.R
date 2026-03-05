#!/usr/bin/env Rscript

required_pkgs <- c(
  "readr",
  "dplyr",
  "purrr",
  "tidyr",
  "stringr",
  "iNEXT",
  "rlang",
  "tibble"
)

cat(sprintf("R: %s\n", R.version.string))

missing <- c()
for (pkg in required_pkgs) {
  ok <- suppressWarnings(require(pkg, character.only = TRUE, quietly = TRUE, warn.conflicts = FALSE))
  if (!ok) {
    missing <- c(missing, pkg)
  } else {
    version <- as.character(utils::packageVersion(pkg))
    cat(sprintf("%s: %s\n", pkg, version))
  }
}

if (length(missing) > 0) {
  cat("\nMissing R packages:\n")
  for (pkg in missing) {
    cat(sprintf("- %s\n", pkg))
  }
  quit(status = 1)
}

cat("\nR environment check passed.\n")
