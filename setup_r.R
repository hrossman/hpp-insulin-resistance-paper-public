# Run with Rscript --vanilla setup_r.R [--install].
# The demonstration itself never installs packages or calls the network.
required <- c(iglu = "4.2.2", rGV = "0.0.6")
matches <- function(pkg) {
    requireNamespace(pkg, quietly = TRUE) &&
        as.character(packageVersion(pkg)) == required[[pkg]]
}
need <- names(required)[!vapply(names(required), matches, logical(1))]
if (length(need) && "--install" %in% commandArgs(trailingOnly = TRUE)) {
    lib <- strsplit(Sys.getenv("R_LIBS_USER"), .Platform$path.sep, fixed = TRUE)[[1]][1]
    if (is.na(lib) || !nzchar(lib)) stop("Set R_LIBS_USER to a writable directory outside Git.")
    lib <- normalizePath(path.expand(lib), mustWork = FALSE)
    if (startsWith(paste0(lib, "/"), paste0(normalizePath(getwd()), "/"))) {
        stop("Choose an R library outside this repository.")
    }
    dir.create(lib, recursive = TRUE, showWarnings = FALSE)
    .libPaths(c(lib, .libPaths()))
    options(repos = c(CRAN = "https://cloud.r-project.org"))
    current <- available.packages()
    for (pkg in need) {
        if (pkg %in% rownames(current) && current[pkg, "Version"] == required[[pkg]]) {
            install.packages(pkg, lib = lib)
        } else {
            if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", lib = lib)
            remotes::install_version(pkg, version = required[[pkg]], lib = lib,
                                     dependencies = NA, upgrade = "never")
        }
    }
    message("Run this check again in a new R session to verify the installation.")
} else if (length(need)) {
    stop("Missing or different package versions. Use Rscript --vanilla setup_r.R --install in a dedicated R environment.")
} else {
    print(c(R = as.character(getRversion()), required))
}
