# Compute the four R metrics on the exact UTC grids used by Python.
# Both files live in the caller's fresh synthetic working directory.
args <- commandArgs(trailingOnly = TRUE)
required <- c(iglu = "4.2.2", rGV = "0.0.6")
for (pkg in names(required)) {
    if (!requireNamespace(pkg, quietly = TRUE) ||
        as.character(packageVersion(pkg)) != required[[pkg]]) {
        stop(sprintf("Need %s %s. See README for package setup.", pkg, required[[pkg]]))
    }
}
versions <- c(R = as.character(getRversion()), required)
if (identical(args, "--check")) {
    cat(paste(names(versions), versions, sep = "=", collapse = " "), "\n")
    quit()
}
stopifnot(length(args) == 3L)
d <- read.csv(args[1], stringsAsFactors = FALSE)
stopifnot(all(startsWith(d$id, "SYNTHETIC_")), all(is.na(d$gl) | (d$gl >= 40 & d$gl <= 300)))
d$time <- as.POSIXct(d$time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
stopifnot(!anyNA(d$time))

# Compute rGV MAGE within uninterrupted segments of at least 10 samples.
segment_mage <- function(x) {
    runs <- rle(is.finite(x))
    ends <- cumsum(runs$lengths)
    starts <- ends - runs$lengths + 1
    keep <- which(runs$values & runs$lengths >= 10)
    values <- vapply(keep, function(j) {
        v <- x[starts[j]:ends[j]]
        as.numeric(rGV::mage(v, seq(0, by = 15, length.out = length(v))))[1]
    }, numeric(1))
    valid <- is.finite(values)
    if (!any(valid)) stop("No finite rGV MAGE segments")
    weighted.mean(values[valid], runs$lengths[keep][valid])
}

compute <- function(index) {
    x <- d[index, ]
    gap <- if (x$variant[1] == "gap15") 15 else 45
    minutes <- as.numeric(difftime(x$time, min(x$time), units = "mins"))
    stopifnot(all(diff(minutes) == 15))
    moving <- iglu::mage(x[, c("id", "time", "gl")], version = "ma",
                         short_ma = 5, long_ma = 32, direction = "avg",
                         tz = "UTC", inter_gap = gap, max_gap = gap)$MAGE
    values <- c(mage_iglu = as.numeric(moving),
                mage_rGV_segments = segment_mage(x$gl),
                rGV_modd = rGV::modd(x$gl, minutes),
                rGV_conga24 = rGV::conga(x$gl, minutes, n = 24))
    if (length(values) != 4 || !all(is.finite(values))) {
        stop(sprintf("Invalid R metrics on %s %s", x$id[1], x$variant[1]))
    }
    data.frame(id = x$id[1], variant = x$variant[1], as.list(values))
}
groups <- split(seq_len(nrow(d)), interaction(d$id, d$variant, drop = TRUE))
workers <- if (.Platform$OS.type == "windows") 1L else as.integer(args[3])
result <- parallel::mclapply(groups, compute, mc.cores = workers, mc.set.seed = FALSE)
if (!all(vapply(result, is.data.frame, logical(1)))) {
    failed <- which(!vapply(result, is.data.frame, logical(1)))[1]
    stop(as.character(result[[failed]]))
}
write.csv(do.call(rbind, result), args[2], row.names = FALSE)
cat("Verified", length(result), "R metric sets on artificial traces\n")
