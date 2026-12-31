
args <- commandArgs(trailingOnly = TRUE)

input <- args[1]
output <- args[2]

x <- readRDS(input)

stopifnot(all(c("key", "gmap", "beta", "detP") %in% names(x)))

beta <- x$beta
detP <- x$detP

stopifnot(
    is.matrix(beta),
    is.matrix(detP),
    identical(dim(beta), dim(detP)),
    identical(dimnames(beta), dimnames(detP)),
    !is.null(rownames(beta)),
    !is.null(colnames(beta))
)

stopifnot(all(beta[is.finite(beta)] >= 0))
stopifnot(all(beta[is.finite(beta)] <= 1))

folder <- dirname(output)

write_gz <- function(obj, path, row_names = FALSE) {
    con <- gzfile(path, "wt")
    on.exit(close(con))
    write.csv(obj, con, row.names = row_names)
}

cat("Exporting beta matrix...\n")
write_gz(beta, output, TRUE)

cat("Exporting detection P-values...\n")
write_gz(
    detP,
    file.path(folder, "GSE247179_detP.csv.gz"),
    TRUE
)

cat("Exporting sample metadata...\n")
write.csv(
    x$key,
    file.path(folder, "GSE247179_sample_key.csv"),
    row.names = FALSE
)

cat("Exporting probe annotations...\n")
write_gz(
    x$gmap,
    file.path(folder, "GSE247179_probe_annotation.csv.gz")
)

cat("\nConversion complete.\n")
cat("Probes:", nrow(beta), "\n")
cat("Samples:", ncol(beta), "\n")

cat("\nMatrix sample IDs:\n")
print(colnames(beta))

cat("\nMetadata columns:\n")
print(names(x$key))

cat("\nAnnotation columns:\n")
print(names(x$gmap))
