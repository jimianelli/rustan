# Synthetic counterpart to Barber et al. (2020), Section 3, with a fixed radius.
# https://mc-stan.org/learn-stan/case-studies/plantInteractions.html
# Run from the repository root. All lengths for coordinates are in metres.
set.seed(7186, kind = "Mersenne-Twister", normal.kind = "Inversion")
juvenile <- tibble::tibble(east = runif(500, 0, 100), north = runif(500, 0, 100),
                           length_mm = rnorm(500, 20, 3))
patch <- tibble::tibble(east = runif(96, 0, 100), north = runif(96, 0, 100),
                        kg = rlnorm(96, -0.4, 0.55))
d2 <- outer(juvenile$east, patch$east, "-")^2 +
      outer(juvenile$north, patch$north, "-")^2
active <- d2 <= 14^2
z <- (d2 - 5^2) / 10^2
x <- (juvenile$length_mm - 20) / 3

# Full dense reference. One kg at a distance of five metres adds one unit.
pressure <- drop((active * exp(-1.2 * z)) %*% (patch$kg^0.8))
mu <- 15.4 + 0.7 * x - 0.85 * (pressure - mean(pressure))
growth <- rnorm(length(mu), mu, 2)
# One-based compressed sparse rows. Each juvenile can have zero or more neighbors.
pairs <- which(t(active), arr.ind = TRUE)
start <- c(1L, 1L + cumsum(as.integer(rowSums(active))))
stopifnot(all(is.finite(growth)), identical(start[length(start)], nrow(pairs) + 1L),
          all(rep(seq_len(nrow(juvenile)), diff(start)) == pairs[, 2]))
par <- tibble::tibble(
  name = c("growth_shift10", "size_slope10", "crowding10", "log_power10",
           "log_decay10", "log_sd_ratio20"),
  initial = c(0, 0, -5, 0, 0, 0)
)
input <- list(K = nrow(par), N = nrow(juvenile), J = nrow(patch), M = nrow(pairs),
              x = x, growth = growth, log_b = log(patch$kg),
              start = start, col_idx = pairs[, 1], z = t(z)[pairs])
# The Rust unit test uses this independent dense evaluation of the target.
reference <- function(q) {
  b <- q[1:3] / 10
  p <- exp(q[4] / 10)
  a <- exp(q[5] / 10)
  sigma <- 2 * exp(q[6] / 20)
  w <- drop((active * exp(-a * z)) %*% (patch$kg^p))
  fit <- 15 + b[1] + b[2] * x + b[3] * (w - mean(w))
  sum(((growth - fit) / sigma)^2) / 2 + length(growth) * log(sigma) +
    (sum(b^2) + p^2 + a^2) / 50 + sigma - (q[4] + q[5]) / 10 - q[6] / 20
}
check <- reference(c(2.6, 5.5, -8.1, -1.7, 2.8, -0.4))
stopifnot(abs(check - 589.384998915303) < 1e-9)
jsonlite::write_json(input, "data/neighbor.json", digits = NA, auto_unbox = TRUE,
                     pretty = TRUE)
write.csv(par, "data/neighbor-parameters.csv", row.names = FALSE, quote = FALSE)
message(sprintf("Neighbor growth: %d juvenile x %d patch, %d active (%.2f%%), %d empty rows",
                input$N, input$J, input$M, 100 * mean(active), sum(diff(start) == 0)))
