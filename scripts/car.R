# Run Rscript --vanilla scripts/car.R from the repository root.
# Adapted model: https://mc-stan.org/learn-stan/case-studies/mbjoseph-CARStan.html
# The fish counts and covariates are generated here. No field records are used.
set.seed(11703)
side <- 15L
grid <- expand.grid(east = seq_len(side), north = seq_len(side))
n <- nrow(grid)
W <- (as.matrix(dist(grid, method = "manhattan")) == 1) * 1
degree <- rowSums(W)
edges <- which(upper.tri(W) & W == 1, arr.ind = TRUE)
A <- W / sqrt(outer(degree, degree))
lambda <- eigen(A, symmetric = TRUE, only.values = TRUE)$values
stopifnot(nrow(edges) == 2 * side * (side - 1), all(degree > 0),
          abs(lambda[1] - 1) < 1e-12, abs(lambda[n] + 1) < 1e-12)
# This connected, bipartite grid has both endpoints exactly.
lambda[c(1L, n)] <- c(1, -1)

alpha <- 0.70
tau <- 1.75
beta <- c(0.10, 0.28)
U <- chol(tau * (diag(degree) - alpha * W))
phi <- backsolve(U, rnorm(n))
habitat <- as.numeric(scale(rnorm(n)))
effort <- runif(n, min = 6, max = 18)
y <- rpois(n, effort * exp(beta[1] + habitat * beta[2] + phi))

# Compare the fast determinant against the independent dense factorization.
log_det <- n * log(tau) + sum(log(degree)) + sum(log1p(-alpha * lambda))
stopifnot(abs(2 * sum(log(diag(U))) - log_det) < 1e-10)
data <- list(K = n + 4L, n = n, n_edges = nrow(edges),
             node1 = edges[, 1], node2 = edges[, 2], degree = degree,
             lambda = lambda, y = y, effort = effort, habitat = habitat)
jsonlite::write_json(data, "data/car.json", auto_unbox = TRUE, digits = NA,
                     pretty = TRUE)

# Same fixed coordinate changes as stan/car.stan and src/car.rs.
parameters <- tibble::tibble(
  name = c("intercept_scaled", "habitat_scaled", "log_tau_scaled", "logit_alpha",
           sprintf("rate_%03d", seq_len(n))),
  initial = c(0, 0, 0, 0, log((y + 2) / (effort + 2)) * sqrt(y + 6))
)
write.csv(parameters, "data/car-parameters.csv", quote = FALSE, row.names = FALSE)
