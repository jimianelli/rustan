// Proper CAR model from Max Joseph, Exact sparse CAR models in Stan.
// Matched fixed changes of coordinates in src/car.rs.
data {
  int<lower=2> n;
  int<lower=n+4, upper=n+4> K;
  int<lower=1> n_edges;
  array[n_edges] int<lower=1, upper=n> node1;
  array[n_edges] int<lower=1, upper=n> node2;
  vector<lower=1>[n] degree;
  vector<lower=-1, upper=1>[n] lambda;
  array[n] int<lower=0> y;
  vector<lower=0>[n] effort;
  vector[n] habitat;
}
transformed data {
  vector[n] counts = to_vector(y);
  vector[n] rate_sd = inv_sqrt(counts + 6);
}
parameters {
  vector[K] q;
}
model {
  real b0 = 0.06 * q[1];
  real b1 = 0.035 * q[2];
  real log_tau = 0.12 * q[3];
  real tau = exp(log_tau);
  real alpha = inv_logit(q[4]);
  vector[n] eta = tail(q, n) .* rate_sd;
  vector[n] phi = eta - b0 - b1 * habitat;
  real quad = dot_product(degree, square(phi))
              - 2 * alpha * dot_product(phi[node1], phi[node2]);
  // The first eigenvalue is exactly one. Its term stays stable near alpha = 1.
  real log_det = n * log_tau + log1m_inv_logit(q[4])
                 + sum(log1m(alpha * tail(lambda, n - 1)));

  // Poisson log likelihood and proper CAR prior, omitting constants.
  target += dot_product(counts, eta) - dot_product(effort, exp(eta));
  target += 0.5 * (log_det - tau * quad);
  // Standard normal betas, Gamma(2, 2) tau and uniform alpha.
  target += -0.5 * (square(b0) + square(b1)) + log_tau - 2 * tau;
  // Jacobians for tau and alpha. Remaining changes have constant determinant.
  target += log_tau + log_inv_logit(q[4]) + log1m_inv_logit(q[4]);
}
