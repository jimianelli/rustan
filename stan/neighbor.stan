// Nonlinear distance-weighted crowding, inspired by Barber et al., section 3.
// q uses the same units, transforms and additive constants as the Rust target.
data {
  int<lower=6, upper=6> K;
  int<lower=1> N;
  int<lower=1> J;
  int<lower=1> M;
  vector[N] x;
  vector[N] growth;
  vector[J] log_b;
  array[N + 1] int<lower=1, upper=M+1> start;
  array[M] int<lower=1, upper=J> col_idx;
  vector[M] z;
}
parameters {
  vector[K] q;
}
model {
  vector[3] beta = head(q, 3) / 10;
  real p = exp(q[4] / 10);
  real a = exp(q[5] / 10);
  real sigma = 2 * exp(q[6] / 20);
  vector[J] biomass = exp(p * log_b);
  vector[M] pair_effect = biomass[col_idx] .* exp(-a * z);
  vector[N] pressure = rep_vector(0, N);
  vector[N] mu;
  for (i in 1:N) {
    int n_pair = start[i+1] - start[i];
    if (n_pair > 0) {
      pressure[i] = sum(segment(pair_effect, start[i], n_pair));
    }
  }
  mu = 15 + beta[1] + beta[2] * x + beta[3] * (pressure - mean(pressure));
  target += -N * log(sigma) - 0.5 * dot_self((growth - mu) / sigma);
  // Gaussian effects and positive powers (SD 5), exponential noise (rate 1).
  target += -(dot_self(beta) + square(p) + square(a)) / 50 - sigma;
  target += (q[4] + q[5]) / 10 + q[6] / 20;
}
