//! Poisson counts with a proper conditional autoregressive (CAR) field.
//! The only difference between the two Rust paths is the product W * phi.

use std::{fs, path::Path, sync::OnceLock};

pub struct Car {
    y: Vec<f64>,
    effort: Vec<f64>,
    habitat: Vec<f64>,
    rate_sd: Vec<f64>,
    degree: Vec<f64>,
    lambda: Vec<f64>,
    edges: Vec<(usize, usize)>,
    dense: OnceLock<Vec<f64>>,
}

impl Car {
    pub fn load(dir: &Path) -> Self {
        let data: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("car.json")).unwrap()).unwrap();
        let n = data["n"].as_u64().unwrap() as usize;
        assert_eq!(data["K"], n + 4);
        let vector = |key: &str| -> Vec<f64> {
            let vals = data[key].as_array().unwrap();
            assert_eq!(vals.len(), n);
            vals.iter().map(|v| v.as_f64().unwrap()).collect()
        };
        let nodes = |key: &str| -> Vec<usize> {
            let vals = data[key].as_array().unwrap();
            assert_eq!(data["n_edges"], vals.len());
            vals.iter()
                .map(|v| v.as_u64().unwrap() as usize - 1)
                .collect()
        };
        let edges = nodes("node1")
            .into_iter()
            .zip(nodes("node2"))
            .collect::<Vec<_>>();
        let mut degree = vec![0.0; n];
        let mut seen = std::collections::HashSet::new();
        for &(i, j) in &edges {
            assert!(i < j && j < n && seen.insert((i, j)));
            degree[i] += 1.0;
            degree[j] += 1.0;
        }
        assert_eq!(degree, vector("degree"));
        assert!(degree.iter().all(|d| *d > 0.0));
        let lambda = vector("lambda");
        assert_eq!(lambda[0], 1.0);
        assert!(lambda[1..].iter().all(|&v| (-1.0..1.0).contains(&v)));
        let y = vector("y");
        let rate_sd = y.iter().map(|v| 1.0 / (v + 6.0).sqrt()).collect();
        Self {
            y,
            effort: vector("effort"),
            habitat: vector("habitat"),
            rate_sd,
            degree,
            lambda,
            edges,
            dense: OnceLock::new(),
        }
    }

    pub fn dim(&self) -> usize {
        self.y.len() + 4
    }

    fn neighbors(&self, phi: &[f64], sparse: bool, out: &mut [f64]) {
        if sparse {
            out.fill(0.0);
            for &(i, j) in &self.edges {
                out[i] += phi[j];
                out[j] += phi[i];
            }
        } else {
            let n = phi.len();
            let w = self.dense.get_or_init(|| {
                let mut matrix = vec![0.0; n * n];
                for &(i, j) in &self.edges {
                    matrix[i * n + j] = 1.0;
                    matrix[j * n + i] = 1.0;
                }
                matrix
            });
            for (v, row) in out.iter_mut().zip(w.chunks_exact(n)) {
                *v = row.iter().zip(phi).map(|(a, b)| a * b).sum();
            }
        }
    }

    pub fn evaluate(&self, q: &[f64], sparse: bool) -> (f64, Vec<f64>) {
        assert_eq!(q.len(), self.dim());
        let n = self.y.len();
        let b0 = 0.06 * q[0];
        let b1 = 0.035 * q[1];
        let log_tau = 0.12 * q[2];
        let tau = log_tau.exp();
        let a = q[3];
        let alpha = 1.0 / (1.0 + (-a).exp());
        let log_one_minus_alpha = -a.max(0.0) - (-a.abs()).exp().ln_1p();
        let log_alpha = a.min(0.0) - (-a.abs()).exp().ln_1p();
        let d_alpha = alpha * (1.0 - alpha);

        // The eigenvalue 1 contributes log(1 - alpha), with derivative -alpha.
        let mut log_det = log_one_minus_alpha;
        let mut d_log_det = -alpha;
        for &lambda in &self.lambda[1..] {
            let term = alpha * lambda;
            log_det += (-term).ln_1p();
            d_log_det -= d_alpha * lambda / (1.0 - term);
        }

        let phi: Vec<_> = (0..n)
            .map(|i| self.rate_sd[i] * q[i + 4] - b0 - b1 * self.habitat[i])
            .collect();
        let mut g = vec![0.0; self.dim()];
        self.neighbors(&phi, sparse, &mut g[4..]);
        let mut quad = 0.0;
        let mut phi_w_phi = 0.0;
        let mut u = 0.5 * (b0 * b0 + b1 * b1);
        let (mut g0, mut g1) = (b0, b1);
        for i in 0..n {
            let w_phi = g[i + 4];
            let d_phi = self.degree[i] * phi[i] - alpha * w_phi;
            phi_w_phi += phi[i] * w_phi;
            quad += phi[i] * d_phi;
            let eta = self.rate_sd[i] * q[i + 4];
            let expected = self.effort[i] * eta.exp();
            u += expected - self.y[i] * eta;
            g0 -= tau * d_phi;
            g1 -= tau * d_phi * self.habitat[i];
            g[i + 4] = self.rate_sd[i] * (expected - self.y[i] + tau * d_phi);
        }

        // Gamma(2,2) including log-tau Jacobian and the CAR precision factor.
        let shape = 2.0 + 0.5 * n as f64;
        let penalty = tau * (2.0 + 0.5 * quad);
        u += penalty - shape * log_tau - 0.5 * log_det - log_alpha - log_one_minus_alpha;
        g[0] = 0.06 * g0;
        g[1] = 0.035 * g1;
        g[2] = 0.12 * (penalty - shape);
        g[3] = 2.0 * alpha - 1.0 - 0.5 * (d_log_det + tau * d_alpha * phi_w_phi);
        if !u.is_finite() || !g.iter().all(|x| x.is_finite()) {
            return (f64::INFINITY, vec![0.0; self.dim()]);
        }
        (u, g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn car_gradients_and_edge_product() {
        let model = Car::load(Path::new("data"));
        let mut q: Vec<f64> = (0..model.dim()).map(|j| 2.0 * (j as f64).cos()).collect();
        q[3] = 1.7;
        let (u, g) = model.evaluate(&q, true);
        assert!(model.dense.get().is_none());
        let (u_dense, g_dense) = model.evaluate(&q, false);
        assert!((u - u_dense).abs() < 1e-9);
        let h = 5e-5;
        for j in 0..model.dim() {
            assert!((g[j] - g_dense[j]).abs() < 1e-10);
            let x = q[j];
            q[j] = x + h;
            let up = model.evaluate(&q, true).0;
            q[j] = x - h;
            let down = model.evaluate(&q, true).0;
            q[j] = x;
            let slope = (up - down) / (2.0 * h);
            assert!((g[j] - slope).abs() < 1e-6, "gradient mismatch at {j}");
        }
    }

    #[test]
    fn car_boundary_and_overflow() {
        let model = Car::load(Path::new("data"));
        let mut q = vec![0.0; model.dim()];
        q[3] = 100.0;
        let (u, g) = model.evaluate(&q, true);
        assert!(u.is_finite());
        assert!((g[3] - 1.5).abs() < 1e-10);
        q[4] = 1e6;
        assert_eq!(model.evaluate(&q, true).0, f64::INFINITY);
    }
}
