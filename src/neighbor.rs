//! Distance-dependent crowding in juvenile scallop growth.
//! Both paths evaluate the same masked kernel, with the same order of summation.

use std::{fs, path::Path, sync::OnceLock};

pub struct Neighbor {
    x: Vec<f64>,
    growth: Vec<f64>,
    log_b: Vec<f64>,
    start: Vec<usize>,
    col: Vec<usize>,
    z: Vec<f64>,
    dense: OnceLock<Vec<f64>>,
}

impl Neighbor {
    pub fn load(dir: &Path) -> Self {
        let data: serde_json::Value =
            serde_json::from_slice(&fs::read(dir.join("neighbor.json")).unwrap()).unwrap();
        let size = |key: &str| data[key].as_u64().unwrap() as usize;
        let n = size("N");
        let j = size("J");
        let m = size("M");
        assert!(n > 0 && j > 0 && m > 0 && size("K") == 6);
        let vector = |key: &str, len: usize| -> Vec<f64> {
            let vals = data[key].as_array().unwrap();
            assert_eq!(vals.len(), len);
            vals.iter().map(|v| v.as_f64().unwrap()).collect()
        };
        // Convert Stan's one-based CSR indices once, at input.
        let indices = |key: &str, len: usize| -> Vec<usize> {
            let vals = data[key].as_array().unwrap();
            assert_eq!(vals.len(), len);
            vals.iter()
                .map(|v| (v.as_u64().unwrap() as usize).checked_sub(1).unwrap())
                .collect()
        };
        let start = indices("start", n + 1);
        let col = indices("col_idx", m);
        assert!(start[0] == 0 && start[n] == m && start.is_sorted());
        assert!(col.iter().all(|&c| c < j));
        for row in start.windows(2) {
            assert!(col[row[0]..row[1]].windows(2).all(|w| w[0] < w[1]));
        }
        Self {
            x: vector("x", n),
            growth: vector("growth", n),
            log_b: vector("log_b", j),
            start,
            col,
            z: vector("z", m),
            dense: OnceLock::new(),
        }
    }

    pub fn dim(&self) -> usize {
        6
    }

    // Entries are pressure, d pressure / d p and d pressure / d a.
    fn pressure(&self, p: f64, a: f64, sparse: bool) -> Vec<[f64; 3]> {
        let j = self.log_b.len();
        let biomass: Vec<_> = self.log_b.iter().map(|&b| (p * b).exp()).collect();
        let add_pair = |row: &mut [f64; 3], k: usize, z: f64| {
            let w = biomass[k] * (-a * z).exp();
            row[0] += w;
            row[1] += w * self.log_b[k];
            row[2] -= w * z;
        };
        let mut out = vec![[0.0; 3]; self.x.len()];
        if sparse {
            for (i, row) in out.iter_mut().enumerate() {
                for e in self.start[i]..self.start[i + 1] {
                    add_pair(row, self.col[e], self.z[e]);
                }
            }
        } else {
            // Full rectangular distance matrix. Infinity marks excluded pairs,
            // so even the dense baseline avoids exponentials for distant patches.
            let matrix = self.dense.get_or_init(|| {
                let mut d = vec![f64::INFINITY; self.x.len() * j];
                for (i, slice) in d.chunks_exact_mut(j).enumerate() {
                    for e in self.start[i]..self.start[i + 1] {
                        slice[self.col[e]] = self.z[e];
                    }
                }
                d
            });
            for (row, slice) in out.iter_mut().zip(matrix.chunks_exact(j)) {
                for (k, &z) in slice.iter().enumerate() {
                    if z.is_finite() {
                        add_pair(row, k, z);
                    }
                }
            }
        }
        out
    }

    pub fn evaluate(&self, q: &[f64], sparse: bool) -> (f64, Vec<f64>) {
        assert_eq!(q.len(), self.dim());
        let beta = [q[0] / 10.0, q[1] / 10.0, q[2] / 10.0];
        let p = (q[3] / 10.0).exp();
        let a = (q[4] / 10.0).exp();
        let sigma = 2.0 * (q[5] / 20.0).exp();
        let n = self.x.len() as f64;
        let pressure = self.pressure(p, a, sparse);
        // Re-center at each evaluation. The mean also depends on p and a.
        let mut mean = [0.0; 3];
        for row in &pressure {
            for k in 0..3 {
                mean[k] += row[k];
            }
        }
        mean.iter_mut().for_each(|v| *v /= n);

        // Gaussian prior terms, exponential SD and the three log Jacobians.
        let mut nll = (beta.iter().map(|b| b * b).sum::<f64>() + p * p + a * a) / 50.0 + sigma
            - (q[3] + q[4]) / 10.0
            - q[5] / 20.0
            + n * sigma.ln();
        let mut g = [
            beta[0] / 25.0,
            beta[1] / 25.0,
            beta[2] / 25.0,
            p / 25.0,
            a / 25.0,
            n + sigma - 1.0,
        ];
        for ((&x, &growth), row) in self.x.iter().zip(&self.growth).zip(pressure) {
            let w = row[0] - mean[0];
            let mu = 15.0 + beta[0] + beta[1] * x + beta[2] * w;
            let r = (mu - growth) / sigma;
            let d = r / sigma;
            nll += 0.5 * r * r;
            g[0] += d;
            g[1] += d * x;
            g[2] += d * w;
            g[3] += d * beta[2] * (row[1] - mean[1]);
            g[4] += d * beta[2] * (row[2] - mean[2]);
            g[5] -= r * r;
        }
        // Chain rule back to the sampler's q coordinates.
        g[3] = g[3] * p - 1.0;
        g[4] = g[4] * a - 1.0;
        g[..5].iter_mut().for_each(|v| *v /= 10.0);
        g[5] /= 20.0;
        if !nll.is_finite() || g.iter().any(|x| !x.is_finite()) {
            return (f64::INFINITY, vec![0.0; self.dim()]);
        }
        (nll, g.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_and_sparse_match_independent_r_and_central_differences() {
        let model = Neighbor::load(Path::new("data"));
        // Independent dense R evaluation from the simulated coordinates.
        let q = [2.6, 5.5, -8.1, -1.7, 2.8, -0.4];
        let (nll, g) = model.evaluate(&q, true);
        assert!(model.dense.get().is_none());
        assert!((nll - 589.384998915303).abs() < 1e-9);
        let dense = model.evaluate(&q, false);
        assert!((nll - dense.0).abs() < 1e-9);
        for k in 0..model.dim() {
            assert!((g[k] - dense.1[k]).abs() < 1e-10);
            let h = 1e-4;
            let mut plus = q;
            let mut minus = q;
            plus[k] += h;
            minus[k] -= h;
            let fd = (model.evaluate(&plus, false).0 - model.evaluate(&minus, false).0) / (2.0 * h);
            assert!((g[k] - fd).abs() < 1e-6, "q[{k}] {} versus {fd}", g[k]);
        }
    }

    #[test]
    fn isolated_rows_and_extreme_proposals() {
        let model = Neighbor {
            x: vec![0.0, 1.0],
            growth: vec![15.0, 14.0],
            log_b: vec![0.0],
            start: vec![0, 0, 1],
            col: vec![0],
            z: vec![0.0],
            dense: OnceLock::new(),
        };
        for sparse in [true, false] {
            let pressure = model.pressure(1.0, 1.0, sparse);
            assert_eq!(pressure[0], [0.0; 3]);
            assert_eq!(pressure[1], [1.0, 0.0, 0.0]);
            assert_eq!(model.evaluate(&[1e8; 6], sparse).0, f64::INFINITY);
        }
    }
}
