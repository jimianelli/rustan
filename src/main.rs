//! Shared unconstrained coordinates and CSV layout across the three engines.
mod car;
mod neighbor;
#[cfg(feature = "external-kernel")]
include!(concat!(env!("OUT_DIR"), "/local.rs"));

use nuts_rs::{Chain, CpuLogpFunc, CpuMath, DiagNutsSettings, HasDims, LogpError, Settings, rand};
use rand::SeedableRng;
use std::{
    collections::HashMap,
    fs,
    hint::black_box,
    io::{self, Write},
    path::Path,
    time::Instant,
};

enum Model {
    Car(car::Car),
    Neighbor(neighbor::Neighbor),
}
struct Target {
    model: Model,
    sparse: bool,
}
impl Target {
    fn eval(&self, q: &[f64]) -> (f64, Vec<f64>) {
        assert_eq!(q.len(), self.dim());
        match &self.model {
            Model::Car(m) => m.evaluate(q, self.sparse),
            Model::Neighbor(m) => m.evaluate(q, self.sparse),
        }
    }
}

#[derive(Debug)]
struct InvalidStep;
impl std::fmt::Display for InvalidStep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "nonfinite proposal")
    }
}
impl std::error::Error for InvalidStep {}
impl LogpError for InvalidStep {
    fn is_recoverable(&self) -> bool {
        true
    }
}
impl HasDims for Target {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        HashMap::from([("unconstrained_parameter".to_owned(), self.dim() as u64)])
    }
}
impl CpuLogpFunc for Target {
    type LogpError = InvalidStep;
    type ExpandedVector = ();
    type FlowParameters = ();
    fn dim(&self) -> usize {
        match &self.model {
            Model::Car(m) => m.dim(),
            Model::Neighbor(m) => m.dim(),
        }
    }
    fn logp(&mut self, q: &[f64], grad: &mut [f64]) -> Result<f64, InvalidStep> {
        let (nll, g) = self.eval(q);
        if !nll.is_finite() || !g.iter().all(|x| x.is_finite()) {
            return Err(InvalidStep);
        }
        assert_eq!(g.len(), grad.len());
        for (d, x) in grad.iter_mut().zip(g) {
            *d = -x
        }
        Ok(-nll)
    }
    fn expand_vector<R: rand::Rng + ?Sized>(
        &mut self,
        _: &mut R,
        _: &[f64],
    ) -> Result<(), nuts_rs::CpuMathError> {
        Ok(())
    }
}

struct Run {
    seed: u64,
    warmup: u64,
    draws: u64,
    delta: f64,
    initial: Vec<f64>,
}

fn row(out: &mut impl Write, stats: &[f64], q: &[f64]) -> io::Result<()> {
    for (i, x) in stats.iter().chain(q).enumerate() {
        assert!(x.is_finite(), "invalid output in column {i}");
        if i > 0 {
            write!(out, ",")?;
        }
        write!(out, "{x}")?;
    }
    writeln!(out)
}

fn nuts(target: Target, run: Run, out: &mut impl Write) -> io::Result<()> {
    let mut settings = DiagNutsSettings {
        num_tune: run.warmup,
        num_draws: run.draws,
        maxdepth: 10,
        ..Default::default()
    };
    settings.adapt_options.step_size_settings.target_accept = run.delta;
    // Match CmdStan and the unit-metric kernel during retained draws.
    settings.adapt_options.step_size_settings.jitter = None;
    let mut rng = rand::rngs::StdRng::seed_from_u64(run.seed);
    let mut chain = settings
        .new_chain(0, CpuMath::new(target), &mut rng)
        .unwrap();
    chain.set_position(&run.initial).unwrap();
    for _ in 0..run.warmup {
        chain.draw().unwrap();
    }
    for _ in 0..run.draws {
        let (q, _, s, p) = chain.expanded_draw().unwrap();
        assert!(!p.tuning);
        row(
            out,
            &[
                s.point.logp,
                s.adapt.step_size.mean_tree_accept,
                p.step_size,
                s.depth as f64,
                p.num_steps as f64,
                u8::from(p.diverging) as f64,
                s.point.energy,
            ],
            &q,
        )?;
    }
    Ok(())
}

#[cfg(feature = "external-kernel")]
impl nuts_kernel::Potential for Target {
    fn potential_gradient(&self, q: &[f64]) -> (f64, Vec<f64>) {
        self.eval(q)
    }
}
#[cfg(feature = "external-kernel")]
fn local(target: Target, run: Run, out: &mut impl Write) -> io::Result<()> {
    let mut rng = nuts_kernel::Rng::new(run.seed);
    let mut chain = nuts_kernel::Sampler::new(&target, run.initial, run.delta, &mut rng);
    for i in 1..=run.warmup + run.draws {
        let p = chain.transition(&target, &mut rng);
        if i <= run.warmup {
            chain.adapt_step_size(i as usize, p.accept, i == run.warmup);
        } else {
            row(
                out,
                &[
                    -chain.potential(),
                    p.accept,
                    chain.step_size,
                    p.depth as f64,
                    p.steps as f64,
                    u8::from(p.divergent) as f64,
                    p.energy,
                ],
                &chain.position,
            )?;
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    assert!(
        a.len() >= 5,
        "rustan <eval|bench|nuts|local> <car|neighbor> <dense|sparse> <json> [seed warmup draws delta]"
    );
    let dir = Path::new("data");
    let model = match a[2].as_str() {
        "car" => Model::Car(car::Car::load(dir)),
        "neighbor" => Model::Neighbor(neighbor::Neighbor::load(dir)),
        _ => panic!("unknown model"),
    };
    let sparse = match a[3].as_str() {
        "dense" => false,
        "sparse" => true,
        _ => panic!("unknown layout"),
    };
    let target = Target { model, sparse };
    let mut input: serde_json::Value = serde_json::from_slice(&fs::read(&a[4])?)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    if a[1] == "eval" || a[1] == "bench" {
        let points: Vec<Vec<f64>> = serde_json::from_value(input["params_r"].take())?;
        if a[1] == "eval" {
            for q in points {
                let (nll, grad) = target.eval(&q);
                row(&mut out, &[nll], &grad)?;
            }
        } else {
            for q in &points {
                black_box(target.eval(q));
            }
            let count = 2000;
            let start = Instant::now();
            for q in points.iter().cycle().take(count) {
                black_box(target.eval(black_box(q)));
            }
            writeln!(
                out,
                "{}",
                start.elapsed().as_secs_f64() * 1e6 / count as f64
            )?;
        }
    } else {
        let run = Run {
            seed: a[5].parse().unwrap(),
            warmup: a[6].parse().unwrap(),
            draws: a[7].parse().unwrap(),
            delta: a[8].parse().unwrap(),
            initial: serde_json::from_value(input["q"].take())?,
        };
        assert!(run.warmup > 0 && run.draws > 0 && (0.0..1.0).contains(&run.delta));
        assert!(target.eval(&run.initial).0.is_finite());
        write!(
            out,
            "lp__,accept_stat__,stepsize__,treedepth__,n_leapfrog__,divergent__,energy__"
        )?;
        for i in 1..=target.dim() {
            write!(out, ",q.{i}")?;
        }
        writeln!(out)?;
        match a[1].as_str() {
            "nuts" => nuts(target, run, &mut out)?,
            #[cfg(feature = "external-kernel")]
            "local" => local(target, run, &mut out)?,
            _ => panic!("unknown or unavailable sampler"),
        }
    }
    out.flush()
}
