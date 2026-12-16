# rustan · Rust for fisheries

[Read the illustrated comparison](https://jimianelli.github.io/rustan/) · [Fisheries Rust catalog](https://jimianelli.github.io/fisheries-rust/#rustan) · [Data and results](results/) · [Stan case studies](https://mc-stan.org/learn-stan/case-studies.html)

How much time can a Hamiltonian sampler save when most observations never interact? We adapted two Stan case studies to fisheries and ran existing implementations of the No-U-Turn Sampler (NUTS). Both examples use simulated data.

| Four chains, elapsed seconds | Dense Rust | Sparse Rust | Fisheries NUTS | CmdStan | Dense / sparse Rust |
|---|---:|---:|---:|---:|---:|
| [Survey counts](https://jimianelli.github.io/rustan/#car) | 3.038 | 0.651 | 0.731 | 2.790 | **4.67×** |
| [Scallop growth](https://jimianelli.github.io/rustan/#neighbor) | 1.690 | 0.640 | 0.887 | 6.548 | **2.64×** |

Each dense and sparse Rust pair produced byte-identical draw and diagnostic files. Both use [nuts-rs 0.19.1](https://github.com/pymc-devs/nuts-rs) and the same analytic derivatives. Comparing those columns isolates sparsity. CmdStan uses automatic differentiation. The separate fisheries sampler uses a fixed unit metric. Differences between engines also reflect adaptation, trajectory choices and output costs.

The [32 chains](results/chains.csv) had zero divergences, zero maximum-depth hits and maximum rank-normalized split R̂ of 1.0042. The table gives sums over four serial chains on one Apple M4 Max. Each chain includes initialization, 1,000 warmup iterations, 1,500 retained draws and CSV output. Compilation, data preparation and diagnostics are separate. Results describe one dataset per model. See [the report](report/index.qmd) for equations, posterior intervals, uncertainty in comparisons and limitations.

## What the examples test

* [Max Joseph’s exact sparse CAR study](https://mc-stan.org/learn-stan/case-studies/mbjoseph-CARStan.html) motivates a Poisson survey with 225 latent rates and four global parameters. Rust evaluates the spatial interaction using 420 undirected links or a 225 × 225 adjacency matrix. Both calculations use the exact determinant with precomputed eigenvalues. This setup uses dense linear algebra once. [Rust](src/car.rs) · [Stan](stan/car.stan) · [Generator](scripts/car.R)
* [Barber and colleagues’ neighborhood growth study](https://mc-stan.org/learn-stan/case-studies/plantInteractions.html) motivates a nonlinear model for 500 juvenile scallops and 96 adult patches. Compressed rows store the 2,581 active pairs. The dense comparison checks all 48,000 entries and also skips exponentials outside the radius. [Rust](src/neighbor.rs) · [Stan](stan/neighbor.stan) · [Generator](scripts/neighbor.R)

## Reproduce

The published run used Rust 1.94.0, CmdStan 2.38.0, Python 3 (standard library), R 4.6.2 and Quarto 1.10.18. Use a working CmdStan installation and a path without spaces for its make targets. Install R dependencies once if needed.

```r
install.packages(c("jsonlite", "tibble", "dplyr", "tidyr", "purrr", "posterior",
                   "ggplot2", "ggthemes", "gt", "knitr", "rmarkdown"))
```

```sh
git clone https://github.com/jimianelli/rustan.git
cd rustan
cargo test --release --locked
export CMDSTAN="$HOME/.cmdstan/cmdstan-2.38.0"
bash scripts/run.sh
```

The default run compares dense and sparse nuts-rs with sparse CmdStan. It regenerates the inputs, checks the models, samples, writes new results and renders `docs/index.html`. To view the saved four-method comparison without rerunning any sampler, use `bash scripts/render.sh` on a fresh checkout. It reads the committed CSVs. Raw draws stay in the ignored `build/` directory. Hardware, toolchain and floating-point behavior can change times and trajectories.

**Optional fisheries sampler.** The original fisheries project supplies a separate multinomial NUTS kernel. To reproduce that fourth column, set `FISHERIES_NUTS` to the absolute path of a trusted local `nuts_kernel.rs` before running the same script. Its [SHA-256](results/environment.csv) identifies the version used here. The optional [adapter](src/main.rs) compiles this file locally and uses the same sparse targets. This repository distributes the comparison results and adapter. The kernel remains with its owner.

## Checks and output files

1. [Model checks](scripts/check.R) compare all components of the log posterior gradient in Stan and both Rust layouts at six points per model. We check the joint mode with maximum absolute gradient below 0.0001 and positive-definite curvature. The mode serves as a numerical check. Sampling starts from four dispersed vectors.
2. [Sampling](scripts/sample.py) rotates execution order and pairs starts, seeds, target acceptance 0.90, maximum depth 10 and zero step-size jitter. It checks exact agreement within Rust. [Runs](results/runs.csv) include seed, effort and full timings. [Gradient timings](results/gradient-times.csv) cover nine alternating blocks of 2,000 evaluations.
3. [Summaries](scripts/summarize.R) require zero divergences and depth hits, maximum R̂ below 1.01, minimum bulk and tail ESS of 400, and minimum E-BFMI above 0.3. [Effects](results/effects.csv) give the ten primary parameters and [posteriors](results/posteriors.csv) also include every survey cell. [Summary](results/summary.csv) reports the lowest bulk ESS per elapsed second for each model and method.

The public implementation uses no private field records. The reference algorithms and simulation designs are linked above. Fisheries applications, scaling, priors and changes to the examples are described in the [survey](report/car.md) and [growth](report/neighbor.md) notes.

## 1,000 simulations per model

[Read the repeated experiment](https://jimianelli.github.io/rustan/#simulations) · [Accuracy](results/sim-accuracy.csv) · [Convergence and timing](results/sim-performance.csv) · [Individual fits](results/sim-fits.csv) · [Estimates and intervals](results/sim-estimates.csv.gz)

The repeated experiment holds survey and neighborhood designs fixed. It draws a new spatial field and new counts in each survey, and a new growth response for each juvenile in each growth study. It compares the four global survey effects and all six growth parameters. Each fit uses all 6,000 retained posterior draws. Coverage uses the fraction of datasets in which the central 95% posterior interval includes the generating value. The Common rows use only datasets on which every participating method passes.

Run the main workflow above first. Add the R package `data.table` for scoring. From a clean checkout with the built executables, run the following. Use the same optional kernel setting throughout. The public comparison includes dense and sparse nuts-rs and CmdStan. The full run with the optional kernel launches 32,000 individual chains and requires several GB of working space.

```sh
Rscript --vanilla scripts/simulate.R
python3 scripts/simulation.py 12 1000
Rscript --vanilla scripts/score.R 1000
bash scripts/render.sh
```

The first Python argument sets the number of concurrent datasets. Each worker runs one chain at a time. The second argument sets the last replicate ID for each model. We ran replicate 1 as a two-worker pilot, then resumed through ID 1000 with 12 workers. Each dataset uses one R seed (100000 + ID for survey, 110000 + ID for growth), shared starts and unique chain seeds. Methods rotate within a replicate. The Python script checks dense and sparse Rust SHA-256 digests for every chain before scoring the shared draws once. A missing executable, a nonzero exit, unexpected draw count or unequal digest stops the run. Scoring checks the number of chains and validity of retained values.

The sampler and scorer resume from per-dataset checkpoints in `build/sim`. Start with a fresh directory after changing data, methods, seeds or settings. Sampling and scoring can overlap by running `Rscript --vanilla scripts/score.R 1000 watch` in a second terminal. The scorer then waits for each completed dataset. The main single-dataset workflow leaves the saved simulation summaries intact.
