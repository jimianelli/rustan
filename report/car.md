## Fish counts across a survey grid {#car}

If two nearby tows see similar numbers of fish, how much of that pattern can habitat explain? The model lets neighboring cells share information after accounting for habitat and survey effort. It estimates both the strength of that spatial relationship and the variation left within cells.

We used the model and priors from [Max Joseph’s *Exact sparse CAR models in Stan*](https://mc-stan.org/learn-stan/case-studies/mbjoseph-CARStan.html). We replaced the Scottish health data with one simulated fish survey. A 15 × 15 grid produced 3,535 fish across 225 cells, with 420 pairs sharing a side. The sampler estimates 229 quantities together.

For count $y_i$, effort $E_i$ and standardized habitat $x_i$ in cell $i$,

$$
y_i \sim \operatorname{Poisson}(E_i e^{\eta_i}),
$$

$$
\eta_i = \beta_0 + \beta_1 x_i + \phi_i,
$$

$$
\boldsymbol\phi \sim \mathcal N\!\left(0,\left[\tau(D-\alpha W)\right]^{-1}\right).
$$

The adjacency matrix $W$ marks neighbors and $D$ puts the number of neighbors on the diagonal. In this proper conditional autoregressive (CAR) model, the expected spatial effect in a cell given its neighbors is $\alpha$ times their average. Its conditional variance is $1/(\tau D_{ii})$. Increasing habitat by one standard deviation multiplies expected catch per unit effort by $e^{\beta_1}$ at a fixed spatial effect.

The simulation used $(\beta_0,\beta_1,\tau,\alpha)=(0.10,0.28,1.75,0.70)$ and R seed 11703. Each fit used independent standard normal priors for the two coefficients, a gamma prior with shape 2 and rate 2 for $\tau$, and a uniform prior on $(0,1)$ for $\alpha$.

**Where sparsity helps.** A dense product $W\boldsymbol\phi$ reads 50,625 matrix entries per evaluation. The sparse Rust code visits 420 pairs, updating both cells per pair. Stan uses the same pairs in a dot product. All paths share the exact determinant formula

$$
\begin{aligned}
\log |\tau(D-\alpha W)|
 &= 225\log\tau + \sum_i \log D_{ii} \\
 &\quad + \sum_i \log(1-\alpha\lambda_i),
\end{aligned}
$$

where $\lambda_i$ are the eigenvalues of $D^{-1/2} W D^{-1/2}$. The data generator computes them once and checks the formula against a dense Cholesky factorization. That setup still uses a dense matrix, which can limit larger surveys.

::: {.callout-note collapse="true"}
## Sampling coordinates

The first four coordinates of $q$ give $\beta_0=0.06q_1$, $\beta_1=0.035q_2$, $\log\tau=0.12q_3$ and $\operatorname{logit}(\alpha)=q_4$. Each remaining coordinate gives $\eta_i=q_{4+i}/\sqrt{y_i+6}$. This fixed scaling helps the sampler take similar steps across rates. Both implementations include the change of variables $\log\tau+\log\alpha+\log(1-\alpha)$ in the log posterior. The other changes contribute a constant.
:::
