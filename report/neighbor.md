## Juvenile scallop growth near adult patches {#neighbor}

How much less does a juvenile scallop grow when more adults live nearby? A large patch farther away can exert as much pressure as a small patch close by. The model must separate the effect of adult biomass from the rate at which that effect fades with distance.

We adapted the [growth simulation in Barber, Zaiats, Applestein and Caughlin’s Stan study, section 3](https://mc-stan.org/learn-stan/case-studies/plantInteractions.html). We used the exponential distance function in their simulation code. We replaced plants with 500 simulated juvenile scallops and 96 adult patches in a 100 m square. We centered the crowding term and used the same 14 m cutoff to generate and fit the data.

Let $B_j$ denote patch biomass in kilograms, $d_{ij}$ the distance in meters to juvenile $i$, and $L_i$ its initial shell length in millimeters. We model annual shell growth $g_i$ in millimeters as

$$
C_i = \sum_{j:\,d_{ij}\le 14} B_j^p
  \exp\!\left[-a\,\frac{d_{ij}^2-5^2}{10^2}\right],
$$

$$
\begin{aligned}
\mu_i &= 15+b_0+b_1\,\frac{L_i-20}{3}\\
      &\quad + b_2(C_i-\bar C),\\
g_i &\sim \mathcal N(\mu_i,\sigma^2).
\end{aligned}
$$

A 1 kg patch at 5 m adds one unit of crowding $C_i$. The power $p$ sets how strongly biomass matters, and larger $a$ makes influence drop faster with distance. Two juveniles of equal length whose crowding differs by one unit differ in expected growth by $b_2$ mm. The average $\bar C$ changes whenever the sampler changes $p$ or $a$.

We generated $(b_0,b_1,b_2,p,a,\sigma)=(0.4,0.7,-0.85,0.8,1.2,2)$ using R seed 7186. The three regression coefficients have independent normal priors with mean zero and SD 5. The two positive kernel parameters have half-normal priors with scale 5. The residual SD has an exponential prior with rate 1.

**Where sparsity helps.** Only 2,581 of 48,000 possible pairs lie inside 14 m (5.38%). Dense Rust checks all 48,000 distances and skips the exponential for excluded pairs. Sparse Rust stores each juvenile’s active patch indices and distances together in compressed rows. Stan sums the same groups with `segment`. Both sparse implementations visit only the retained pairs. The cutoff defines the biological assumption. Compressing the rows preserves that assumption exactly.

::: {.callout-note collapse="true"}
## Sampling coordinates

We use $b_k=q_{k+1}/10$ for $k=0,1,2$, $p=\exp(q_4/10)$, $a=\exp(q_5/10)$ and $\sigma=2\exp(q_6/20)$. Both targets include the change of variables $(q_4+q_5)/10+q_6/20$ in the log posterior, up to a constant. The Rust gradient includes derivatives of both $C_i$ and its mean.
:::
