# Prior-Innovation Error Recovery (PIER)

This document maps **Prior-Innovation Error Recovery (PIER)** from Chapter 5 of the master's thesis by {cite:t}`curic2026correlated` onto its implementation in `iterative_ensemble_smoother`. PIER estimates structured correlated observation-error models once from prior innovations before the first assimilation step, providing a structured covariance form for ES-MDA and a structured sparse precision form for EnIF.

## Pre-assimilation workflow

Both ES-MDA and EnIF share the same `ObservationErrorConfig(block_ids, coordinates, param_groups=None)` metadata and follow the same PIER pre-assimilation workflow before iteration 1 (Chapter 5, Figure 5.3 of {cite:t}`curic2026correlated`):

1. Partition the $m$ observations into disjoint independent error blocks indexed by $b$ using physical acquisition metadata (`block_ids`), such as individual wells or separate seismic horizons. Within-block distances, 1D AR(1) chains, and 2D spatial meshes are built strictly per block, keeping cross-block observation-error covariance at zero even when blocks share timestamps or spatial coordinates. Multiple blocks of the same physical type can share correlation parameters and one BIC gate inside a **fitted group** (`param_groups`, Section 5.3). For example, two wells observed at the same times with shared oil-rate error parameters are specified as:

   ```python
   cfg = ObservationErrorConfig(
       block_ids=np.array(["W1", "W1", "W1", "W2", "W2", "W2"]),
       coordinates=np.array([10.0, 20.0, 30.0, 10.0, 20.0, 30.0]),
       param_groups=np.array(["WOPR"] * 6),
   )
   ```

   When all observations form a single correlated block, pass a constant array such as `block_ids=np.zeros(m, dtype=int)`.
2. From the prior simulated responses $\mathbf{Y}^{(0)} \in \mathbb{R}^{m \times N}$ across $N$ ensemble realisations, the measured data vector $\mathbf{d} \in \mathbb{R}^m$, and the prescribed diagonal error variances $\mathbf{R}_0 \in \mathbb{R}^{m \times m}$, form the standardized prior innovation and low-rank standardized prior response factor:

$$
\widetilde{\boldsymbol{\nu}} = \mathbf{R}_0^{-1/2}(\mathbf{d} - \bar{\mathbf{y}}),
\qquad
\widetilde{\mathbf{C}}_{yy} = \mathbf{R}_0^{-1/2}\mathbf{C}_{yy}\mathbf{R}_0^{-1/2} = \mathbf{B}\mathbf{B}^\top,
$$

   where $\mathbf{B} \in \mathbb{R}^{m \times r}$ has rank $r \le \min(m, N - 1)$.
3. Keep prescribed marginal variances fixed ($s^2 = 1$) and retain an independent measurement nugget ($1 - \eta \ge 0.05$, $\eta \in [0, 0.95]$). Minimize the Gaussian prior-innovation negative log marginal likelihood over $(\eta, \ell)$ for ES-MDA (Eq. (5.6)) or $(\phi, \eta)$ for EnIF (Eq. (5.13)).
4. Apply the Bayesian information criterion (BIC) gate against the prescribed diagonal baseline (Eq. (5.9) with $k = 2$). A fitted group adopts the correlated model only when

$$
\mathrm{NLL}(0, \cdot) - \mathrm{NLL}(\hat{\boldsymbol{\theta}}) > \log m_g,
$$

   where $m_g$ is the number of observations in the fitted group. Otherwise every block in the fitted group reverts to $\mathbf{R}_0$.
5. Hold the resulting working error model fixed across all $L$ tempered ES-MDA or EnIF-MDA updates (Section 4.4.3 and Section 5.3.1), preserving $\sum_{l=1}^{L} \alpha_l^{-1} = 1$ (Eq. (3.14)).

### Model defaults

- **ES-MDA (`ESMDA` / `LocalizedESMDA`):** structured block-diagonal nugget-plus-exponential covariance $\mathbf{R}_b(\eta, \ell) = \mathbf{R}_{0,b}^{1/2}[(1-\eta)\mathbf{I} + \eta\,\mathbf{K}_b(\ell)]\mathbf{R}_{0,b}^{1/2}$ with $(\mathbf{K}_b)_{ij} = \exp(-d_{ij}/\ell)$ (Eq. (5.3)).
- **EnIF (`EnIF`):** structured sparse conditional-independence precision plus diagonal nugget. 1D coordinates use continuous-time tridiagonal AR(1) precision (Eqs. (5.10)--(5.11)); 2D coordinates use second-order pruned Delaunay SPDE GMRF precision ($q = 2$, Eq. (5.12)).
- **Positive correlation:** Parameters are searched on the nonnegative branch ($\eta \in [0, 0.95]$, $\ell > 0$, $\phi \in [0, 0.995]$), matching field production and 4D seismic error structures uniformly across irregular 1D and 2D layouts.

## Equation-to-code cross-reference

| Thesis reference ({cite:t}`curic2026correlated`) | Formula / concept | Implementation |
| --- | --- | --- |
| Ch. 3, Sec. 3.1.1, Eq. (3.3) | Physical error decomposition $\mathbf{R} = \mathbf{E} + \mathbf{F}$ | `esmda_covariance_estimation.nugget_exponential_correlation`, `enif_observation_precision.SparseObservationPrecision` |
| Ch. 3, Sec. 3.3, Eq. (3.14) | ES-MDA update with tempering coefficients $\alpha_l$, $\sum_{l=1}^L \alpha_l^{-1} = 1$ | `esmda.BaseESMDA`, `esmda.ESMDA`, `esmda_localized.LocalizedESMDA` |
| Ch. 3, Sec. 3.5, Eqs. (3.15)--(3.16) | EnIF / EnIF-MDA canonical update and accumulated precision | `enif.EnIF.assimilate`, `enif_utils.SPDSolver` |
| Ch. 4, Sec. 4.4.3 & Ch. 5, Sec. 5.3.1 | Estimate PIER model once at iteration 0 and hold fixed; exclude adaptive localization | `esmda.BaseESMDA.prepare_assimilation`, `enif.EnIF.prepare_assimilation`, `esmda_adaptive.AdaptiveESMDA.__init__` |
| Ch. 5, Sec. 5.1--5.3, Eqs. (5.1), (5.3), (5.6)--(5.9) | ES-MDA structured covariance, Woodbury marginal NLL, BIC gate | `esmda_covariance_estimation.estimate_observation_covariance`, `esmda_covariance_estimation.marginal_nll` |
| Ch. 5, Sec. 5.4, Eqs. (5.10)--(5.11) | EnIF 1D continuous-time Markov tridiagonal precision $\widetilde{\mathbf{Q}}_b^{\mathrm{AR1}}(\phi)$ | `enif_observation_precision.ar1_tridiagonal_precision` |
| Ch. 5, Sec. 5.4, Eq. (5.12) | EnIF 2D second-order pruned Delaunay SPDE GMRF precision $\widetilde{\mathbf{Q}}_b(\phi) = \tau(\phi)(\mathbf{I} - \phi\bar{\mathbf{W}}_b)^2$ | `enif_observation_precision.build_spatial_gmrf_graph`, `enif_observation_precision.spatial_gmrf_precision` |
| Ch. 5, Sec. 5.4, Eq. (5.13) | EnIF two-level sparse Woodbury prior-innovation marginal NLL | `enif_observation_precision.sparse_precision_marginal_nll` |
| Ch. 5, Sec. 5.4, Eq. (5.14) | EnIF cancellation-free sparse precision operator $\mathbf{\Lambda}_{\varepsilon+r} = \alpha^{-1}\mathbf{W}^{-1}\mathbf{D}_a(\mathbf{D}_a + \mathbf{Q}_{\mathrm{corr}}\mathbf{D}_b)^{-1}\mathbf{Q}_{\mathrm{corr}}\mathbf{W}^{-1}$ | `enif_observation_precision.SparseObservationPrecisionOperator` |

## Numerical identities

### Two-level sparse Woodbury NLL (Eq. (5.13))

For each block covariance $\widetilde{\mathbf{R}}_b = (1 - \eta)\mathbf{I} + \eta\,\widetilde{\mathbf{Q}}_b^{-1}$ with $0 < \eta < 1$, forming the sparse matrix

$$
\mathbf{M}_{\mathrm{nug}, b} = \eta^{-1}\widetilde{\mathbf{Q}}_b + (1 - \eta)^{-1}\mathbf{I}
$$

preserves the exact sparsity pattern of $\widetilde{\mathbf{Q}}_b$ and yields

$$
\log\det\widetilde{\mathbf{R}}_b
= m_b\log(1 - \eta) + m_b\log\eta - \log\det\widetilde{\mathbf{Q}}_b + \log\det\mathbf{M}_{\mathrm{nug}, b},
$$

and for any right-hand side $\mathbf{v}$,

$$
\widetilde{\mathbf{R}}_b^{-1}\mathbf{v}
= (1 - \eta)^{-1}\mathbf{v} - (1 - \eta)^{-2}\mathbf{M}_{\mathrm{nug}, b}^{-1}\mathbf{v}.
$$

Substituting $\widetilde{\mathbf{R}}^{-1}\mathbf{B}$ and $\widetilde{\mathbf{R}}^{-1}\widetilde{\boldsymbol{\nu}}$ into the outer rank-$r$ Woodbury identity evaluates the exact marginal NLL without forming any dense $m_b \times m_b$ matrix.

### Cancellation-free sparse precision operator (Eq. (5.14))

In EnIF updates, `SparseObservationPrecisionOperator` applies $\mathbf{\Lambda}_{\varepsilon+r} = (\mathbf{D} + \alpha\mathbf{W}\mathbf{Q}_{\mathrm{corr}}^{-1}\mathbf{W})^{-1}$, where $\mathbf{D} = \alpha\mathbf{D}_{\mathrm{nug}} + \mathbf{C}_r \ge \mathbf{0}$ and $\mathbf{W} = \operatorname{diag}(\text{correlated\_var}^{1/2})$. Writing $\widetilde{\mathbf{D}} = \mathbf{W}^{-1}\mathbf{D}\mathbf{W}^{-1}$ and defining bounded diagonal weights

$$
a_i = \frac{1}{1 + \widetilde{D}_{ii}/\alpha} \in (0, 1],
\qquad
b_i = 1 - a_i = \frac{\widetilde{D}_{ii}/\alpha}{1 + \widetilde{D}_{ii}/\alpha} \in [0, 1),
$$

gives

$$
\mathbf{\Lambda}_{\varepsilon+r}
= \alpha^{-1}\mathbf{W}^{-1}\mathbf{D}_a\bigl(\mathbf{D}_a + \mathbf{Q}_{\mathrm{corr}}\mathbf{D}_b\bigr)^{-1}\mathbf{Q}_{\mathrm{corr}}\mathbf{W}^{-1},
$$

which preserves the exact sparsity pattern of $\mathbf{Q}_{\mathrm{corr}}$ and avoids cancellation or division by zero across all $\widetilde{D}_{ii} \ge 0$.
