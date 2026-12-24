r"""
Prior-Innovation Error Recovery: Structured Covariance Estimation
-----------------------------------------------------------------

Implements the structured covariance form of Prior-Innovation Error
Recovery (PIER), estimating a block-structured observation-error covariance
matrix :math:`\hat{\mathbf{R}}` from prior innovations before the first ES-MDA
update with BIC gating against the diagonal baseline, following Chapter 5
(Sections 5.1--5.3.1, Eqs. (5.1), (5.3), and (5.6)--(5.9)) of
:cite:t:`curic2026correlated`.

Observations are partitioned by physical acquisition metadata into disjoint
independent error blocks :math:`b` (such as separate well histories or seismic
horizons) that may share correlation parameters within a *fitted group*
(``param_groups``). Within each block, prescribed marginal error variances
:math:`\mathbf{R}_{0,b}` are held fixed (:math:`s^2 = 1`) and split into an
independent noise fraction (nugget) :math:`1 - \eta` and an exponential
correlation kernel of decay length :math:`\ell > 0` (Eq. (5.3)):

.. math::

    \mathbf{R}_b(\eta, \ell)
    = \mathbf{R}_{0,b}^{1/2}
      \Bigl[(1 - \eta)\mathbf{I} + \eta\,\mathbf{K}_b(\ell)\Bigr]
      \mathbf{R}_{0,b}^{1/2},
    \qquad
    \bigl(\mathbf{K}_b(\ell)\bigr)_{ij}
    = \exp\!\left(-\frac{d_{ij}}{\ell}\right),

with :math:`\eta \in [0, 0.95]`. Each fitted group adopts the correlated model
only when the Gaussian prior-innovation negative log marginal likelihood drop
exceeds the BIC threshold :math:`\log m_g` (Eq. (5.9) with :math:`k = 2`);
otherwise it reverts to the prescribed diagonal covariance :math:`\mathbf{R}_0`.

References
----------

- Curic, F. (2026). *Estimating Correlated Observation Errors in Ensemble Data
  Assimilation: From Diagonal Variance Inflation to Structured Covariances and
  Sparse Precisions*. Master's thesis, Department of Mathematics, University of
  Bergen. Chapter 5, Sections 5.1--5.3.1.

Examples
--------
>>> import numpy as np
>>> rng = np.random.default_rng(42)
>>> m, n = 80, 40
>>> coords = np.linspace(0.0, 1.0, m)
>>> basis = np.column_stack([np.cos(np.pi * k * coords) for k in range(1, 4)])
>>> Y = basis @ rng.standard_normal((3, n))
>>> truth_y = basis @ rng.standard_normal(3)
>>> diag_var = np.full(m, 4.0)
>>> obs = truth_y + np.sqrt(diag_var) * rng.standard_normal(m)
>>> res = estimate_observation_covariance(
...     Y=Y,
...     observations=obs,
...     covariance=diag_var,
...     block_ids=np.zeros(m, dtype=int),
...     coordinates=coords,
... )
>>> bool(res.fits[0].gated_to_diagonal)
True
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Upper cap on correlated variance fraction (Curic 2026, Sec. 5.2), keeping an
# independent measurement nugget floor of at least 1 - ETA_MAX = 0.05.
ETA_MAX = 0.95
_MIN_LENGTH_SCALE = 1e-6


@dataclass(frozen=True)
class ObservationErrorConfig:
    r"""Block and coordinate metadata for Prior-Innovation Error Recovery (PIER).

    Describes independent error blocks, observation coordinates, and optional
    shared parameter groups for PIER covariance estimation in ES-MDA and sparse
    precision estimation in EnIF (Sections 5.2--5.4 of :cite:t:`curic2026correlated`).

    Parameters
    ----------
    block_ids : np.ndarray
        1D array of shape ``(num_observations,)`` partitioning observations into
        disjoint independent error blocks :math:`b` from physical acquisition
        metadata (such as individual wells or separate seismic horizons). Pairs
        in different blocks have zero observation-error covariance. Pairwise
        distances, 1D AR(1) chains, and 2D spatial meshes are built strictly
        within each block, so separate wells or horizons that share timestamps
        or spatial coordinates are never correlated. Pass a constant array such
        as ``np.zeros(num_observations, dtype=int)`` when all observations
        belong to one correlated error block.
    coordinates : np.ndarray
        1D floating-point array of shape ``(num_observations,)`` or 2D
        floating-point array of shape ``(num_observations, d)`` containing
        observation times or horizontal spatial positions. For mixed 1D and 2D
        blocks, pass shape ``(num_observations, 2)`` with ``np.nan`` in the
        second column for 1D blocks.
    param_groups : np.ndarray or None, optional
        Optional 1D array of shape ``(num_observations,)`` defining *fitted
        groups* (Section 5.3) so multiple independent error blocks of the same
        physical observation type share scalar correlation parameters and one
        BIC gate, while cross-block error covariances stay zero. Defaults to
        ``block_ids``.

    Examples
    --------
    Two wells measured at the same timestamps have independent observation
    errors (distinct ``block_ids``) but can share one pair of correlation
    parameters through ``param_groups``:

    >>> import numpy as np
    >>> times = np.array([10.0, 20.0, 30.0])
    >>> cfg = ObservationErrorConfig(
    ...     block_ids=np.array(["W1", "W1", "W1", "W2", "W2", "W2"]),
    ...     coordinates=np.concatenate([times, times]),
    ...     param_groups=np.array(["WOPR"] * 6),
    ... )
    >>> len(cfg.block_ids)
    6
    """

    block_ids: npt.NDArray[Any]
    coordinates: npt.NDArray[np.floating]
    param_groups: npt.NDArray[Any] | None = None

    def __post_init__(self) -> None:
        if not (isinstance(self.block_ids, np.ndarray) and self.block_ids.ndim == 1):
            raise TypeError("Argument `block_ids` must be a 1D NumPy array.")
        m = self.block_ids.shape[0]
        if m == 0:
            raise ValueError("Argument `block_ids` must be nonempty.")

        if not (
            isinstance(self.coordinates, np.ndarray) and self.coordinates.ndim in (1, 2)
        ):
            raise TypeError("Argument `coordinates` must be a 1D or 2D NumPy array.")
        if not np.issubdtype(self.coordinates.dtype, np.floating):
            raise TypeError(
                "Argument `coordinates` must have a floating dtype, "
                f"got {self.coordinates.dtype}."
            )
        if self.coordinates.ndim == 2 and self.coordinates.shape[1] == 0:
            raise ValueError(
                "Argument `coordinates` must have at least one column when 2D."
            )
        if self.coordinates.shape[0] != m:
            raise ValueError(
                "Lengths of `block_ids` and `coordinates` must match, "
                f"got {m} and {self.coordinates.shape[0]}."
            )
        if np.any(np.isinf(self.coordinates)):
            raise ValueError("Argument `coordinates` must not contain infinite values.")

        if self.param_groups is not None:
            if not (
                isinstance(self.param_groups, np.ndarray)
                and self.param_groups.ndim == 1
            ):
                raise TypeError(
                    "Argument `param_groups` must be a 1D NumPy array or None."
                )
            if self.param_groups.shape[0] != m:
                raise ValueError(
                    "Lengths of `block_ids` and `param_groups` must match, "
                    f"got {m} and {self.param_groups.shape[0]}."
                )
            for raw_blk in np.unique(self.block_ids):
                blk_idx = np.flatnonzero(self.block_ids == raw_blk)
                if len(np.unique(self.param_groups[blk_idx])) != 1:
                    blk_key = raw_blk.item() if hasattr(raw_blk, "item") else raw_blk
                    raise ValueError(
                        f"Independent error block {blk_key!r} is assigned to "
                        "multiple parameter groups; each block must belong to "
                        "exactly one parameter group."
                    )


@dataclass(frozen=True)
class CovarianceBlockFit:
    r"""Summary of one fitted group from PIER structured covariance estimation.

    Attributes
    ----------
    group : int or str
        Identifier of the fitted group.
    observations : int
        Number of observations :math:`m_g` in the fitted group.
    blocks : int
        Number of independent error blocks sharing these parameters.
    eta : float
        Selected correlated variance fraction :math:`\hat{\eta}` after BIC
        gating (zero when gated to diagonal).
    length_scale : float
        Selected exponential decay length :math:`\hat{\ell}` in coordinate units.
    nll_diagonal : float
        Negative log marginal likelihood of the diagonal baseline (Eq. (5.6)).
    nll_fitted : float
        Negative log marginal likelihood at the pre-gate optimum.
    bic_threshold : float
        Minimum negative log-likelihood drop :math:`\log m_g` required by the
        BIC gate (Eq. (5.9) with :math:`k = 2`).
    gated_to_diagonal : bool
        Whether the BIC gate reverted the fitted group to :math:`\mathbf{R}_0`.
    """

    group: int | str
    observations: int
    blocks: int
    eta: float
    length_scale: float
    nll_diagonal: float
    nll_fitted: float
    bic_threshold: float
    gated_to_diagonal: bool


@dataclass(frozen=True)
class StructuredCovarianceResult:
    r"""PIER structured working observation-error covariance :math:`\hat{\mathbf{R}}`.

    Attributes
    ----------
    covariance : np.ndarray
        Positive-definite working covariance matrix of shape ``(m, m)``.
    fits : tuple[CovarianceBlockFit, ...]
        Per-fitted-group estimation summaries in sorted group order.
    """

    covariance: npt.NDArray[np.floating]
    fits: tuple[CovarianceBlockFit, ...]

    @property
    def is_diagonal(self) -> bool:
        """Whether every fitted group has zero off-diagonal correlation."""
        return all(fit.eta == 0.0 for fit in self.fits)


def _extract_valid_coords(
    coords: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64] | None:
    """Return finite coordinate columns for one block, or None if unavailable."""
    arr = coords[:, None] if coords.ndim == 1 else coords
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None
    valid_cols = np.all(np.isfinite(arr), axis=0)
    if not np.any(valid_cols):
        return None
    return arr[:, valid_cols]


def _thin_response_factor(
    standardized_anomalies: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Return low-rank factor ``B`` satisfying ``B @ B.T = C_yy_tilde``."""
    u, s, _ = np.linalg.svd(standardized_anomalies, full_matrices=False)
    if len(s) == 0 or s[0] <= 0.0:
        return np.zeros((len(standardized_anomalies), 0), dtype=np.float64)
    keep = s > 1e-12 * s[0]
    return np.asarray(u[:, keep] * s[keep][None, :], dtype=np.float64)


def pairwise_distances(
    coordinates: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Return Euclidean pairwise distances for 1D or 2D observation coordinates."""
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim == 1:
        coords = coords[:, None]
    if coords.ndim != 2 or len(coords) == 0:
        raise ValueError("coordinates must be a nonempty 1D or 2D array")
    if not np.all(np.isfinite(coords)):
        raise ValueError("coordinates must contain only finite values")
    return np.asarray(cdist(coords, coords, metric="euclidean"), dtype=np.float64)


def nugget_exponential_correlation(
    distances: npt.NDArray[np.floating],
    eta: float,
    length_scale: float,
) -> npt.NDArray[np.float64]:
    r"""Build standardized nugget-plus-exponential correlation matrix (Eq. (5.3))."""
    dist = np.asarray(distances, dtype=np.float64)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError("distances must be a square 2D array")
    if not (0.0 <= eta <= 1.0):
        raise ValueError("eta must lie between zero and one")
    if eta == 0.0:
        return np.eye(len(dist), dtype=np.float64)
    if not np.isfinite(length_scale) or length_scale <= 0.0:
        raise ValueError("length_scale must be finite and positive")
    corr = (1.0 - eta) * np.eye(len(dist), dtype=np.float64) + eta * np.exp(
        -dist / length_scale
    )
    np.fill_diagonal(corr, 1.0)
    return corr


def marginal_nll(
    nu: npt.NDArray[np.float64],
    response_factor: npt.NDArray[np.float64],
    block_slices: list[npt.NDArray[np.intp]],
    block_distances: list[npt.NDArray[np.float64]],
    eta: float,
    length_scale: float,
) -> float:
    r"""Evaluate Gaussian prior-innovation NLL (Eq. (5.6)) via Woodbury reduction."""
    m_g, rank = response_factor.shape
    w = np.empty((m_g, rank), dtype=np.float64)
    z = np.empty(m_g, dtype=np.float64)
    logdet_r = 0.0

    for idx, dist in zip(block_slices, block_distances, strict=True):
        if eta == 0.0:
            if rank > 0:
                w[idx] = response_factor[idx]
            z[idx] = nu[idx]
            continue
        corr = nugget_exponential_correlation(dist, eta, length_scale)
        chol = np.linalg.cholesky(corr)
        logdet_r += 2.0 * float(np.sum(np.log(np.diag(chol))))
        if rank > 0:
            w[idx] = solve_triangular(chol, response_factor[idx], lower=True)
        z[idx] = solve_triangular(chol, nu[idx], lower=True)

    if rank > 0:
        inner = np.eye(rank, dtype=np.float64) + w.T @ w
        chol_m = np.linalg.cholesky(inner)
        logdet_m = 2.0 * float(np.sum(np.log(np.diag(chol_m))))
        p = solve_triangular(chol_m, w.T @ z, lower=True)
        quad = float(np.dot(z, z) - np.dot(p, p))
    else:
        logdet_m = 0.0
        quad = float(np.dot(z, z))

    return 0.5 * (logdet_r + logdet_m + quad)


def _default_length_bounds(
    block_distances: list[npt.NDArray[np.float64]],
) -> tuple[float, float]:
    """Derive search bounds for the decay length from nonzero spacings."""
    positives = [d[d > 0.0] for d in block_distances if np.any(d > 0.0)]
    if not positives:
        return (_MIN_LENGTH_SCALE, 1.0)
    min_pos = min(float(vals.min()) for vals in positives)
    max_pos = max(float(vals.max()) for vals in positives)
    lower = max(_MIN_LENGTH_SCALE, 0.1 * min_pos)
    upper = max(10.0 * max_pos, 10.0 * lower)
    return (lower, upper)


def _fit_one_group(
    group: int | str,
    responses_g: npt.NDArray[np.float64],
    observations_g: npt.NDArray[np.float64],
    sigmas_g: npt.NDArray[np.float64],
    block_ids_g: npt.NDArray[Any],
    coordinates_g: npt.NDArray[np.float64],
) -> tuple[CovarianceBlockFit, npt.NDArray[np.float64]]:
    """Fit nugget-plus-exponential parameters for one fitted group (Sec. 5.3)."""
    m_g, n_real = responses_g.shape
    mean_y = responses_g.mean(axis=1)
    nu = (observations_g - mean_y) / sigmas_g
    anomalies = (responses_g - mean_y[:, None]) / (
        sigmas_g[:, None] * np.sqrt(n_real - 1)
    )
    response_factor = _thin_response_factor(anomalies)

    # Distances and correlation matrices are built per independent error block
    # so cross-block observation-error covariance stays zero within the group.
    unique_blocks = np.unique(block_ids_g)
    block_slices = [np.flatnonzero(block_ids_g == blk) for blk in unique_blocks]
    block_distances: list[npt.NDArray[np.float64]] = []
    has_missing_coords = False
    for idx in block_slices:
        valid_c = _extract_valid_coords(coordinates_g[idx])
        if valid_c is None:
            has_missing_coords = True
            block_distances.append(np.zeros((len(idx), len(idx)), dtype=np.float64))
        else:
            block_distances.append(pairwise_distances(valid_c))

    nll_diag = marginal_nll(
        nu, response_factor, block_slices, block_distances, 0.0, 1.0
    )
    # BIC threshold (k / 2) * log(m_g) with k = 2 parameters (eta, ell) (Eq. (5.9))
    bic_threshold = float(np.log(max(m_g, 2)))
    max_block_size = max(len(idx) for idx in block_slices)
    has_positive_dist = any(np.any(d > 0.0) for d in block_distances)

    if max_block_size < 2 or has_missing_coords or not has_positive_dist:
        fit = CovarianceBlockFit(
            group=group,
            observations=m_g,
            blocks=len(unique_blocks),
            eta=0.0,
            length_scale=1.0,
            nll_diagonal=nll_diag,
            nll_fitted=nll_diag,
            bic_threshold=bic_threshold,
            gated_to_diagonal=True,
        )
        return fit, np.diag(sigmas_g**2)

    ell_lo, ell_hi = _default_length_bounds(block_distances)
    log_ell_lo, log_ell_hi = float(np.log(ell_lo)), float(np.log(ell_hi))
    span = log_ell_hi - log_ell_lo
    ell_grid = np.exp(
        np.linspace(log_ell_lo + 0.15 * span, log_ell_hi - 0.15 * span, 4)
    )

    best_nll = nll_diag
    best_eta, best_ell = 0.0, float(ell_grid[1])
    for eta_0 in (0.2, 0.55, 0.85):
        for ell_0 in ell_grid:
            val = marginal_nll(
                nu, response_factor, block_slices, block_distances, eta_0, float(ell_0)
            )
            if val < best_nll:
                best_nll = val
                best_eta, best_ell = eta_0, float(ell_0)

    def objective(x: npt.NDArray[np.float64]) -> float:
        try:
            return marginal_nll(
                nu,
                response_factor,
                block_slices,
                block_distances,
                float(x[0]),
                float(np.exp(x[1])),
            )
        except np.linalg.LinAlgError:
            return 1e12

    start_eta = max(1e-3, min(ETA_MAX - 1e-3, best_eta if best_eta > 0.0 else 0.1))
    x0 = np.array([start_eta, np.log(np.clip(best_ell, ell_lo, ell_hi))], dtype=float)
    opt = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=[(0.0, ETA_MAX), (log_ell_lo, log_ell_hi)],
    )
    if np.isfinite(opt.fun) and float(opt.fun) < best_nll:
        best_nll = float(opt.fun)
        raw_eta, raw_ell = float(opt.x[0]), float(np.exp(opt.x[1]))
    else:
        raw_eta, raw_ell = best_eta, best_ell

    if raw_eta < 1e-4:
        raw_eta = 0.0

    gated = bool(nll_diag - best_nll <= bic_threshold)
    eta_use = 0.0 if gated else raw_eta
    ell_use = raw_ell

    cov_g = np.zeros((m_g, m_g), dtype=np.float64)
    for idx, dist in zip(block_slices, block_distances, strict=True):
        corr = nugget_exponential_correlation(dist, eta_use, ell_use)
        cov_b = np.outer(sigmas_g[idx], sigmas_g[idx]) * corr
        cov_g[np.ix_(idx, idx)] = 0.5 * (cov_b + cov_b.T)

    fit = CovarianceBlockFit(
        group=group,
        observations=m_g,
        blocks=len(unique_blocks),
        eta=eta_use,
        length_scale=ell_use,
        nll_diagonal=nll_diag,
        nll_fitted=best_nll,
        bic_threshold=bic_threshold,
        gated_to_diagonal=gated,
    )
    return fit, cov_g


def _validate_estimation_inputs(
    *,
    Y: npt.NDArray[np.floating],
    observations: npt.NDArray[np.floating],
    covariance: npt.NDArray[np.floating],
    block_ids: npt.NDArray[Any],
    coordinates: npt.NDArray[np.floating],
    param_groups: npt.NDArray[Any] | None = None,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    np.dtype[Any],
    npt.NDArray[Any],
    npt.NDArray[Any],
    npt.NDArray[np.float64],
]:
    """Validate and normalize inputs shared by covariance and precision estimators."""
    cov_in = np.asarray(covariance)
    if cov_in.ndim != 1 or not np.issubdtype(cov_in.dtype, np.floating):
        raise TypeError(
            "Argument `covariance` must be a 1D floating-point NumPy array of "
            "variances."
        )
    out_dtype: np.dtype[Any] = cov_in.dtype

    resp_in = np.asarray(Y)
    if resp_in.ndim != 2 or not np.issubdtype(resp_in.dtype, np.floating):
        raise TypeError("Argument `Y` must be a 2D floating-point NumPy array.")
    if resp_in.shape[0] == 0:
        raise ValueError("Argument `Y` must have at least one observation.")
    if resp_in.shape[1] < 2:
        raise ValueError(
            "Argument `Y` must have at least two ensemble realisations, "
            f"got {resp_in.shape[1]}."
        )

    obs_in = np.asarray(observations)
    if obs_in.ndim != 1 or not np.issubdtype(obs_in.dtype, np.floating):
        raise TypeError(
            "Argument `observations` must be a 1D floating-point NumPy array."
        )

    resp = resp_in.astype(np.float64, copy=False)
    obs = obs_in.astype(np.float64, copy=False)
    cov_1d = cov_in.astype(np.float64, copy=False)

    if not np.all(np.isfinite(resp)):
        raise ValueError("Argument `Y` must contain only finite values.")
    if not np.all(np.isfinite(obs)):
        raise ValueError("Argument `observations` must contain only finite values.")
    if not np.all(np.isfinite(cov_1d)) or np.any(cov_1d <= 0.0):
        raise ValueError(
            "Argument `covariance` must contain strictly positive finite variances."
        )

    cfg = ObservationErrorConfig(
        block_ids=np.asarray(block_ids),
        coordinates=np.asarray(coordinates),
        param_groups=None if param_groups is None else np.asarray(param_groups),
    )

    m = resp.shape[0]
    if obs.shape[0] != m:
        raise ValueError(
            f"Length of `observations` ({obs.shape[0]}) must match number of "
            f"rows in `Y` ({m})."
        )
    if cov_1d.shape[0] != m:
        raise ValueError(
            f"Length of `covariance` ({cov_1d.shape[0]}) must match number of "
            f"rows in `Y` ({m})."
        )
    if cfg.block_ids.shape[0] != m:
        raise ValueError(
            f"Length of `block_ids` ({cfg.block_ids.shape[0]}) must match "
            f"number of rows in `Y` ({m})."
        )

    groups = cfg.block_ids if cfg.param_groups is None else cfg.param_groups
    coords = cfg.coordinates.astype(np.float64, copy=False)
    return resp, obs, cov_1d, out_dtype, cfg.block_ids, groups, coords


def estimate_observation_covariance(
    *,
    Y: npt.NDArray[np.floating],
    observations: npt.NDArray[np.floating],
    covariance: npt.NDArray[np.floating],
    block_ids: npt.NDArray[Any],
    coordinates: npt.NDArray[np.floating],
    param_groups: npt.NDArray[Any] | None = None,
) -> StructuredCovarianceResult:
    r"""Estimate a PIER block-structured observation-error covariance.

    Implements the pre-assimilation Prior-Innovation Error Recovery (PIER)
    covariance estimator of Sections 5.1--5.3 in :cite:t:`curic2026correlated`.
    Prescribed marginal variances :math:`\mathbf{R}_0` are held fixed
    (:math:`s^2 = 1`), and each fitted group reverts to :math:`\mathbf{R}_0`
    unless the NLL drop strictly exceeds the BIC threshold :math:`\log m_g`
    (Eq. (5.9)).

    Parameters
    ----------
    Y : np.ndarray
        Simulated prior responses :math:`\mathbf{Y}^{(0)}` of shape
        ``(num_observations, ensemble_size)``.
    observations : np.ndarray
        Measured data vector :math:`\mathbf{d}` of shape ``(num_observations,)``.
    covariance : np.ndarray
        1D array of prescribed marginal error variances
        :math:`\operatorname{diag}(\mathbf{R}_0)` of shape ``(num_observations,)``.
    block_ids : np.ndarray
        Independent error-block labels of shape ``(num_observations,)``.
    coordinates : np.ndarray
        Observation times or spatial coordinates of shape ``(num_observations,)``
        or ``(num_observations, d)``.
    param_groups : np.ndarray or None, optional
        Optional fitted-group labels sharing :math:`(\eta, \ell)` across
        independent blocks. Defaults to ``block_ids``.

    Returns
    -------
    StructuredCovarianceResult
        PIER structured working observation-error covariance
        :math:`\hat{\mathbf{R}}` and per-group fit summaries.
    """
    resp, obs, cov_1d, out_dtype, blocks, groups, coords = _validate_estimation_inputs(
        Y=Y,
        observations=observations,
        covariance=covariance,
        block_ids=block_ids,
        coordinates=coordinates,
        param_groups=param_groups,
    )
    m = resp.shape[0]

    sig = np.sqrt(cov_1d)
    full_cov = np.zeros((m, m), dtype=np.float64)
    fits: list[CovarianceBlockFit] = []

    # Each fitted group shares (eta, length_scale) and one BIC gate.
    for raw_group in np.unique(groups):
        group_key = raw_group.item() if hasattr(raw_group, "item") else raw_group
        idx = np.flatnonzero(groups == raw_group)
        fit, cov_g = _fit_one_group(
            group_key,
            resp[idx],
            obs[idx],
            sig[idx],
            blocks[idx],
            coords[idx],
        )
        full_cov[np.ix_(idx, idx)] = cov_g
        fits.append(fit)
        logger.info(
            "Observation covariance group %s (m=%d, blocks=%d): "
            "eta=%.4f, length_scale=%.3g, delta_nll=%.2f, bic=%.2f, gated=%s",
            group_key,
            fit.observations,
            fit.blocks,
            fit.eta,
            fit.length_scale,
            fit.nll_diagonal - fit.nll_fitted,
            fit.bic_threshold,
            fit.gated_to_diagonal,
        )

    return StructuredCovarianceResult(
        covariance=full_cov.astype(out_dtype, copy=False),
        fits=tuple(fits),
    )


if __name__ == "__main__":
    import pytest

    pytest.main(args=[__file__, "--doctest-modules", "-v"])
