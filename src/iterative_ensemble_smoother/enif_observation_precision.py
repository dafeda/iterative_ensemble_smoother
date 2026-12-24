r"""
Prior-Innovation Error Recovery: Structured Sparse Precision Models
-------------------------------------------------------------------

Implements the structured sparse precision form of Prior-Innovation
Error Recovery (PIER), estimating a block-sparse observation-error precision
model with independent measurement nuggets from prior innovations before the
first EnIF update with BIC gating against the diagonal baseline, following
Section 3.5 (Eqs. (3.15)--(3.16)) and Section 5.4 (Eqs. (5.10)--(5.14)) of
:cite:t:`curic2026correlated`.

Prescribed marginal error variances :math:`\mathbf{R}_0` are held fixed
(:math:`s^2 = 1`) and decomposed into an independent diagonal nugget and a
correlated sparse-precision component:

.. math::

    \mathbf{R}
    = \mathbf{D}_{\mathrm{nug}}
      + \mathbf{W}\mathbf{Q}_{\mathrm{corr}}^{-1}\mathbf{W},

where :math:`\mathbf{D}_{\mathrm{nug}} = \operatorname{diag}(\text{nugget\_var})`,
:math:`\mathbf{W} = \operatorname{diag}(\text{correlated\_var}^{1/2})`, and
:math:`\mathbf{Q}_{\mathrm{corr}}` is a block-diagonal sparse symmetric
positive-definite precision matrix combining:

1. **1D continuous-time Markov precision** (Eqs. (5.10)--(5.11)): strictly tridiagonal
   AR(1) precision on sorted (regular or irregular) 1D coordinates.
2. **2D second-order pruned Delaunay SPDE GMRF precision** (Eq. (5.12) with
   :math:`q = 2`): sparse Gaussian Markov random field precision
   :math:`\widetilde{\mathbf{Q}}_b(\phi) = \tau(\phi)(\mathbf{I} - \phi
   \bar{\mathbf{W}}_b)^2` on irregular 2D spatial point clouds.

The cancellation-free sparse precision operator (Eq. (5.14)) applies
:math:`\mathbf{\Lambda}_{\varepsilon+r} = (\alpha\mathbf{R} + \mathbf{C}_r)^{-1}`
without forming any dense :math:`m \times m` inverse.

References
----------

- Curic, F. (2026). *Estimating Correlated Observation Errors in Ensemble Data
  Assimilation: From Diagonal Variance Inflation to Structured Covariances and
  Sparse Precisions*. Master's thesis, Department of Mathematics, University of
  Bergen. Section 3.5 and Section 5.4.
- Lunde, B. Å. S. (2026). *An Ensemble Information Filter: Learning and
  encoding sparse structures in ensemble Kalman methods*. arXiv:2501.09016v2.

Examples
--------
>>> import numpy as np
>>> rng = np.random.default_rng(101)
>>> m, n = 80, 40
>>> coords = np.linspace(0.0, 1.0, m)
>>> basis = np.column_stack([np.ones(m), coords, np.sin(2.0 * np.pi * coords)])
>>> Y = basis @ rng.standard_normal((3, n))
>>> signal = basis @ rng.standard_normal(3)
>>> diag_var = np.full(m, 0.25)
>>> obs = signal + np.sqrt(diag_var) * rng.standard_normal(m)
>>> model = estimate_observation_precision(
...     Y=Y,
...     observations=obs,
...     covariance=diag_var,
...     block_ids=np.zeros(m, dtype=int),
...     coordinates=coords,
... )
>>> bool(model.fits[0].gated_to_diagonal)
True
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, QhullError

from iterative_ensemble_smoother.esmda_covariance_estimation import (
    ETA_MAX,
    ObservationErrorConfig,
    _thin_response_factor,
    _validate_estimation_inputs,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# Theoretically based defaults from Curic (2026), Secs. 5.2 and 5.4.
PHI_MAX = 0.995
MAX_EDGE_RATIO = 3.0
_EXACT_TRACE_THRESHOLD = 300
_HUTCHINSON_PROBES = 64
_HUTCHINSON_SEED = 1729


@dataclass(frozen=True)
class PrecisionBlockFit:
    r"""Summary of one fitted group from PIER sparse precision estimation.

    Attributes
    ----------
    group : int or str
        Identifier of the fitted group.
    observations : int
        Number of observations :math:`m_g` in the fitted group.
    blocks : int
        Number of independent error blocks sharing these parameters.
    phi : float
        Selected dependence parameter in :math:`[0, 0.995]` after BIC gating.
    eta : float
        Selected correlated variance fraction in :math:`[0, 0.95]` after BIC
        gating (zero when gated to diagonal).
    effective_length : float
        Implied 1D exponential decay length :math:`\ell = -\bar{\Delta}/\log\phi`
        for 1D groups, or ``nan`` for 2D groups.
    nll_diagonal : float
        Negative log marginal likelihood of the diagonal baseline (Eq. (5.13)).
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
    phi: float
    eta: float
    effective_length: float
    nll_diagonal: float
    nll_fitted: float
    bic_threshold: float
    gated_to_diagonal: bool


@dataclass(frozen=True)
class SparseObservationPrecision:
    r"""PIER structured block-sparse observation-error precision model.

    Represents :math:`\mathbf{R} = \operatorname{diag}(\text{nugget\_var}) +
    \mathbf{W}\mathbf{Q}_{\mathrm{corr}}^{-1}\mathbf{W}`, where
    :math:`\mathbf{W} = \operatorname{diag}(\text{correlated\_var}^{1/2})` and
    :math:`\mathbf{Q}_{\mathrm{corr}}` is a block-diagonal sparse symmetric
    positive-definite precision matrix (Section 5.4 of :cite:t:`curic2026correlated`).

    Attributes
    ----------
    nugget_var : np.ndarray
        Nonnegative independent measurement-noise variances of shape ``(m,)``.
    correlated_var : np.ndarray
        Nonnegative marginal variances of the correlated Markov/GMRF component
        of shape ``(m,)``. Rows with ``correlated_var == 0`` are purely diagonal.
    q_correlated : scipy.sparse.csc_array
        Sparse SPD precision matrix :math:`\mathbf{Q}_{\mathrm{corr}}` of shape
        ``(m, m)`` for the standardized correlated component.
    fits : tuple[PrecisionBlockFit, ...]
        Per-fitted-group estimation summaries (empty when constructed directly).
    """

    nugget_var: npt.NDArray[np.float64]
    correlated_var: npt.NDArray[np.float64]
    q_correlated: sp.csc_array
    fits: tuple[PrecisionBlockFit, ...] = ()

    def __post_init__(self) -> None:
        if not (isinstance(self.nugget_var, np.ndarray) and self.nugget_var.ndim == 1):
            raise TypeError("Argument `nugget_var` must be a 1D NumPy array.")
        if not (
            isinstance(self.correlated_var, np.ndarray)
            and self.correlated_var.ndim == 1
        ):
            raise TypeError("Argument `correlated_var` must be a 1D NumPy array.")
        if not np.issubdtype(self.nugget_var.dtype, np.floating):
            raise TypeError(
                "Argument `nugget_var` must have a floating dtype, "
                f"got {self.nugget_var.dtype}."
            )
        if not np.issubdtype(self.correlated_var.dtype, np.floating):
            raise TypeError(
                "Argument `correlated_var` must have a floating dtype, "
                f"got {self.correlated_var.dtype}."
            )
        m = self.nugget_var.shape[0]
        if m == 0:
            raise ValueError("Argument `nugget_var` must be nonempty.")
        if self.correlated_var.shape[0] != m:
            raise ValueError(
                "Lengths of `nugget_var` and `correlated_var` must match, "
                f"got {m} and {self.correlated_var.shape[0]}."
            )
        if not np.all(np.isfinite(self.nugget_var)) or np.any(self.nugget_var < 0.0):
            raise ValueError(
                "Argument `nugget_var` must contain finite nonnegative values."
            )
        if not np.all(np.isfinite(self.correlated_var)) or np.any(
            self.correlated_var < 0.0
        ):
            raise ValueError(
                "Argument `correlated_var` must contain finite nonnegative values."
            )
        if np.any(self.nugget_var + self.correlated_var <= 0.0):
            raise ValueError(
                "Each observation must have strictly positive total variance "
                "(`nugget_var + correlated_var > 0`)."
            )
        if not isinstance(self.q_correlated, sp.sparray):
            raise TypeError("Argument `q_correlated` must be a SciPy sparse array.")
        if self.q_correlated.shape != (m, m):
            raise ValueError(
                f"Argument `q_correlated` must have shape ({m}, {m}), "
                f"got {self.q_correlated.shape}."
            )

    @property
    def num_observations(self) -> int:
        """Total number of observations."""
        return len(self.nugget_var)

    @property
    def is_diagonal(self) -> bool:
        """Whether every observation carries zero correlated variance."""
        return bool(np.all(self.correlated_var == 0.0))

    def precision_operator(
        self,
        *,
        alpha: float = 1.0,
        residual_covariance: npt.NDArray[np.floating] | None = None,
    ) -> SparseObservationPrecisionOperator:
        """Build operator for ``(alpha * R + diag(residual_covariance))^{-1}``."""
        return SparseObservationPrecisionOperator(
            self, alpha=alpha, residual_var=residual_covariance
        )

    def sample_perturbations(
        self,
        *,
        ensemble_size: int,
        alpha: float,
        rng: np.random.Generator,
    ) -> npt.NDArray[np.float64]:
        r"""Draw correlated perturbations with covariance :math:`\alpha\mathbf{R}`."""
        if isinstance(ensemble_size, bool) or not isinstance(
            ensemble_size, (int, np.integer)
        ):
            raise TypeError("Argument `ensemble_size` must be an integer.")
        n_ens = int(ensemble_size)
        if n_ens < 1:
            raise ValueError(
                f"Argument `ensemble_size` must be positive, got {ensemble_size}."
            )
        if isinstance(alpha, bool) or not isinstance(
            alpha, (int, float, np.integer, np.floating)
        ):
            raise TypeError("Argument `alpha` must be a real number.")
        alpha_val = float(alpha)
        if not np.isfinite(alpha_val) or alpha_val <= 0.0:
            raise ValueError(
                f"Argument `alpha` must be finite and strictly positive, got {alpha}."
            )
        if not isinstance(rng, np.random.Generator):
            raise TypeError("Argument `rng` must be a numpy.random.Generator instance.")

        m = self.num_observations
        out = np.zeros((m, n_ens), dtype=np.float64)
        nug_mask = self.nugget_var > 0.0
        if np.any(nug_mask):
            z_nug = rng.standard_normal((int(nug_mask.sum()), n_ens))
            out[nug_mask] += (
                np.sqrt(alpha_val * self.nugget_var[nug_mask])[:, None] * z_nug
            )

        corr_mask = self.correlated_var > 0.0
        if not np.any(corr_mask):
            return out

        idx = np.flatnonzero(corr_mask)
        q_sub = self.q_correlated[idx][:, idx].tocsc()
        n_comp, labels = connected_components(q_sub, directed=False)
        for comp in range(n_comp):
            local = np.flatnonzero(labels == comp)
            comp_idx = idx[local]
            q_c = q_sub[local][:, local].tocsc()
            z_c = rng.standard_normal((len(local), n_ens))
            sample_c = _sample_from_sparse_precision(q_c, z_c)
            out[comp_idx] += (
                np.sqrt(alpha_val * self.correlated_var[comp_idx])[:, None] * sample_c
            )
        return out


def _sample_from_sparse_precision(
    q_sparse: sp.csc_array, z: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Return ``e`` with covariance ``q_sparse^{-1}`` given standard normal ``z``."""
    try:
        from sksparse.cholmod import cholesky  # noqa: PLC0415
    except ImportError:
        cholesky = None

    if cholesky is not None:
        factor = cholesky(q_sparse)
        perm = factor.P()
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(len(perm))
        y = spla.spsolve_triangular(factor.L().T.tocsr(), z, lower=False)
        return np.asarray(y[inv_perm], dtype=np.float64)

    chol = la.cholesky(q_sparse.toarray(), lower=True)
    return np.asarray(
        la.solve_triangular(chol, z, lower=True, trans="T"), dtype=np.float64
    )


def ar1_tridiagonal_precision(
    coordinates: npt.NDArray[np.floating],
    phi: float,
) -> tuple[sp.csc_array, float, float]:
    r"""Build standardized 1D continuous-time Markov precision (Eqs. (5.10)--(5.11)).

    Returns ``(precision, logdet, effective_length)`` in the input observation order.
    """
    coords = np.asarray(coordinates, dtype=np.float64).ravel()
    m = len(coords)
    if m == 0:
        raise ValueError("coordinates must be nonempty")
    if not (0.0 <= phi < 1.0):
        raise ValueError("phi must lie in [0, 1)")

    if m == 1 or phi == 0.0:
        return sp.eye_array(m, format="csc"), 0.0, 0.0

    order = np.argsort(coords, kind="mergesort")
    diffs = np.diff(coords[order])
    positive_diffs = diffs[diffs > 0.0]
    if positive_diffs.size == 0:
        return sp.eye_array(m, format="csc"), 0.0, 0.0

    mean_step = float(positive_diffs.mean())
    safe_diffs = np.maximum(diffs, 1e-8 * mean_step)
    ell = -mean_step / float(np.log(phi))
    rhos = np.clip(np.exp(-safe_diffs / ell), 0.0, 1.0 - 1e-12)
    omr2 = 1.0 - rhos * rhos

    q_diag = np.ones(m, dtype=np.float64)
    q_diag[:-1] += (rhos * rhos) / omr2
    q_diag[1:] += (rhos * rhos) / omr2
    q_off = -rhos / omr2
    q_sorted = sp.diags_array(
        [q_off, q_diag, q_off], offsets=[-1, 0, 1], shape=(m, m), format="csc"
    )
    logdet = float(-np.sum(np.log(omr2)))

    if np.array_equal(order, np.arange(m)):
        return q_sorted, logdet, ell

    perm = sp.csc_array(
        (np.ones(m, dtype=np.float64), (np.arange(m), order)), shape=(m, m)
    )
    return (perm.T @ q_sorted @ perm).tocsc(), logdet, ell


def _collinear_chain_edges(
    coords: npt.NDArray[np.float64],
) -> npt.NDArray[np.intp]:
    """Connect collinear 2D points sequentially along their principal axis."""
    centered = coords - coords.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    order = np.argsort(centered @ vt[0], kind="mergesort")
    return np.column_stack([order[:-1], order[1:]]).astype(np.intp)


def build_spatial_gmrf_graph(
    coordinates: npt.NDArray[np.floating],
) -> sp.csc_array:
    r"""Build pruned 2D Delaunay normalized adjacency (Sec. 5.4)."""
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coordinates must have shape (m, 2)")
    m = len(coords)
    if m < 2:
        return sp.csc_array((m, m), dtype=np.float64)
    if m == 2:
        return sp.csc_array(([1.0, 1.0], ([0, 1], [1, 0])), shape=(2, 2))
    if m == 3:
        edges = np.array([[0, 1], [1, 2], [0, 2]], dtype=np.intp)
    else:
        try:
            tri = Delaunay(coords)
            raw = np.vstack(
                [
                    tri.simplices[:, [0, 1]],
                    tri.simplices[:, [1, 2]],
                    tri.simplices[:, [2, 0]],
                ]
            )
            edges = np.unique(np.sort(raw, axis=1), axis=0)
        except QhullError:
            edges = _collinear_chain_edges(coords)

    dists = np.linalg.norm(coords[edges[:, 0]] - coords[edges[:, 1]], axis=1)
    med = float(np.median(dists[dists > 0.0])) if np.any(dists > 0.0) else 1.0
    keep = dists <= MAX_EDGE_RATIO * med

    if not np.all(keep):
        deg_kept = np.zeros(m, dtype=np.intp)
        kept_edges = edges[keep]
        np.add.at(deg_kept, kept_edges[:, 0], 1)
        np.add.at(deg_kept, kept_edges[:, 1], 1)
        isolated = np.flatnonzero(deg_kept == 0)
        if isolated.size > 0:
            keep = keep.copy()
            for node in isolated:
                inc = np.flatnonzero((edges[:, 0] == node) | (edges[:, 1] == node))
                if inc.size > 0:
                    keep[inc[int(np.argmin(dists[inc]))]] = True

    edges = edges[keep]
    dists = dists[keep]
    weights = med / np.maximum(dists, 1e-6 * med)
    rows = np.concatenate([edges[:, 0], edges[:, 1]])
    cols = np.concatenate([edges[:, 1], edges[:, 0]])
    vals = np.concatenate([weights, weights])
    w_mat = sp.csc_array((vals, (rows, cols)), shape=(m, m))
    deg = np.asarray(w_mat.sum(axis=1)).ravel()
    inv_sqrt = sp.diags_array(1.0 / np.sqrt(np.maximum(deg, 1e-12)), format="csc")
    return (inv_sqrt @ w_mat @ inv_sqrt).tocsc()


def _sparse_logdet_and_lu(a_mat: sp.csc_array) -> tuple[spla.SuperLU, float]:
    """Factor a sparse SPD matrix via SuperLU and return ``(lu, logdet)``."""
    lu = spla.splu(a_mat)
    logdet = float(np.sum(np.log(np.abs(lu.U.diagonal()))))
    return lu, logdet


def _mean_inverse_trace_order2(lu: spla.SuperLU, m: int) -> float:
    """Compute or deterministically estimate ``tr(A^{-2}) / m`` for Eq. (5.12)."""
    if m <= _EXACT_TRACE_THRESHOLD:
        inv_a = lu.solve(np.eye(m, dtype=np.float64))
        return float(np.sum(inv_a * inv_a) / m)
    probes = np.random.default_rng(_HUTCHINSON_SEED).choice(
        np.array([-1.0, 1.0], dtype=np.float64), size=(m, _HUTCHINSON_PROBES)
    )
    sol = lu.solve(probes)
    return float(np.mean(np.sum(sol * sol, axis=0)) / m)


def spatial_gmrf_precision(
    w_norm: sp.csc_array,
    phi: float,
) -> tuple[sp.csc_array, float]:
    r"""Build standardized 2D second-order SPDE Delaunay GMRF precision (Eq. (5.12)).

    Forms :math:`\widetilde{\mathbf{Q}}_b(\phi) = \tau(\phi)(\mathbf{I} -
    \phi\bar{\mathbf{W}}_b)^2` with trace scaling
    :math:`\tau(\phi) = m_b^{-1}\operatorname{tr}((\mathbf{I} -
    \phi\bar{\mathbf{W}}_b)^{-2})` so the mean marginal variance equals one.
    """
    m = w_norm.shape[0]
    if not (0.0 <= phi < 1.0):
        raise ValueError("phi must lie in [0, 1)")
    i_m = sp.eye_array(m, format="csc")
    if phi == 0.0:
        return i_m, 0.0

    a_mat = (i_m - phi * w_norm).tocsc()
    lu, logdet_a = _sparse_logdet_and_lu(a_mat)
    tau = _mean_inverse_trace_order2(lu, m)
    q_mat = (tau * (a_mat @ a_mat)).tocsc()
    logdet_q = float(m * np.log(tau) + 2.0 * logdet_a)
    return q_mat, logdet_q


def sparse_precision_marginal_nll(
    nu: npt.NDArray[np.float64],
    response_factor: npt.NDArray[np.float64],
    q_blocks: list[sp.csc_array],
    logdet_blocks: list[float],
    block_slices: list[npt.NDArray[np.intp]],
    *,
    eta: float,
) -> float:
    r"""Evaluate sparse prior-innovation NLL with diagonal nugget (Eq. (5.13))."""
    m_g, rank = response_factor.shape
    r_inv_b = np.empty((m_g, rank), dtype=np.float64)
    r_inv_nu = np.empty(m_g, dtype=np.float64)
    logdet_r = 0.0

    if eta == 0.0:
        r_inv_b = response_factor
        r_inv_nu = nu
    else:
        inv_nug = 1.0 / (1.0 - eta)
        inv_eta = 1.0 / eta
        for idx, q_b, ld_q in zip(block_slices, q_blocks, logdet_blocks, strict=True):
            size = len(idx)
            m_nug = (inv_eta * q_b + inv_nug * sp.eye_array(size, format="csc")).tocsc()
            lu_nug, ld_nug = _sparse_logdet_and_lu(m_nug)
            logdet_r += (
                size * float(np.log(1.0 - eta))
                + size * float(np.log(eta))
                - ld_q
                + ld_nug
            )
            nu_b = nu[idx]
            r_inv_nu[idx] = inv_nug * nu_b - (inv_nug * inv_nug) * lu_nug.solve(nu_b)
            if rank > 0:
                b_block = response_factor[idx]
                r_inv_b[idx] = inv_nug * b_block - (inv_nug * inv_nug) * lu_nug.solve(
                    b_block
                )

    if rank > 0:
        inner = np.eye(rank, dtype=np.float64) + response_factor.T @ r_inv_b
        chol_m = np.linalg.cholesky(inner)
        logdet_m = 2.0 * float(np.sum(np.log(np.diag(chol_m))))
        p = la.solve_triangular(chol_m, response_factor.T @ r_inv_nu, lower=True)
        quad = float(np.dot(nu, r_inv_nu) - np.dot(p, p))
    else:
        logdet_m = 0.0
        quad = float(np.dot(nu, r_inv_nu))

    return 0.5 * (logdet_r + logdet_m + quad)


def _resolve_group_coordinates(
    coords_g: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64] | None, bool]:
    """Infer 1D vs 2D coordinates for one fitted group."""
    arr = coords_g[:, None] if coords_g.ndim == 1 else coords_g
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return None, False

    valid_cols = np.all(np.isfinite(arr), axis=0)
    n_valid = int(np.sum(valid_cols))
    if n_valid == 0:
        return None, False
    if n_valid == 1:
        return arr[:, valid_cols], False
    if n_valid == 2:
        sub = arr[:, valid_cols]
        if np.ptp(sub[:, 1]) == 0.0 and np.ptp(sub[:, 0]) > 0.0:
            return sub[:, 0:1], False
        if np.ptp(sub[:, 0]) == 0.0 and np.ptp(sub[:, 1]) > 0.0:
            return sub[:, 1:2], False
        return sub, True
    raise ValueError(f"Expected 1D or 2D coordinates, got {n_valid} finite columns")


def _optimize_group(
    *,
    nu: npt.NDArray[np.float64],
    factor: npt.NDArray[np.float64],
    block_slices: list[npt.NDArray[np.intp]],
    c_g: npt.NDArray[np.float64],
    is_2d: bool,
    w_graphs: list[sp.csc_array],
    nll_diag: float,
) -> tuple[float, float, float]:
    """Optimize ``(phi, eta)`` for one sparse precision-plus-nugget group."""

    def eval_nll(phi_val: float, eta_val: float) -> float:
        if eta_val <= 0.0 or phi_val <= 0.0:
            return nll_diag
        q_list: list[sp.csc_array] = []
        ld_list: list[float] = []
        for b_i, sl in enumerate(block_slices):
            if is_2d:
                q_b, ld_b = spatial_gmrf_precision(w_graphs[b_i], phi_val)
            else:
                q_b, ld_b, _ = ar1_tridiagonal_precision(c_g[sl], phi_val)
            q_list.append(q_b)
            ld_list.append(ld_b)
        return sparse_precision_marginal_nll(
            nu, factor, q_list, ld_list, block_slices, eta=eta_val
        )

    best_nll = nll_diag
    best_phi, best_eta = 0.0, 0.0
    for p0 in (0.3, 0.65, 0.88, 0.97):
        for e0 in (0.25, 0.60, 0.88):
            val = eval_nll(p0, e0)
            if val < best_nll:
                best_nll = val
                best_phi, best_eta = p0, e0

    x0 = np.array([max(best_phi, 0.1), max(best_eta, 0.1)], dtype=np.float64)
    res = minimize(
        lambda x: eval_nll(float(x[0]), float(x[1])),
        x0=x0,
        bounds=[(1e-3, PHI_MAX), (0.0, ETA_MAX)],
        method="L-BFGS-B",
    )
    if np.isfinite(res.fun) and float(res.fun) < best_nll:
        best_nll = float(res.fun)
        raw_phi, raw_eta = float(res.x[0]), float(res.x[1])
    else:
        raw_phi, raw_eta = best_phi, best_eta

    if raw_phi < 1e-4 or raw_eta < 1e-4:
        return best_nll, 0.0, 0.0
    return best_nll, raw_phi, raw_eta


def _resolve_all_group_coordinates(
    coords: npt.NDArray[np.float64],
    groups: npt.NDArray[Any],
) -> list[tuple[Any, npt.NDArray[np.intp], npt.NDArray[np.float64] | None, bool]]:
    """Validate and resolve 1D/2D coordinates for every fitted group upfront."""
    resolved: list[
        tuple[Any, npt.NDArray[np.intp], npt.NDArray[np.float64] | None, bool]
    ] = []
    for raw_group in np.unique(groups):
        group_key = raw_group.item() if hasattr(raw_group, "item") else raw_group
        g_idx = np.flatnonzero(groups == raw_group)
        try:
            c_g, is_2d = _resolve_group_coordinates(coords[g_idx])
        except ValueError as err:
            raise ValueError(f"Fitted group {group_key!r}: {err}.") from err
        resolved.append((group_key, g_idx, c_g, is_2d))
    return resolved


def _validate_precision_config(config: ObservationErrorConfig) -> None:
    """Validate EnIF-specific coordinate constraints on an ObservationErrorConfig."""
    groups = config.block_ids if config.param_groups is None else config.param_groups
    _resolve_all_group_coordinates(
        config.coordinates.astype(np.float64, copy=False),
        groups,
    )


def estimate_observation_precision(
    *,
    Y: npt.NDArray[np.floating],
    observations: npt.NDArray[np.floating],
    covariance: npt.NDArray[np.floating],
    block_ids: npt.NDArray[Any],
    coordinates: npt.NDArray[np.floating],
    param_groups: npt.NDArray[Any] | None = None,
) -> SparseObservationPrecision:
    r"""Estimate a PIER structured block-sparse observation-error precision model.

    Implements Section 5.4 (Eqs. (5.9)--(5.13)) of :cite:t:`curic2026correlated`
    with prescribed marginal variances held fixed (:math:`s^2 = 1`) and an
    independent measurement nugget (:math:`\eta \le 0.95`). Uses 1D tridiagonal
    AR(1) blocks for 1D coordinates and 2D second-order pruned Delaunay SPDE
    GMRF blocks for 2D coordinates, reverting each fitted group to the
    prescribed diagonal baseline unless :math:`\Delta\mathrm{NLL} > \log m_g`
    passes the BIC gate.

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
        Observation times or horizontal spatial positions of shape
        ``(num_observations,)`` or ``(num_observations, 2)``. Use ``np.nan`` in
        the second column for 1D blocks when mixing 1D and 2D blocks.
    param_groups : np.ndarray or None, optional
        Optional fitted-group labels sharing ``(phi, eta)`` across independent
        blocks. Defaults to ``block_ids``.

    Returns
    -------
    SparseObservationPrecision
        PIER structured sparse observation-error precision model and fit
        summaries.
    """
    resp, obs, cov_1d, _, blocks, groups, coords = _validate_estimation_inputs(
        Y=Y,
        observations=observations,
        covariance=covariance,
        block_ids=block_ids,
        coordinates=coordinates,
        param_groups=param_groups,
    )
    m, n_real = resp.shape
    resolved_groups = _resolve_all_group_coordinates(coords, groups)

    sig = np.sqrt(cov_1d)
    nugget_var = np.zeros(m, dtype=np.float64)
    correlated_var = np.zeros(m, dtype=np.float64)
    q_blocks_full: list[tuple[npt.NDArray[np.intp], sp.csc_array]] = []
    fits: list[PrecisionBlockFit] = []

    # Each fitted group shares (phi, eta) and one BIC gate. Within a group,
    # block_ids keeps Q_corr block-diagonal with per-block 1D chains or 2D meshes.
    for group_key, g_idx, c_g, is_2d in resolved_groups:
        m_g = len(g_idx)
        y_g = resp[g_idx]
        d_g = obs[g_idx]
        s_g = sig[g_idx]
        b_g = blocks[g_idx]

        mean_y = y_g.mean(axis=1)
        nu = (d_g - mean_y) / s_g
        anomalies = (y_g - mean_y[:, None]) / (s_g[:, None] * np.sqrt(n_real - 1))
        factor = _thin_response_factor(anomalies)

        unique_blocks = np.unique(b_g)
        block_slices = [np.flatnonzero(b_g == blk) for blk in unique_blocks]
        max_block = max(len(sl) for sl in block_slices)

        nll_diag = sparse_precision_marginal_nll(
            nu, factor, [], [], block_slices, eta=0.0
        )
        bic_threshold = float(np.log(max(m_g, 2)))

        if c_g is None or max_block < 2:
            nugget_var[g_idx] = cov_1d[g_idx]
            fits.append(
                PrecisionBlockFit(
                    group=group_key,
                    observations=m_g,
                    blocks=len(unique_blocks),
                    phi=0.0,
                    eta=0.0,
                    effective_length=float("nan") if is_2d else 0.0,
                    nll_diagonal=nll_diag,
                    nll_fitted=nll_diag,
                    bic_threshold=bic_threshold,
                    gated_to_diagonal=True,
                )
            )
            continue

        w_graphs = (
            [build_spatial_gmrf_graph(c_g[sl]) for sl in block_slices] if is_2d else []
        )
        best_nll, raw_phi, raw_eta = _optimize_group(
            nu=nu,
            factor=factor,
            block_slices=block_slices,
            c_g=c_g,
            is_2d=is_2d,
            w_graphs=w_graphs,
            nll_diag=nll_diag,
        )

        gain = nll_diag - best_nll
        gated = bool(gain <= bic_threshold)
        phi_use = 0.0 if gated else raw_phi
        eta_use = 0.0 if gated else raw_eta

        eff_lengths: list[float] = []
        for b_i, sl in enumerate(block_slices):
            full_idx = g_idx[sl]
            if phi_use == 0.0 or eta_use == 0.0:
                nugget_var[full_idx] = cov_1d[full_idx]
                if not is_2d:
                    eff_lengths.append(0.0)
                continue

            if is_2d:
                q_b, _ = spatial_gmrf_precision(w_graphs[b_i], phi_use)
            else:
                q_b, _, ell_b = ar1_tridiagonal_precision(c_g[sl], phi_use)
                eff_lengths.append(ell_b)

            nugget_var[full_idx] = (1.0 - eta_use) * cov_1d[full_idx]
            correlated_var[full_idx] = eta_use * cov_1d[full_idx]
            q_blocks_full.append((full_idx, q_b))

        fit_entry = PrecisionBlockFit(
            group=group_key,
            observations=m_g,
            blocks=len(unique_blocks),
            phi=phi_use,
            eta=eta_use,
            effective_length=(
                float(np.mean(eff_lengths)) if eff_lengths else float("nan")
            ),
            nll_diagonal=nll_diag,
            nll_fitted=best_nll,
            bic_threshold=bic_threshold,
            gated_to_diagonal=gated,
        )
        fits.append(fit_entry)
        logger.info(
            "Observation precision group %s (m=%d, blocks=%d): "
            "phi=%.4f, eta=%.4f, delta_nll=%.2f, bic=%.2f, gated=%s",
            group_key,
            m_g,
            len(unique_blocks),
            phi_use,
            eta_use,
            gain,
            bic_threshold,
            gated,
        )

    q_rows: list[npt.NDArray[np.intp]] = []
    q_cols: list[npt.NDArray[np.intp]] = []
    q_vals: list[npt.NDArray[np.float64]] = []
    assigned = np.zeros(m, dtype=bool)
    for full_idx, q_b in q_blocks_full:
        q_coo = q_b.tocoo()
        q_rows.append(full_idx[q_coo.row])
        q_cols.append(full_idx[q_coo.col])
        q_vals.append(q_coo.data.astype(np.float64, copy=False))
        assigned[full_idx] = True
    unassigned = np.flatnonzero(~assigned)
    if unassigned.size > 0:
        q_rows.append(unassigned)
        q_cols.append(unassigned)
        q_vals.append(np.ones(len(unassigned), dtype=np.float64))

    q_correlated = sp.csc_array(
        (np.concatenate(q_vals), (np.concatenate(q_rows), np.concatenate(q_cols))),
        shape=(m, m),
    )
    return SparseObservationPrecision(
        nugget_var=nugget_var,
        correlated_var=correlated_var,
        q_correlated=q_correlated,
        fits=tuple(fits),
    )


class SparseObservationPrecisionOperator:
    r"""Apply :math:`(\alpha\mathbf{R} + \mathbf{C}_r)^{-1}` matrix-free (Eq. (5.14)).

    Writing :math:`\mathbf{R} = \mathbf{D}_{\mathrm{nug}} + \mathbf{W}
    \mathbf{Q}_{\mathrm{corr}}^{-1}\mathbf{W}` with
    :math:`\mathbf{W} = \operatorname{diag}(\text{correlated\_var}^{1/2})`, let
    :math:`\mathbf{D} = \alpha\mathbf{D}_{\mathrm{nug}} + \mathbf{C}_r \ge
    \mathbf{0}`, :math:`\widetilde{\mathbf{D}} = \mathbf{W}^{-1}\mathbf{D}
    \mathbf{W}^{-1}`, :math:`a_i = (1 + \widetilde{D}_{ii}/\alpha)^{-1}`, and
    :math:`b_i = 1 - a_i`. Then Eq. (5.14) of :cite:t:`curic2026correlated` gives:

    .. math::

        \mathbf{\Lambda}_{\varepsilon+r}
        = \bigl(\mathbf{D} + \alpha\mathbf{W}
          \mathbf{Q}_{\mathrm{corr}}^{-1}\mathbf{W}\bigr)^{-1}
        = \alpha^{-1}\mathbf{W}^{-1}\mathbf{D}_a
          \bigl(\mathbf{D}_a + \mathbf{Q}_{\mathrm{corr}}\mathbf{D}_b\bigr)^{-1}
          \mathbf{Q}_{\mathrm{corr}}\mathbf{W}^{-1}.

    Each connected correlated block is factored once at construction and reused
    across subsequent evaluations.
    """

    def __init__(
        self,
        model: SparseObservationPrecision,
        *,
        alpha: float = 1.0,
        residual_var: npt.NDArray[np.floating] | None = None,
    ) -> None:
        if not isinstance(model, SparseObservationPrecision):
            raise TypeError(
                "Argument `model` must be a SparseObservationPrecision instance."
            )
        if isinstance(alpha, bool) or not isinstance(
            alpha, (int, float, np.integer, np.floating)
        ):
            raise TypeError("Argument `alpha` must be a real number.")
        alpha_val = float(alpha)
        if not np.isfinite(alpha_val) or alpha_val <= 0.0:
            raise ValueError(
                f"Argument `alpha` must be finite and strictly positive, got {alpha}."
            )

        m = model.num_observations
        res_v = (
            np.zeros(m, dtype=np.float64)
            if residual_var is None
            else np.asarray(residual_var, dtype=np.float64)
        )
        if res_v.shape != (m,):
            raise ValueError(f"residual_var must have shape ({m},), got {res_v.shape}")
        if not np.all(np.isfinite(res_v)) or np.any(res_v < 0.0):
            raise ValueError("residual_var entries must be finite and nonnegative")

        self.m = m
        self.alpha = alpha_val
        self.diag_var = self.alpha * model.nugget_var + res_v
        self.correlated_var = model.correlated_var

        self._diag_idx = np.flatnonzero(self.correlated_var == 0.0)
        self._inv_d_only = (
            1.0 / self.diag_var[self._diag_idx]
            if self._diag_idx.size > 0
            else np.empty(0, dtype=np.float64)
        )

        # Factor each connected correlated block once for reuse across calls
        self._blocks: list[
            tuple[
                npt.NDArray[np.intp],
                npt.NDArray[np.float64],
                npt.NDArray[np.float64],
                sp.csc_array,
                spla.SuperLU,
            ]
        ] = []
        corr_idx = np.flatnonzero(self.correlated_var > 0.0)
        if corr_idx.size > 0:
            q_sub = model.q_correlated[corr_idx][:, corr_idx].tocsc()
            n_comp, labels = connected_components(q_sub, directed=False)
            for comp in range(n_comp):
                local = np.flatnonzero(labels == comp)
                obs_idx = corr_idx[local]
                var_b = self.correlated_var[obs_idx]
                inv_w_b = 1.0 / np.sqrt(var_b)
                ratio_b = (self.diag_var[obs_idx] / var_b) / self.alpha
                a_b = 1.0 / (1.0 + ratio_b)
                b_b = ratio_b * a_b
                q_b = q_sub[local][:, local].tocsc()
                g_b = (
                    sp.diags_array(a_b, format="csc")
                    + q_b @ sp.diags_array(b_b, format="csc")
                ).tocsc()
                self._blocks.append(
                    (obs_idx, inv_w_b, a_b / self.alpha, q_b, spla.splu(g_b))
                )

    def apply(self, vec: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
        r"""Apply :math:`\mathbf{\Lambda}_{\varepsilon+r}` via Eq. (5.14)."""
        arr = np.asarray(vec, dtype=np.float64)
        if arr.ndim not in (1, 2):
            raise ValueError(
                f"Argument `vec` must be a 1D or 2D array, got {arr.ndim}D."
            )
        if arr.shape[0] != self.m:
            raise ValueError(
                f"Argument `vec` must have {self.m} rows, got {arr.shape[0]}."
            )
        is_1d = arr.ndim == 1
        rhs = arr[:, None] if is_1d else arr
        out = np.empty_like(rhs, dtype=np.float64)
        if self._diag_idx.size > 0:
            out[self._diag_idx] = self._inv_d_only[:, None] * rhs[self._diag_idx]
        for obs_idx, inv_w_b, a_over_alpha_b, q_b, lu_b in self._blocks:
            scaled = inv_w_b[:, None] * rhs[obs_idx]
            solved = lu_b.solve(q_b @ scaled)
            out[obs_idx] = (inv_w_b * a_over_alpha_b)[:, None] * solved
        return out[:, 0] if is_1d else out

    def diagonal_precision_approx(self) -> npt.NDArray[np.float64]:
        """Return positive diagonal precision estimate for Jacobi CG preconditioning."""
        total_var = self.diag_var + self.alpha * self.correlated_var
        return np.asarray(1.0 / np.maximum(total_var, 1e-12), dtype=np.float64)

    def quadratic_form_with(self, H: sp.sparray) -> sp.csc_array:
        """Compute ``H.T @ Lambda_{eps+r} @ H`` as a sparse CSC array."""
        if not isinstance(H, sp.sparray):
            raise TypeError("Argument `H` must be a SciPy sparse array.")
        h_csc = H.tocsc()
        if h_csc.ndim != 2 or h_csc.shape[0] != self.m:
            raise ValueError(
                f"Argument `H` must be a 2D array with {self.m} rows, "
                f"got shape {h_csc.shape}."
            )
        p = h_csc.shape[1]
        result = sp.csc_array((p, p), dtype=np.float64)

        if self._diag_idx.size > 0:
            h_d = h_csc[self._diag_idx, :]
            result = (
                result + h_d.T @ sp.diags_array(self._inv_d_only, format="csc") @ h_d
            ).tocsc()

        for obs_idx, inv_w_b, a_over_alpha_b, q_b, lu_b in self._blocks:
            h_b = h_csc[obs_idx, :]
            active_cols = np.unique(h_b.tocoo().col)
            if active_cols.size == 0:
                continue
            h_sub = h_b[:, active_cols].toarray().astype(np.float64, copy=False)
            scaled = inv_w_b[:, None] * h_sub
            solved = lu_b.solve(q_b @ scaled)
            p_h = (inv_w_b * a_over_alpha_b)[:, None] * solved
            gram_b = h_sub.T @ p_h
            gram_b = 0.5 * (gram_b + gram_b.T)
            rows = np.repeat(active_cols, active_cols.size)
            cols = np.tile(active_cols, active_cols.size)
            result = (
                result + sp.csc_array((gram_b.ravel(), (rows, cols)), shape=(p, p))
            ).tocsc()

        return result


if __name__ == "__main__":
    import pytest

    pytest.main(args=[__file__, "--doctest-modules", "-v"])
