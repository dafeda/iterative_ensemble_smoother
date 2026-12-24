"""Unit and integration tests for PIER structured ES-MDA covariance estimation."""

from __future__ import annotations

import numpy as np
import pytest

from iterative_ensemble_smoother import (
    ESMDA,
    AdaptiveESMDA,
    LocalizedESMDA,
    ObservationErrorConfig,
)
from iterative_ensemble_smoother.esmda_adaptive import TaperedAdaptiveESMDA
from iterative_ensemble_smoother.esmda_covariance_estimation import (
    estimate_observation_covariance,
    marginal_nll,
    nugget_exponential_correlation,
    pairwise_distances,
)


def _make_block_cov(
    diag_var: np.ndarray,
    block_ids: np.ndarray,
    coords: np.ndarray,
    params: dict[int | str, tuple[float, float]],
) -> np.ndarray:
    m = len(diag_var)
    sig = np.sqrt(diag_var)
    cov = np.zeros((m, m), dtype=np.float64)
    for blk in np.unique(block_ids):
        idx = np.flatnonzero(block_ids == blk)
        eta, ell = params[blk.item() if hasattr(blk, "item") else blk]
        corr = nugget_exponential_correlation(pairwise_distances(coords[idx]), eta, ell)
        cov[np.ix_(idx, idx)] = np.outer(sig[idx], sig[idx]) * corr
    return cov


def test_marginal_nll_matches_dense_reference():
    rng = np.random.default_rng(123)
    m1, m2, n = 14, 10, 18
    m = m1 + m2
    coords1 = np.linspace(0.0, 1.0, m1)
    coords2 = np.column_stack((rng.uniform(0.0, 2.0, m2), rng.uniform(0.0, 2.0, m2)))
    slices = [np.arange(m1, dtype=np.intp), np.arange(m1, m, dtype=np.intp)]
    dists = [pairwise_distances(coords1), pairwise_distances(coords2)]
    yc = rng.standard_normal((m, n)) / np.sqrt(n - 1)
    yc -= yc.mean(axis=1, keepdims=True)
    nu = rng.standard_normal(m)
    eta, ell = 0.65, 0.25

    r_dense = np.zeros((m, m))
    for idx, dist in zip(slices, dists, strict=True):
        r_dense[np.ix_(idx, idx)] = nugget_exponential_correlation(dist, eta, ell)
    s_dense = yc @ yc.T + r_dense
    sign, logdet = np.linalg.slogdet(s_dense)
    assert sign > 0
    nll_dense = 0.5 * (logdet + float(nu @ np.linalg.solve(s_dense, nu)))

    u, sv, _ = np.linalg.svd(yc, full_matrices=False)
    factor = u[:, sv > 1e-12 * sv[0]] * sv[sv > 1e-12 * sv[0]][None, :]
    nll = marginal_nll(nu, factor, slices, dists, eta, ell)
    assert nll == pytest.approx(nll_dense, rel=1e-12, abs=1e-12)


def test_estimate_covariance_bic_gates_independent_and_detects_correlated():
    rng = np.random.default_rng(2026)
    m, n = 160, 40
    coords = np.linspace(0.0, 1.0, m)
    diag_var = np.full(m, 4.0)
    blocks = np.zeros(m, dtype=int)
    basis = np.column_stack([np.cos(np.pi * k * coords) for k in range(1, 5)])
    Y = basis @ rng.standard_normal((4, n))
    truth_y = basis @ rng.standard_normal(4)

    obs_indep = truth_y + np.sqrt(diag_var) * rng.standard_normal(m)
    res_indep = estimate_observation_covariance(
        Y=Y,
        observations=obs_indep,
        covariance=diag_var,
        block_ids=blocks,
        coordinates=coords,
    )
    assert res_indep.is_diagonal
    assert res_indep.fits[0].gated_to_diagonal
    assert res_indep.fits[0].eta == 0.0
    np.testing.assert_allclose(res_indep.covariance, np.diag(diag_var))

    true_cov = _make_block_cov(diag_var, blocks, coords, {0: (0.85, 0.12)})
    obs_corr = truth_y + np.linalg.cholesky(true_cov) @ rng.standard_normal(m)
    res_corr = estimate_observation_covariance(
        Y=Y,
        observations=obs_corr,
        covariance=diag_var,
        block_ids=blocks,
        coordinates=coords,
    )
    fit = res_corr.fits[0]
    assert not res_corr.is_diagonal
    assert not fit.gated_to_diagonal
    assert fit.eta > 0.5
    assert 0.03 < fit.length_scale < 0.5
    np.testing.assert_allclose(np.diag(res_corr.covariance), diag_var)


def test_parameter_sharing_across_multiple_independent_blocks():
    rng = np.random.default_rng(77)
    n_blocks, per_block, n = 4, 30, 50
    m = n_blocks * per_block
    coords = np.tile(np.linspace(0.0, 1.0, per_block), n_blocks)
    block_ids = np.repeat([f"well_{i}" for i in range(n_blocks)], per_block)
    param_groups = np.full(m, "WWCT")
    diag_var = np.full(m, 1.5)

    basis = np.column_stack([np.ones(m), coords])
    Y = basis @ rng.standard_normal((2, n))
    truth_y = basis @ rng.standard_normal(2)
    true_cov = _make_block_cov(
        diag_var,
        block_ids,
        coords,
        {f"well_{i}": (0.8, 0.15) for i in range(n_blocks)},
    )
    obs = truth_y + np.linalg.cholesky(true_cov) @ rng.standard_normal(m)

    res = estimate_observation_covariance(
        Y=Y,
        observations=obs,
        covariance=diag_var,
        block_ids=block_ids,
        coordinates=coords,
        param_groups=param_groups,
    )
    assert len(res.fits) == 1
    assert res.fits[0].blocks == n_blocks
    assert not res.fits[0].gated_to_diagonal
    assert res.fits[0].eta > 0.4
    assert np.all(res.covariance[:per_block, per_block:] == 0.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_esmda_integrated_covariance_matches_standalone_and_stays_fixed(dtype):
    rng = np.random.default_rng(19)
    n_params, m, n_ens = 12, 60, 40
    coords = np.linspace(0.0, 1.0, m)
    blocks = np.array(["A"] * 30 + ["B"] * 30)
    H = rng.normal(scale=0.3, size=(m, n_params))
    X_prior = rng.normal(size=(n_params, n_ens)).astype(dtype)
    diag_var = np.full(m, 1.0, dtype=dtype)

    true_cov = _make_block_cov(
        diag_var.astype(np.float64),
        blocks,
        coords,
        {"A": (0.85, 0.15), "B": (0.0, 1.0)},
    )
    x_true = rng.normal(size=n_params)
    obs = (H @ x_true + np.linalg.cholesky(true_cov) @ rng.standard_normal(m)).astype(
        dtype
    )

    def forward(X):
        return (H @ X).astype(dtype)

    cfg = ObservationErrorConfig(block_ids=blocks, coordinates=coords)
    esmda_int = ESMDA(
        covariance=diag_var,
        observations=obs,
        alpha=3,
        seed=5,
        observation_error_config=cfg,
    )
    X_int = X_prior.copy()
    c_d_after_iter0 = None
    for step in range(esmda_int.num_assimilations()):
        esmda_int.prepare_assimilation(Y=forward(X_int))
        if step == 0:
            c_d_after_iter0 = esmda_int.C_D.copy()
        else:
            np.testing.assert_array_equal(esmda_int.C_D, c_d_after_iter0)
        X_int = esmda_int.assimilate_batch(X=X_int)

    assert X_int.dtype == dtype
    assert esmda_int.covariance_fit_result is not None
    assert not esmda_int.covariance_fit_result.fits[0].gated_to_diagonal

    standalone = estimate_observation_covariance(
        Y=forward(X_prior),
        observations=obs,
        covariance=diag_var,
        block_ids=blocks,
        coordinates=coords,
    )
    esmda_ext = ESMDA(
        covariance=standalone.covariance,
        observations=obs,
        alpha=3,
        seed=5,
    )
    X_ext = X_prior.copy()
    for _ in range(esmda_ext.num_assimilations()):
        esmda_ext.prepare_assimilation(Y=forward(X_ext))
        X_ext = esmda_ext.assimilate_batch(X=X_ext)

    np.testing.assert_allclose(X_int, X_ext, rtol=1e-5, atol=1e-5)


def test_localized_esmda_supports_and_adaptive_esmda_rejects_config():
    rng = np.random.default_rng(31)
    n_params, m, n_ens = 10, 40, 35
    coords = np.linspace(0.0, 1.0, m)
    blocks = np.zeros(m, dtype=int)
    H = rng.normal(scale=0.3, size=(m, n_params))
    X_prior = rng.normal(size=(n_params, n_ens))
    diag_var = np.ones(m)
    true_cov = _make_block_cov(diag_var, blocks, coords, {0: (0.85, 0.15)})
    obs = H @ rng.normal(size=n_params) + np.linalg.cholesky(
        true_cov
    ) @ rng.standard_normal(m)
    cfg = ObservationErrorConfig(block_ids=blocks, coordinates=coords)

    esmda = ESMDA(
        covariance=diag_var,
        observations=obs,
        alpha=2,
        seed=11,
        observation_error_config=cfg,
    )
    localized = LocalizedESMDA(
        covariance=diag_var,
        observations=obs,
        alpha=2,
        seed=11,
        observation_error_config=cfg,
    )
    with pytest.raises(NotImplementedError, match="AdaptiveESMDA"):
        AdaptiveESMDA(
            covariance=diag_var,
            observations=obs,
            alpha=2,
            seed=11,
            observation_error_config=cfg,
        )
    with pytest.raises(NotImplementedError, match="TaperedAdaptiveESMDA"):
        TaperedAdaptiveESMDA(
            covariance=diag_var,
            observations=obs,
            alpha=2,
            seed=11,
            observation_error_config=cfg,
        )

    X_e, X_l = X_prior.copy(), X_prior.copy()
    for _ in range(2):
        esmda.prepare_assimilation(Y=H @ X_e, truncation=1.0)
        X_e = esmda.assimilate_batch(X=X_e)

        localized.prepare_assimilation(Y=H @ X_l, truncation=1.0)
        X_l = localized.assimilate_batch(X=X_l, localization_callback="identity")

    np.testing.assert_allclose(X_l, X_e, rtol=1e-10, atol=1e-10)


def test_observation_error_config_validation_errors():
    valid_blocks = np.array([0, 0, 1])
    valid_coords = np.array([0.0, 1.0, 2.0])

    # Valid float32 coordinates and NaN sentinel for mixed 1D/2D layouts succeed
    ObservationErrorConfig(
        block_ids=valid_blocks, coordinates=np.arange(3, dtype=np.float32)
    )
    mixed_coords = np.array([[0.0, np.nan], [1.0, np.nan], [2.0, 3.0]])
    ObservationErrorConfig(block_ids=valid_blocks, coordinates=mixed_coords)

    with pytest.raises(TypeError, match="block_ids"):
        ObservationErrorConfig(block_ids=[0, 0, 1], coordinates=valid_coords)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="block_ids"):
        ObservationErrorConfig(
            block_ids=np.zeros((3, 1), dtype=int), coordinates=valid_coords
        )
    with pytest.raises(ValueError, match="nonempty"):
        ObservationErrorConfig(
            block_ids=np.empty(0, dtype=int), coordinates=np.empty(0)
        )

    with pytest.raises(TypeError, match="coordinates"):
        ObservationErrorConfig(block_ids=valid_blocks, coordinates=[0.0, 1.0, 2.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="coordinates"):
        ObservationErrorConfig(block_ids=valid_blocks, coordinates=np.zeros((3, 2, 1)))
    with pytest.raises(TypeError, match="floating dtype"):
        ObservationErrorConfig(block_ids=valid_blocks, coordinates=np.arange(3))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="floating dtype"):
        ObservationErrorConfig(
            block_ids=valid_blocks, coordinates=np.array(["a", "b", "c"])
        )
    with pytest.raises(TypeError, match="floating dtype"):
        ObservationErrorConfig(
            block_ids=valid_blocks, coordinates=np.array([True, False, True])
        )
    with pytest.raises(ValueError, match="at least one column"):
        ObservationErrorConfig(block_ids=valid_blocks, coordinates=np.empty((3, 0)))
    with pytest.raises(ValueError, match="must match"):
        ObservationErrorConfig(block_ids=valid_blocks, coordinates=np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="infinite"):
        ObservationErrorConfig(
            block_ids=valid_blocks, coordinates=np.array([0.0, np.inf, 2.0])
        )

    with pytest.raises(TypeError, match="param_groups"):
        ObservationErrorConfig(
            block_ids=valid_blocks,
            coordinates=valid_coords,
            param_groups=["g", "g", "g"],  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError, match="param_groups"):
        ObservationErrorConfig(
            block_ids=valid_blocks,
            coordinates=valid_coords,
            param_groups=np.zeros((3, 1), dtype=int),
        )
    with pytest.raises(ValueError, match="must match"):
        ObservationErrorConfig(
            block_ids=valid_blocks,
            coordinates=valid_coords,
            param_groups=np.array(["g", "g"]),
        )
    with pytest.raises(ValueError, match="well_1"):
        ObservationErrorConfig(
            block_ids=np.array(["well_1", "well_1", "well_2"]),
            coordinates=valid_coords,
            param_groups=np.array(["grp_a", "grp_b", "grp_b"]),
        )


def test_esmda_observation_error_config_validation_errors():
    obs = np.array([1.0, 2.0, 3.0])
    cfg = ObservationErrorConfig(
        block_ids=np.array([0, 0, 0]),
        coordinates=np.array([0.0, 1.0, 2.0]),
    )
    with pytest.raises(TypeError, match="ObservationErrorConfig"):
        ESMDA(
            np.ones(3),
            obs,
            observation_error_config={"block_ids": cfg.block_ids},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="1D array"):
        ESMDA(np.eye(3), obs, observation_error_config=cfg)

    bad_cfg = ObservationErrorConfig(
        block_ids=np.array([0, 0]),
        coordinates=np.array([0.0, 1.0]),
    )
    with pytest.raises(ValueError, match="must match"):
        ESMDA(np.ones(3), obs, observation_error_config=bad_cfg)


def test_estimate_observation_covariance_validation_errors():
    Y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    obs = np.array([1.0, 2.0, 3.0])
    cov = np.ones(3)
    blocks = np.array([0, 0, 0])
    coords = np.array([0.0, 1.0, 2.0])

    bad_Y = Y.copy()
    bad_Y[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        estimate_observation_covariance(
            Y=bad_Y,
            observations=obs,
            covariance=cov,
            block_ids=blocks,
            coordinates=coords,
        )
    with pytest.raises(ValueError, match="finite"):
        estimate_observation_covariance(
            Y=Y,
            observations=np.array([1.0, np.inf, 3.0]),
            covariance=cov,
            block_ids=blocks,
            coordinates=coords,
        )
    with pytest.raises(ValueError, match="finite"):
        estimate_observation_covariance(
            Y=Y,
            observations=obs,
            covariance=np.array([1.0, np.inf, 1.0]),
            block_ids=blocks,
            coordinates=coords,
        )
    with pytest.raises(ValueError, match="finite"):
        estimate_observation_covariance(
            Y=Y,
            observations=obs,
            covariance=np.array([1.0, np.nan, 1.0]),
            block_ids=blocks,
            coordinates=coords,
        )
    with pytest.raises(ValueError, match="at least two"):
        estimate_observation_covariance(
            Y=Y[:, :1],
            observations=obs,
            covariance=cov,
            block_ids=blocks,
            coordinates=coords,
        )
    with pytest.raises(TypeError, match="coordinates"):
        estimate_observation_covariance(
            Y=Y,
            observations=obs,
            covariance=cov,
            block_ids=blocks,
            coordinates=np.zeros((3, 2, 1)),
        )
