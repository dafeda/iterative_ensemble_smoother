"""Unit and integration tests for PIER structured EnIF sparse observation precision."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from iterative_ensemble_smoother import (
    EnIF,
    ObservationErrorConfig,
)
from iterative_ensemble_smoother.enif_observation_precision import (
    SparseObservationPrecision,
    SparseObservationPrecisionOperator,
    ar1_tridiagonal_precision,
    build_spatial_gmrf_graph,
    estimate_observation_precision,
    sparse_precision_marginal_nll,
    spatial_gmrf_precision,
)
from iterative_ensemble_smoother.esmda_covariance_estimation import (
    marginal_nll,
    pairwise_distances,
)


def _dense_covariance(model: SparseObservationPrecision) -> np.ndarray:
    """Materialize dense R for small test-only reference comparisons."""
    scale = np.sqrt(model.correlated_var)
    q_inv = np.linalg.inv(model.q_correlated.toarray())
    cov = np.diag(model.nugget_var) + np.outer(scale, scale) * q_inv
    return 0.5 * (cov + cov.T)


def test_ar1_tridiagonal_precision_matches_exact_exponential_inverse():
    coords = np.array([0.0, 2.5, 0.4, 1.1, 4.0, 1.9, 3.2])
    phi = 0.72
    q, logdet, ell = ar1_tridiagonal_precision(coords, phi)

    dist = pairwise_distances(coords)
    q_dense = np.linalg.inv(np.exp(-dist / ell))

    np.testing.assert_allclose(q.toarray(), q_dense, rtol=1e-11, atol=1e-11)
    sign, ld_dense = np.linalg.slogdet(q_dense)
    assert sign == 1.0
    assert logdet == pytest.approx(ld_dense, rel=1e-11, abs=1e-11)

    q_s, _, _ = ar1_tridiagonal_precision(np.sort(coords), phi)
    assert q_s.nnz == 3 * len(coords) - 2
    np.testing.assert_allclose(np.diag(np.linalg.inv(q_s.toarray())), 1.0, atol=1e-12)


def test_sparse_nll_matches_dense_for_1d_and_2d_nugget_models():
    rng = np.random.default_rng(17)
    m, r = 20, 4
    coords = np.sort(rng.uniform(0.0, 10.0, size=m))
    factor = rng.standard_normal((m, r)) * 0.4
    nu = rng.standard_normal(m)
    phi, eta = 0.78, 0.70

    q_1d, ld_1d, ell = ar1_tridiagonal_precision(coords, phi)
    nll_sparse = sparse_precision_marginal_nll(
        nu, factor, [q_1d], [ld_1d], [np.arange(m, dtype=np.intp)], eta=eta
    )
    nll_dense = marginal_nll(
        nu,
        factor,
        [np.arange(m, dtype=np.intp)],
        [pairwise_distances(coords)],
        eta,
        ell,
    )
    assert nll_sparse == pytest.approx(nll_dense, rel=1e-11, abs=1e-11)

    # 2D second-order SPDE GMRF + nugget
    gx, gy = np.meshgrid(np.arange(6) * 100.0, np.arange(6) * 100.0)
    coords_2d = np.column_stack([gx.ravel(), gy.ravel()])
    m2 = len(coords_2d)
    w_norm = build_spatial_gmrf_graph(coords_2d)
    q_2d, ld_2d = spatial_gmrf_precision(w_norm, 0.8)
    q_inv = np.linalg.inv(q_2d.toarray())
    assert np.mean(np.diag(q_inv)) == pytest.approx(1.0, rel=1e-12)

    factor2 = rng.standard_normal((m2, 5)) * 0.3
    nu2 = rng.standard_normal(m2)
    nll_2d = sparse_precision_marginal_nll(
        nu2, factor2, [q_2d], [ld_2d], [np.arange(m2, dtype=np.intp)], eta=0.75
    )
    s_mat = factor2 @ factor2.T + 0.25 * np.eye(m2) + 0.75 * q_inv
    nll_exact = 0.5 * (
        np.linalg.slogdet(s_mat)[1] + float(nu2 @ np.linalg.solve(s_mat, nu2))
    )
    assert nll_2d == pytest.approx(nll_exact, rel=1e-11, abs=1e-11)

    # Collinear 2D points fall back cleanly without QhullError
    collinear = np.column_stack([np.linspace(0.0, 500.0, 10), np.zeros(10)])
    w_col = build_spatial_gmrf_graph(collinear)
    assert w_col.shape == (10, 10)
    assert w_col.nnz == 18


def test_sparse_observation_operator_and_perturbations_match_dense():
    rng = np.random.default_rng(41)
    m = 18
    coords = np.linspace(0.0, 1.0, m)
    diag_var = rng.uniform(0.04, 2.25, size=m)
    q1, _, _ = ar1_tridiagonal_precision(coords[:10], 0.8)
    q2, _, _ = ar1_tridiagonal_precision(coords[10:], 0.6)
    q_full = sp.block_diag([q1, q2], format="csc")

    model = SparseObservationPrecision(
        nugget_var=0.3 * diag_var,
        correlated_var=0.7 * diag_var,
        q_correlated=q_full,
    )
    r_dense = _dense_covariance(model)
    alpha = 2.5
    res_var = rng.uniform(0.05, 0.3, size=m)
    mixed_var = res_var.copy()
    mixed_var[:4] = 0.0
    mixed_var[-3:] = 1e6

    for rv in (None, res_var, mixed_var):
        op = SparseObservationPrecisionOperator(model, alpha=alpha, residual_var=rv)
        expected = np.linalg.inv(
            alpha * r_dense + (np.diag(rv) if rv is not None else 0.0)
        )
        v = rng.standard_normal((m, 4))
        np.testing.assert_allclose(op.apply(v), expected @ v, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(
            op.apply(np.eye(m, dtype=np.float64)), expected, rtol=1e-10, atol=1e-10
        )

        H_sp = sp.random_array((m, 12), density=0.35, rng=rng, format="csc")
        qf = op.quadratic_form_with(H_sp).toarray()
        np.testing.assert_allclose(
            qf, H_sp.toarray().T @ expected @ H_sp.toarray(), rtol=1e-10, atol=1e-10
        )

    draws = model.sample_perturbations(
        ensemble_size=6000, alpha=alpha, rng=np.random.default_rng(5)
    )
    np.testing.assert_allclose(np.cov(draws), alpha * r_dense, atol=0.2)


def test_estimate_observation_precision_bic_gates_and_supports_mixed_1d_2d():
    rng = np.random.default_rng(101)
    m1 = 80
    gx, gy = np.meshgrid(np.arange(8) * 100.0, np.arange(8) * 100.0)
    coords_2d = np.column_stack([gx.ravel(), gy.ravel()])
    m2 = len(coords_2d)
    m = m1 + m2

    coords_1d = np.linspace(0.0, 1.0, m1)
    coords_all = np.full((m, 2), np.nan)
    coords_all[:m1, 0] = coords_1d
    coords_all[m1:, :] = coords_2d

    blocks = np.array(["time_series"] * m1 + ["seismic_map"] * m2)
    diag_var = np.full(m, 0.25)
    n_ens = 50

    basis1 = np.column_stack([np.ones(m1), coords_1d, np.sin(2.0 * np.pi * coords_1d)])
    basis2 = np.column_stack([np.ones(m2), coords_2d[:, 0] / 700.0])
    Y = np.vstack(
        [
            basis1 @ rng.standard_normal((3, n_ens)),
            basis2 @ rng.standard_normal((2, n_ens)),
        ]
    )
    signal = np.concatenate(
        [basis1 @ rng.standard_normal(3), basis2 @ rng.standard_normal(2)]
    )

    obs_indep = signal + np.sqrt(diag_var) * rng.standard_normal(m)
    model_indep = estimate_observation_precision(
        Y=Y,
        observations=obs_indep,
        covariance=diag_var,
        block_ids=blocks,
        coordinates=coords_all,
    )
    assert model_indep.is_diagonal
    assert all(f.gated_to_diagonal for f in model_indep.fits)

    dist1 = pairwise_distances(coords_1d)
    r1 = 0.25 * (0.15 * np.eye(m1) + 0.85 * np.exp(-dist1 / 0.12))
    w2 = build_spatial_gmrf_graph(coords_2d)
    q2, _ = spatial_gmrf_precision(w2, 0.90)
    r2 = 0.25 * (0.15 * np.eye(m2) + 0.85 * np.linalg.inv(q2.toarray()))
    r2 = 0.5 * (r2 + r2.T)

    obs_corr = signal + np.concatenate(
        [
            np.linalg.cholesky(r1) @ rng.standard_normal(m1),
            np.linalg.cholesky(r2) @ rng.standard_normal(m2),
        ]
    )
    model_corr = estimate_observation_precision(
        Y=Y,
        observations=obs_corr,
        covariance=diag_var,
        block_ids=blocks,
        coordinates=coords_all,
    )
    fits_by_group = {f.group: f for f in model_corr.fits}
    assert not fits_by_group["time_series"].gated_to_diagonal
    assert not fits_by_group["seismic_map"].gated_to_diagonal
    assert fits_by_group["time_series"].phi > 0.4
    assert fits_by_group["seismic_map"].phi > 0.5
    np.testing.assert_allclose(
        model_corr.nugget_var + model_corr.correlated_var, diag_var
    )


def test_enif_sparse_precision_matches_dense_across_solvers():
    rng = np.random.default_rng(55)
    p, m, n_ens = 25, 24, 40

    grid = np.linspace(0.0, 1.0, p)
    c_x = np.exp(-np.abs(grid[:, None] - grid[None, :]) / 0.2)
    q_x = sp.csc_array(np.linalg.inv(c_x))

    H = sp.csc_array(rng.standard_normal((m, p)) * 0.3)
    X_prior = np.linalg.cholesky(c_x) @ rng.standard_normal((p, n_ens))
    obs = (
        H @ (np.linalg.cholesky(c_x) @ rng.standard_normal(p))
        + rng.standard_normal(m) * 0.4
    )

    coords = np.linspace(0.0, 1.0, m)
    q_b, _, _ = ar1_tridiagonal_precision(coords, 0.85)
    diag_var = np.full(m, 0.16)
    model = SparseObservationPrecision(
        nugget_var=0.25 * diag_var,
        correlated_var=0.75 * diag_var,
        q_correlated=q_b,
    )
    r_dense = _dense_covariance(model)
    res_var = rng.uniform(0.01, 0.1, size=m)
    pert = np.linalg.cholesky(r_dense) @ rng.standard_normal((m, n_ens))

    enif_dense = EnIF(
        covariance=r_dense,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="dense",
    )
    enif_sparse_dense = EnIF(
        covariance=diag_var,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="dense",
    )
    enif_sparse_dense.observation_precision_model = model
    enif_sparse_cg = EnIF(
        covariance=diag_var,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="cg",
        solver_options={"rtol": 1e-12, "maxiter": 500},
    )
    enif_sparse_cg.observation_precision_model = model

    X_d, X_sd, X_cg = X_prior.copy(), X_prior.copy(), X_prior.copy()
    for _ in range(2):
        enif_dense.prepare_assimilation(Y=H @ X_d, observation_perturbations=pert)
        X_d = enif_dense.assimilate(
            X=X_d, linearized_model=H, residual_covariance=res_var
        )

        enif_sparse_dense.prepare_assimilation(
            Y=H @ X_sd, observation_perturbations=pert
        )
        X_sd = enif_sparse_dense.assimilate(
            X=X_sd, linearized_model=H, residual_covariance=res_var
        )

        enif_sparse_cg.prepare_assimilation(Y=H @ X_cg, observation_perturbations=pert)
        X_cg = enif_sparse_cg.assimilate(
            X=X_cg, linearized_model=H, residual_covariance=res_var
        )

    np.testing.assert_allclose(X_sd, X_d, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(X_cg, X_d, rtol=1e-8, atol=1e-8)


@pytest.mark.suitesparse
def test_enif_sparse_precision_cholesky_solver_and_2d_sampling():
    rng = np.random.default_rng(88)
    p, n_ens = 20, 30
    gx, gy = np.meshgrid(np.arange(4) * 100.0, np.arange(4) * 100.0)
    coords_2d = np.column_stack([gx.ravel(), gy.ravel()])
    m = len(coords_2d)

    w_norm = build_spatial_gmrf_graph(coords_2d)
    q_gmrf, _ = spatial_gmrf_precision(w_norm, 0.85)
    diag_var = np.full(m, 0.25)
    q_x = sp.diags_array(np.full(p, 2.0), format="csc")
    H = sp.random_array((m, p), density=0.35, rng=rng, format="csc")
    X_prior = rng.standard_normal((p, n_ens))
    obs = rng.standard_normal(m)

    model = SparseObservationPrecision(
        nugget_var=0.3 * diag_var,
        correlated_var=0.7 * diag_var,
        q_correlated=q_gmrf,
    )
    r_dense = _dense_covariance(model)
    res_var = rng.uniform(0.05, 0.2, size=m)
    pert = np.linalg.cholesky(r_dense) @ rng.standard_normal((m, n_ens))

    enif_chol = EnIF(
        covariance=diag_var,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="cholesky",
    )
    enif_chol.observation_precision_model = model
    enif_dense = EnIF(
        covariance=r_dense,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="dense",
    )
    X_c, X_d = X_prior.copy(), X_prior.copy()
    for _ in range(2):
        enif_chol.prepare_assimilation(Y=H @ X_c, observation_perturbations=pert)
        X_c = enif_chol.assimilate(
            X=X_c, linearized_model=H, residual_covariance=res_var
        )
        enif_dense.prepare_assimilation(Y=H @ X_d, observation_perturbations=pert)
        X_d = enif_dense.assimilate(
            X=X_d, linearized_model=H, residual_covariance=res_var
        )
    np.testing.assert_allclose(X_c, X_d, rtol=1e-10, atol=1e-10)

    draws = model.sample_perturbations(
        ensemble_size=8000, alpha=2.0, rng=np.random.default_rng(13)
    )
    np.testing.assert_allclose(np.cov(draws), 2.0 * r_dense, atol=0.1)


def test_enif_integrated_precision_estimation_stays_fixed_across_iterations():
    rng = np.random.default_rng(12)
    p, m, n_ens = 10, 80, 50
    coords = np.linspace(0.0, 1.0, m)
    blocks = np.zeros(m, dtype=int)
    H = rng.standard_normal((m, p)) * 0.25
    X_prior = rng.standard_normal((p, n_ens))
    diag_var = np.full(m, 0.25)

    dist = pairwise_distances(coords)
    r_true = 0.25 * (0.2 * np.eye(m) + 0.8 * np.exp(-dist / 0.12))
    obs = H @ rng.standard_normal(p) + np.linalg.cholesky(r_true) @ rng.standard_normal(
        m
    )

    cfg = ObservationErrorConfig(block_ids=blocks, coordinates=coords)
    enif = EnIF(
        covariance=diag_var,
        observations=obs,
        parameter_precision=np.eye(p),
        alpha=3,
        seed=7,
        solver="dense",
        observation_error_config=cfg,
    )
    X = X_prior.copy()
    first_model = None
    for step in range(enif.num_assimilations()):
        Y = H @ X
        enif.prepare_assimilation(Y=Y)
        if step == 0:
            first_model = enif.observation_precision_model
            assert first_model is not None
            assert not first_model.fits[0].gated_to_diagonal
        else:
            assert enif.observation_precision_model is first_model
        X = enif.assimilate(X=X, linearized_model=H, residual_covariance=np.zeros(m))

    assert not np.allclose(X, X_prior)


def test_enif_cg_matches_dense_on_2d_gmrf():
    rng = np.random.default_rng(73)
    side = 8
    p = side * side
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    state_xy = np.column_stack([gx.ravel(), gy.ravel()])
    q_x, _ = spatial_gmrf_precision(build_spatial_gmrf_graph(state_xy), 0.92)

    ox, oy = np.meshgrid(np.linspace(0.1, 0.9, 6), np.linspace(0.1, 0.9, 6))
    obs_xy = np.column_stack([ox.ravel(), oy.ravel()])
    m = len(obs_xy)
    q_obs, _ = spatial_gmrf_precision(build_spatial_gmrf_graph(obs_xy), 0.85)

    diag_var = np.full(m, 0.16)
    model = SparseObservationPrecision(
        nugget_var=0.2 * diag_var,
        correlated_var=0.8 * diag_var,
        q_correlated=q_obs,
    )
    r_dense = _dense_covariance(model)
    H = sp.random_array((m, p), density=0.15, rng=rng, format="csc")
    X_prior = rng.standard_normal((p, 20))
    obs = rng.standard_normal(m)
    res_var = rng.uniform(0.02, 0.1, size=m)
    pert = np.linalg.cholesky(r_dense) @ rng.standard_normal((m, 20))

    enif_dense = EnIF(
        covariance=r_dense,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="dense",
    )
    enif_cg = EnIF(
        covariance=diag_var,
        observations=obs,
        parameter_precision=q_x,
        alpha=2,
        solver="cg",
        solver_options={"rtol": 1e-10, "maxiter": 400},
    )
    enif_cg.observation_precision_model = model

    X_d, X_cg = X_prior.copy(), X_prior.copy()
    for _ in range(2):
        enif_dense.prepare_assimilation(Y=H @ X_d, observation_perturbations=pert)
        enif_cg.prepare_assimilation(Y=H @ X_cg, observation_perturbations=pert)
        X_d = enif_dense.assimilate(
            X=X_d, linearized_model=H, residual_covariance=res_var
        )
        X_cg = enif_cg.assimilate(
            X=X_cg, linearized_model=H, residual_covariance=res_var
        )

    np.testing.assert_allclose(X_cg, X_d, rtol=1e-7, atol=1e-7)


def test_enif_validation_errors():
    obs = np.array([1.0, 2.0, 3.0])
    cfg = ObservationErrorConfig(
        block_ids=np.array([0, 0, 0]), coordinates=np.array([0.0, 1.0, 2.0])
    )
    with pytest.raises(TypeError, match="ObservationErrorConfig"):
        EnIF(
            covariance=np.ones(3),
            observations=obs,
            parameter_precision=np.eye(2),
            observation_error_config={"block_ids": cfg.block_ids},  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="1D array"):
        EnIF(
            covariance=np.eye(3),
            observations=obs,
            parameter_precision=np.eye(2),
            observation_error_config=cfg,
        )
    bad_cfg = ObservationErrorConfig(
        block_ids=np.array([0, 0]), coordinates=np.array([0.0, 1.0])
    )
    with pytest.raises(ValueError, match="must match"):
        EnIF(
            covariance=np.ones(3),
            observations=obs,
            parameter_precision=np.eye(2),
            observation_error_config=bad_cfg,
        )
    cfg_3d = ObservationErrorConfig(
        block_ids=np.array(["grp3d", "grp3d", "grp3d"]),
        coordinates=np.arange(9, dtype=float).reshape(3, 3),
    )
    with pytest.raises(ValueError, match="grp3d.*1D or 2D"):
        EnIF(
            covariance=np.ones(3),
            observations=obs,
            parameter_precision=np.eye(2),
            observation_error_config=cfg_3d,
        )

    enif = EnIF(
        covariance=np.ones(3),
        observations=obs,
        parameter_precision=np.eye(2),
        alpha=1,
        seed=0,
        observation_error_config=cfg,
    )
    H = np.ones((3, 2))
    X = np.arange(8, dtype=float).reshape(2, 4)
    enif.prepare_assimilation(Y=H @ X)
    with pytest.raises(ValueError, match="residual_covariance.*1D"):
        enif.assimilate(X=X, linearized_model=H, residual_covariance=np.eye(3))
    assert enif.prepared
    enif.assimilate(X=X, linearized_model=H, residual_covariance=np.zeros(3))


def test_estimate_observation_precision_validation_errors():
    m = 6
    Y = np.arange(m * 3, dtype=float).reshape(m, 3)
    obs = np.ones(m)
    cov = np.ones(m)
    blocks = np.array(["a", "a", "a", "b", "b", "b"])
    coords_mixed_3d = np.array(
        [
            [0.0, np.nan, np.nan],
            [1.0, np.nan, np.nan],
            [2.0, np.nan, np.nan],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 2.0],
        ]
    )
    with pytest.raises(ValueError, match="'b'.*1D or 2D"):
        estimate_observation_precision(
            Y=Y,
            observations=obs,
            covariance=cov,
            block_ids=blocks,
            coordinates=coords_mixed_3d,
        )
    bad_Y = Y.copy()
    bad_Y[1, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        estimate_observation_precision(
            Y=bad_Y,
            observations=obs,
            covariance=cov,
            block_ids=blocks,
            coordinates=np.arange(m, dtype=float),
        )


def test_sparse_observation_precision_and_operator_validation_errors():
    q = sp.eye_array(3, format="csc")

    # Pure-nugget and pure-correlated models are valid
    SparseObservationPrecision(
        nugget_var=np.ones(3), correlated_var=np.zeros(3), q_correlated=q
    )
    SparseObservationPrecision(
        nugget_var=np.zeros(3), correlated_var=np.ones(3), q_correlated=q
    )

    with pytest.raises(TypeError, match="nugget_var"):
        SparseObservationPrecision(
            nugget_var=[1.0, 1.0, 1.0],  # type: ignore[arg-type]
            correlated_var=np.zeros(3),
            q_correlated=q,
        )
    with pytest.raises(ValueError, match="nonempty"):
        SparseObservationPrecision(
            nugget_var=np.empty(0),
            correlated_var=np.empty(0),
            q_correlated=sp.eye_array(0, format="csc"),
        )
    with pytest.raises(ValueError, match="must match"):
        SparseObservationPrecision(
            nugget_var=np.ones(3), correlated_var=np.zeros(2), q_correlated=q
        )
    with pytest.raises(ValueError, match="nonnegative"):
        SparseObservationPrecision(
            nugget_var=np.array([1.0, -0.1, 1.0]),
            correlated_var=np.ones(3),
            q_correlated=q,
        )
    with pytest.raises(ValueError, match="nonnegative"):
        SparseObservationPrecision(
            nugget_var=np.ones(3),
            correlated_var=np.array([0.0, np.nan, 0.0]),
            q_correlated=q,
        )
    with pytest.raises(ValueError, match="total variance"):
        SparseObservationPrecision(
            nugget_var=np.array([1.0, 0.0, 1.0]),
            correlated_var=np.array([0.0, 0.0, 1.0]),
            q_correlated=q,
        )
    with pytest.raises(TypeError, match="q_correlated"):
        SparseObservationPrecision(
            nugget_var=np.ones(3),
            correlated_var=np.zeros(3),
            q_correlated=np.eye(3),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="q_correlated"):
        SparseObservationPrecision(
            nugget_var=np.ones(3),
            correlated_var=np.zeros(3),
            q_correlated=sp.eye_array(2, format="csc"),
        )

    model = SparseObservationPrecision(
        nugget_var=np.full(3, 0.5), correlated_var=np.full(3, 0.5), q_correlated=q
    )
    rng = np.random.default_rng(0)
    with pytest.raises(TypeError, match="ensemble_size"):
        model.sample_perturbations(ensemble_size=True, alpha=1.0, rng=rng)
    with pytest.raises(ValueError, match="ensemble_size"):
        model.sample_perturbations(ensemble_size=0, alpha=1.0, rng=rng)
    with pytest.raises(TypeError, match="alpha"):
        model.sample_perturbations(ensemble_size=2, alpha=True, rng=rng)
    with pytest.raises(ValueError, match="alpha"):
        model.sample_perturbations(ensemble_size=2, alpha=0.0, rng=rng)
    with pytest.raises(TypeError, match="Generator"):
        model.sample_perturbations(ensemble_size=2, alpha=1.0, rng=42)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="SparseObservationPrecision"):
        SparseObservationPrecisionOperator("not_a_model")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="alpha"):
        SparseObservationPrecisionOperator(model, alpha=False)
    with pytest.raises(ValueError, match="alpha"):
        SparseObservationPrecisionOperator(model, alpha=-1.0)
    with pytest.raises(ValueError, match="alpha"):
        SparseObservationPrecisionOperator(model, alpha=np.inf)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        SparseObservationPrecisionOperator(
            model, residual_var=np.array([0.0, np.nan, 0.0])
        )
    with pytest.raises(ValueError, match="finite and nonnegative"):
        SparseObservationPrecisionOperator(
            model, residual_var=np.array([0.0, -1.0, 0.0])
        )

    op = SparseObservationPrecisionOperator(model)
    with pytest.raises(ValueError, match="1D or 2D"):
        op.apply(np.ones((3, 2, 1)))
    with pytest.raises(ValueError, match="3 rows"):
        op.apply(np.ones((2, 4)))
    with pytest.raises(TypeError, match="sparse array"):
        op.quadratic_form_with(np.eye(3))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="3 rows"):
        op.quadratic_form_with(sp.eye_array(2, format="csc"))
