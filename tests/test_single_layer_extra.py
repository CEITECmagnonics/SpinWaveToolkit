"""Tests of the elementwise (vectorized) parameters and the Bloch
functions of `SingleLayer` and `SingleLayerNumeric`."""

import numpy as np
import pytest
import SpinWaveToolkit as SWT


@pytest.fixture(scope="module")
def params():
    """Random wavenumbers, in-plane angles, fields and thicknesses."""
    rng = np.random.default_rng(0)
    M = 12
    return dict(
        Bext=rng.uniform(0.02, 0.2, M),
        d=rng.uniform(10e-9, 50e-9, M),
        kxi=rng.uniform(1e5, 20e6, M),
        phi=rng.uniform(0, 2 * np.pi, M),
    )


def _per_point(params, i):
    return {key: val[i] for key, val in params.items()}


def test_single_layer_elementwise(params):
    """Array parameters give the same result as a loop over scalars."""
    w = SWT.SingleLayer(material=SWT.NiFe, **params).GetDispersion()
    w_loop = [
        SWT.SingleLayer(material=SWT.NiFe, **_per_point(params, i)).GetDispersion()
        for i in range(len(w))
    ]
    assert np.allclose(w, np.ravel(w_loop), rtol=1e-12)


def test_single_layer_numeric_elementwise(params):
    sln = SWT.SingleLayerNumeric(material=SWT.NiFe, **params)
    w, v = sln.GetDispersion()
    M = len(params["kxi"])
    assert w.shape == (3, M) and v.shape == (6, 3, M)
    for i in range(M):
        wi, vi = SWT.SingleLayerNumeric(
            material=SWT.NiFe, **_per_point(params, i)
        ).GetDispersion()
        assert np.allclose(w[:, i], wi[:, 0], rtol=1e-12)
        # eigenvectors are defined up to a sign
        assert np.allclose(np.abs(v[:, :, i]), np.abs(vi[:, :, 0]), atol=1e-12)


@pytest.mark.xfail(
    reason="SingleLayerNumeric implements boundary_cond 1 and 2 in __PnncTacchi, but only "
    + "1 and 4 in __QnncTacchi, so only boundary_cond=1 works (the docstring lists 1-4)",
    raises=ValueError,
    strict=True,
)
@pytest.mark.parametrize("boundary_cond", [2, 3, 4])
def test_single_layer_numeric_boundary_conditions(boundary_cond):
    sln = SWT.SingleLayerNumeric(
        0.05, SWT.NiFe, 30e-9, np.array([1e6, 5e6]), boundary_cond=boundary_cond, dp=1e6
    )
    w = sln.GetDispersion()[0]
    assert np.all(w > 0)


def test_single_layer_numeric_material_arrays():
    """Material parameters may also be arrays (elementwise)."""
    Ms, Aex = np.array([800e3, 600e3]), np.array([13e-12, 10e-12])
    mat = SWT.Material(Ms=Ms, Aex=Aex, alpha=0.01)
    w = SWT.SingleLayerNumeric(0.05, mat, 30e-9, np.full(2, 5e6)).GetDispersion()[0][0]
    for i in range(2):
        mat_i = SWT.Material(Ms=Ms[i], Aex=Aex[i], alpha=0.01)
        wi = SWT.SingleLayerNumeric(0.05, mat_i, 30e-9, 5e6).GetDispersion()[0][0, 0]
        assert np.isclose(w[i], wi, rtol=1e-12)


@pytest.mark.parametrize("cls", [SWT.SingleLayer, SWT.SingleLayerNumeric])
def test_bloch_function(cls):
    """`GetBlochFunction` is `bloch_function` of the dispersion and the
    lifetime of the mode, or of the given lifetime and frequency axis."""
    kxi = np.linspace(1e5, 20e6, 50)
    sl = cls(0.05, SWT.NiFe, 30e-9, kxi)
    temp, mu = 300, -1e9 * SWT.H
    w, bloch = sl.GetBlochFunction(Nf=300, temp=temp, mu=mu)
    w_disp, lifetime = sl.GetDispersion(), sl.GetLifetime()
    if cls is SWT.SingleLayerNumeric:
        w_disp = w_disp[0][0]
    w_ref, bloch_ref = SWT.bloch_function(w_disp, lifetime, Nf=300, temp=temp, mu=mu)
    assert np.array_equal(w, w_ref) and np.array_equal(bloch, bloch_ref)
    w_axis = np.linspace(1e9, 1e11, 40)
    w, bloch = sl.GetBlochFunction(lifetime=2e-9, w=w_axis)
    assert np.array_equal(w, w_axis)
    assert np.array_equal(bloch, SWT.bloch_function(w_disp, 2e-9, w=w_axis)[1])
    w, _ = sl.GetBlochFunction(Nf=20, margin=0.5)
    assert np.array_equal(w, SWT.bloch_function(w_disp, lifetime, Nf=20, margin=0.5)[0])


@pytest.mark.parametrize(
    "boundary_cond, dp", [(1, 0), (2, 0), (4, 0), (4, 1e5), (4, 1e7), (4, 1e8)]
)
def test_single_layer_pq_definition(boundary_cond, dp):
    """P and Q for all boundary conditions agree with their definitions,
    eqs. (25), (26) in Kalinikos & Slavin (1986), for modes given by eq. (14)
    and normalized by eq. (19).  Eq. (A13) ibid. (unpinned Q) misses the norm
    for ``n = 0`` or ``nc = 0``, and eq. (A9) (partially pinned Q) is
    misprinted."""
    d, kxi = 100e-9, np.array([1e6, 5e6, 15e6])
    sl = SWT.SingleLayer(0.05, SWT.NiFe, d, kxi, boundary_cond=boundary_cond, dp=dp)

    # integrate over zc < z only (zc = z*t), where the kernels are smooth
    x, wx = np.polynomial.legendre.leggauss(40)
    x, wx = (x + 1) / 2, wx / 2
    z, t = np.meshgrid(x * d, x, indexing="ij")
    weights = np.outer(wx, wx) * d * z
    kernel = [weights * k / 2 * np.exp(-k * z * (1 - t)) for k in kxi]

    def mode(n):
        if boundary_cond == 2:
            return lambda z: np.sqrt(2) * np.sin(n * np.pi * z / d)
        kappa = n * np.pi / d if boundary_cond == 1 else sl.GetPartiallyPinnedKappa(n)
        # dp*sin(kappa*z)/kappa, also for kappa = 0
        func = lambda z: np.cos(kappa * z) + dp * z * np.sinc(kappa * z / np.pi)
        norm = np.sqrt(np.sum(wx * func(x * d) ** 2))
        return lambda z: func(z) / norm

    modes = range(1, 4) if boundary_cond == 2 else range(4)
    for n in modes:
        for nc in modes:
            direct = mode(n)(z) * mode(nc)(z * t)
            swapped = mode(n)(z * t) * mode(nc)(z)
            p_ref = [np.sum(g * (direct + swapped)) / d for g in kernel]
            q_ref = [np.sum(g * (direct - swapped)) / (2 * d) for g in kernel]
            p = sl._SingleLayer__GetPropagationVector(n=n, nc=nc)
            assert np.allclose(p, p_ref, rtol=0, atol=1e-7)
            if n != nc:
                q = sl._SingleLayer__GetPropagationQVector(n=n, nc=nc)
                assert np.allclose(q, q_ref, rtol=0, atol=1e-7)


def test_partially_pinned_zero_dp():
    """Partial pinning with ``dp=0`` is the same as no pinning."""
    args = (0.05, SWT.NiFe, 100e-9, np.linspace(1e5, 20e6, 50))
    for n in range(3):
        w = SWT.SingleLayer(*args, boundary_cond=4, dp=0).GetDispersion(n=n)
        w_ref = SWT.SingleLayer(*args, boundary_cond=1).GetDispersion(n=n)
        assert np.allclose(w, w_ref, rtol=1e-6)


def test_pinned_mode_zero():
    """Totally pinned modes are numbered from 1."""
    sl = SWT.SingleLayer(0.05, SWT.NiFe, 30e-9, np.array([1e6, 5e6]), boundary_cond=2)
    for func in (sl.GetDispersion, sl.GetLifetime, sl.GetEllipticity):
        with pytest.raises(ValueError, match="numbered from n = 1"):
            func()
    assert np.all(sl.GetDispersion(n=1) > 0)


@pytest.mark.parametrize("phi", [0, np.pi / 2])
def test_pinned_dispersion_limit(phi):
    """Totally pinned modes are the limit of strong partial pinning (with the
    modes numbered from 1 instead of 0)."""
    args = (0.05, SWT.NiFe, 100e-9, np.linspace(1e5, 20e6, 50), np.pi / 2, phi)
    pinned = SWT.SingleLayer(*args, boundary_cond=2)
    partial = SWT.SingleLayer(*args, boundary_cond=4, dp=1e12)
    for n in range(1, 4):
        assert np.allclose(
            pinned.GetDispersion(n=n), partial.GetDispersion(n=n - 1), rtol=1e-4
        )


K_COUPLED = np.linspace(1e5, 20e6, 50)


def test_coupled_vs_numeric():
    """`SingleLayerNumeric` solves the same problem for in-plane M."""
    for phi in (0, 0.7, np.pi / 2):
        args = (0.05, SWT.NiFe, 100e-9, K_COUPLED, np.pi / 2, phi)
        w = SWT.SingleLayer(*args).GetCoupledDispersion(modes=range(5))[0]
        w_ref = SWT.SingleLayerNumeric(*args, N=5).GetDispersion()[0]
        assert np.allclose(w, w_ref, rtol=1e-9)


@pytest.mark.parametrize("boundary_cond, dp", [(1, 0), (2, 0), (4, 1e7)])
@pytest.mark.parametrize("theta, Bext", [(np.pi / 2, 0.05), (1.0, 1.2), (0, 1.6)])
def test_single_mode_vs_dispersion(boundary_cond, dp, theta, Bext):
    """One mode without coupling gives the zeroth-order dispersion."""
    Na = np.diag([0, 0, -0.1])
    sl = SWT.SingleLayer(
        *(Bext, SWT.NiFe, 60e-9, K_COUPLED, theta, 0.7),
        boundary_cond=boundary_cond,
        dp=dp,
        Na=Na,
    )
    w, v = sl.GetDispersion(n=1, return_profiles=True)
    assert np.array_equal(w, sl.GetDispersion(n=1))
    assert np.allclose(sl.GetCoupledDispersion(modes=1)[0][0], w, rtol=1e-9)
    assert v.shape == (2, len(K_COUPLED))
    assert np.allclose(np.sum(np.abs(v) ** 2, axis=0), 1)


def _uniaxial(mu0Hani, theta, phi):
    """Anisotropy tensor of a uniaxial anisotropy with the given field (T) and
    direction of the easy axis."""
    axis = SWT.sphr2cart(theta, phi)
    return -mu0Hani / (SWT.MU0 * SWT.NiFe.Ms) * np.outer(axis, axis)


@pytest.mark.parametrize(
    "theta, phi, Bext, Na",
    [
        # in-plane axis perpendicular to in-plane M
        (np.pi / 2, 0, 0.1, _uniaxial(0.02, np.pi / 2, np.pi / 2)),
        (np.pi / 2, np.pi / 4, 0.1, _uniaxial(0.02, np.pi / 2, 3 * np.pi / 4)),
        # tilted axis, in-plane M
        (np.pi / 2, 0, 0.6, _uniaxial(0.3, np.pi / 4, np.pi / 2)),
        (np.pi / 2, np.pi / 2, 0.6, _uniaxial(0.3, np.pi / 4, 0)),
        # tilted axis, oblique M
        (1.0, 0.7, 1.2, _uniaxial(0.2, 1.0, 2.0)),
    ],
)
def test_dispersion_general_anisotropy(theta, phi, Bext, Na):
    """`GetDispersion` uses an explicit formula, a single uncoupled mode in
    `GetCoupledDispersion` is the same problem solved as a matrix."""
    sl = SWT.SingleLayer(Bext, SWT.NiFe, 60e-9, K_COUPLED, theta, phi, Na=Na)
    for n in (0, 1):
        w_ref = sl.GetCoupledDispersion(modes=n)[0][0]
        assert np.allclose(sl.GetDispersion(n=n), w_ref, rtol=1e-9)


def test_dispersion_normal_magnetization_phi():
    """`phi` is irrelevant for M along the film normal."""
    Na = _uniaxial(0.05, np.pi / 2, 0)
    w = [
        SWT.SingleLayer(1.6, SWT.NiFe, 30e-9, K_COUPLED, 0, phi, Na=Na).GetDispersion()
        for phi in (0, 0.7, np.pi / 2)
    ]
    assert np.allclose(w[1:], w[0], rtol=1e-9)


@pytest.mark.parametrize("boundary_cond, dp", [(1, 0), (2, 0), (4, 1e7)])
@pytest.mark.parametrize(
    "theta, phi, Bext",
    [(np.pi / 2, np.pi / 2, 0.05), (np.pi / 2, -np.pi / 2, 0.05), (0, 0.3, 1.6)],
)
def test_degenerate_analytic(boundary_cond, dp, theta, phi, Bext):
    """Analytical formulas agree with the numerical solution."""
    sl = SWT.SingleLayer(
        *(Bext, SWT.NiFe, 60e-9, K_COUPLED, theta, phi),
        boundary_cond=boundary_cond,
        dp=dp,
    )
    for n, nc in ((1, 2), (3, 1)):
        w = sl.GetDegenerateModes(n, nc)
        assert np.all(w[0] < w[1])
        assert np.allclose(w, sl.GetDegenerateModesAnalytic(n, nc), rtol=1e-8)


def test_degenerate_errors():
    args = (0.05, SWT.NiFe, 30e-9, K_COUPLED)
    with pytest.raises(ValueError, match="Damon-Eshbach"):
        SWT.SingleLayer(*args, phi=0).GetDegenerateModesAnalytic(0, 1)
    Na = np.diag([0, 0, -0.1])
    with pytest.raises(ValueError, match="anisotropy"):
        SWT.SingleLayer(*args, Na=Na).GetDegenerateModesAnalytic(0, 1)
    with pytest.raises(ValueError, match="only once"):
        SWT.SingleLayer(*args).GetDegenerateModes(1, 1)
    with pytest.raises(ValueError, match="long wave limit"):
        SWT.SingleLayer(*args, boundary_cond=3).GetCoupledDispersion()
    with pytest.raises(ValueError, match="numbered from n = 1"):
        SWT.SingleLayer(*args, boundary_cond=2).GetCoupledDispersion((0, 1))


def test_backward_volume_parity():
    """Modes of opposite parity do not couple for k || M."""
    for Na in (None, _uniaxial(0.02, np.pi / 2, np.pi / 2)):
        sl = SWT.SingleLayer(0.05, SWT.NiFe, 100e-9, K_COUPLED, phi=0, Na=Na)
        w_ref = np.sort([sl.GetDispersion(n=n) for n in (0, 1)], axis=0)
        assert np.allclose(sl.GetDegenerateModes(0, 1), w_ref, rtol=1e-9)


def test_second_perturbation_deprecated():
    sl = SWT.SingleLayer(0.05, SWT.NiFe, 100e-9, K_COUPLED)
    with pytest.warns(DeprecationWarning, match="GetDegenerateModes"):
        w = sl.GetSecondPerturbation(0, 1)
    assert np.array_equal(w, sl.GetDegenerateModes(0, 1))


def _finite_differences(sl, Nz=100):
    """Independent solution of the linearized Landau-Lifshitz equation in Nz
    sublayers for unpinned surfaces and a single wavenumber, with the axes and
    phases as in `GetCoupledDispersion`."""
    k, h, eye = sl.kxi[0], sl.d / Nz, np.eye(Nz)
    m = SWT.sphr2cart(sl.theta, sl.phi)
    e_oop = np.array([0, 0, 1]) - m[2] * m
    e_oop /= np.linalg.norm(e_oop)
    axes = (e_oop, np.cross(m, e_oop))
    z = (np.arange(Nz) + 0.5) * h
    dz = z[:, None] - z
    lap = np.diag(np.full(Nz, -2.0)) + np.eye(Nz, k=1) + np.eye(Nz, k=-1)
    lap[0, 0] = lap[-1, -1] = -1
    # demagnetizing tensor averaged over the sublayers
    xx = np.exp(-k * np.abs(dz)) * 2 * np.sinh(k * h / 2) ** 2 / (k * h)
    xz = -1j * np.sign(dz) * xx
    np.fill_diagonal(xx, 1 - (1 - np.exp(-k * h)) / (k * h))
    N = np.zeros((3, 3, Nz, Nz), dtype=complex)
    N[0, 0], N[2, 2], N[0, 2], N[2, 0] = xx, eye - xx, xz, xz
    N += sl.Na[:, :, None, None] * eye
    H = sl.wM * np.einsum("ai,bj,ijkl->abkl", axes, axes, N)
    for a in range(2):
        H[a, a] += sl.w0 * eye - sl.wM * sl.A * (lap / h**2 - k**2 * eye)
    matrix = 1j * np.block([[H[1, 0], H[1, 1]], [-H[0, 0], -H[0, 1]]])
    w, v = np.linalg.eig(matrix)
    return w.real, v, z


@pytest.mark.parametrize(
    "theta, phi, Bext",
    [
        (np.pi / 2, np.pi / 2, 0.2),
        (np.pi / 2, -np.pi / 2, 0.2),
        (np.pi / 2, 0, 0.2),
        (1.0, 0.7, 1.2),
    ],
)
def test_coupled_vs_finite_differences(theta, phi, Bext):
    """Frequencies and mode profiles for general anisotropy."""
    axis = np.array([0.5, 0.3, 1])
    Na = -0.1 * np.outer(axis, axis)
    sl = SWT.SingleLayer(Bext, SWT.NiFe, 60e-9, np.array([12e6]), theta, phi, Na=Na)
    w, v = sl.GetCoupledDispersion(modes=range(10))
    w_ref, v_ref, z = _finite_differences(sl)
    psi = np.cos(np.outer(np.arange(10), z) * np.pi / sl.d) * np.sqrt(2)
    psi[0] = 1
    order = np.argsort(w_ref)[len(z) :]
    for i in range(3):
        assert np.isclose(w[i, 0], w_ref[order[i]], rtol=1e-3)
        profile = np.concatenate([v[0::2, i, 0] @ psi, v[1::2, i, 0] @ psi])
        profile /= np.linalg.norm(profile)
        # the overlap does not depend on the arbitrary phase
        assert np.abs(np.vdot(v_ref[:, order[i]], profile)) > 0.9999


def test_coupled_elementwise():
    """Array parameters give the same result as a loop over scalars."""
    rng = np.random.default_rng(1)
    M = 5
    params = dict(
        Bext=rng.uniform(1, 1.5, M),
        d=rng.uniform(20e-9, 60e-9, M),
        kxi=rng.uniform(1e6, 20e6, M),
        theta=rng.uniform(0.2, 1.4, M),
        phi=rng.uniform(0, 2 * np.pi, M),
    )
    w, v = SWT.SingleLayer(material=SWT.NiFe, **params).GetCoupledDispersion()
    assert w.shape == (3, M) and v.shape == (6, 3, M)
    for i in range(M):
        sl = SWT.SingleLayer(material=SWT.NiFe, **_per_point(params, i))
        wi, vi = sl.GetCoupledDispersion()
        assert np.allclose(w[:, i], wi[:, 0], rtol=1e-10)
        assert np.allclose(v[:, :, i], vi[:, :, 0], atol=1e-8)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_coupled_undefined_points():
    """NaN for k = 0 and for unstable static magnetization."""
    sl = SWT.SingleLayer(0.05, SWT.NiFe, 60e-9, np.array([0, 1e6]))
    w, _ = sl.GetCoupledDispersion()
    assert np.all(np.isnan(w[:, 0])) and np.all(w[:, 1] > 0)
    w, _ = SWT.SingleLayer(-0.05, SWT.NiFe, 60e-9, 1e5).GetCoupledDispersion()
    assert np.isnan(w[0, 0])


def test_single_layer_parametric_pumping():
    sl = SWT.SingleLayer(0.05, SWT.NiFe, 30e-9, np.linspace(1e5, 20e6, 50))
    ell = sl.GetEllipticity()
    assert np.all((ell >= 0) & (ell <= 1))
    assert np.all(sl.GetThresholdField() > 0)
    # radiative losses only increase the threshold
    assert np.all(sl.GetThresholdFieldNonAdiabatic(L=1e-6) > 0)
