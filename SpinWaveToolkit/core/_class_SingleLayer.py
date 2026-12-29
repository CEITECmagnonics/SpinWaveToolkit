"""
Core (private) file for the `SingleLayer` class.
"""

import numpy as np
from SpinWaveToolkit.helpers import MU0, roots, sphr2cart, bloch_function

__all__ = ["SingleLayer"]


class SingleLayer:
    """
    Compute spin wave characteristic in dependance to k-vector
    (wavenumber) such as frequency, group velocity, lifetime and
    propagation length.

    The model uses the famous Kalinikos-Slavin equation from
    https://doi.org/10.1088/0022-3719/19/35/014

    The laboratory coordinate frame of reference is
    *z || to film normal* and *x || to in-plane wavevector*.

    Most parameters can be specified as vectors (1d numpy arrays)
    of the same shape. This functionality is not guaranteed.

    Functions related to parametric pumping are based on:
    A.G. Gurevich and G.A. Melkov. Magnetization Oscillations and Waves.
    CRC Press, 1996.


    Parameters
    ----------
    Bext : float
        (T ) external magnetic field.
    material : Material
        Instance of `Material` describing the magnetic layer material.
        Its properties are saved as attributes, but this object is not.
    d : float
        (m ) layer thickness (in z direction).
    kxi : float or ndarray, optional
        (rad/m) in-plane k-vector (wavenumber), usually a vector.
    theta : float, optional
        (rad) out of plane angle of static M.  Measured from film
        normal, i.e. pi/2 is totally in-plane magnetization.
    phi : float or ndarray, optional
        (rad) in-plane angle of M from kxi, pi/2 is DE geometry.
    weff : float, optional
        (m ) effective width of the waveguide (not used for zeroth
        order width modes).
    boundary_cond : {1, 2, 3, 4}, optional
        boundary conditions (BCs), 1 is totally unpinned and 2 is
        totally pinned BC, 3 is a long wave limit, 4 is partially
        pinned BC.  Default is 1.  Note that totally pinned modes are
        numbered from ``n = 1`` (``n = 0`` raises an error), unlike for
        the other BCs, where the lowest mode is ``n = 0``.
    dp : float, optional
        (rad/m) pinning parameter for 4 BC, ranges from 0 to inf,
        0 means totally unpinned. Can be calculated as ``dp=Ks/Aex``,
        see https://doi.org/10.1103/PhysRev.131.594.
    theta_H : float or None, optional
        (rad) polar angle of external field wrt. film normal.  If None,
        field is taken as collinear with M.  Default is None.
    phi_H : float, optional
        (rad) azimuthal angle of external field wrt. kxi.  If None,
        field is taken as collinear with M.  Default is None.
    Nd : (3,3) array or None, optional
        Shape demag tensor in lab frame.
        If None, taken as for an infinite thin film
        ``np.diag([0,0,1])``.  Default is None.
    Na : (3,3) array or None, optional
        () anisotropy tensor in lab frame.  If None,
        ``np.zeros((3, 3))`` is used.  Default is None.

    Attributes
    ----------
    [same as Parameters (except `material`), plus these]
    Ms : float
        (A/m) saturation magnetization.
    gamma : float
        (rad*Hz/T) gyromagnetic ratio (positive convention).
    Aex : float
        (J/m) exchange stiffness constant.
    alpha : float
        () Gilbert damping.
    mu0dH0 : float
        (T ) inhomogeneous broadening.
    w0 : float
        (rad*Hz) parameter in Kalinikos-Slavin equation.
        `w0 = MU0*gamma*Hext`
    wM : float
        (rad*Hz) parameter in Kalinikos-Slavin equation.
        ``wM = MU0*gamma*Ms``
    A : float
        (m^2) parameter in Kalinikos-Slavin equation.
        ``A = Aex*2/(Ms**2*MU0)``

    Methods
    -------
    GetPartiallyPinnedKappa
    GetDispersion
    GetGroupVelocity
    GetLifetime
    GetDecLen
    GetSecondPerturbation
    GetDensityOfStates
    GetBlochFunction
    GetExchangeLen
    GetEllipticity
    GetCouplingParam
    GetThresholdField
    GetThresholdFieldNonAdiabatic
    set_DE
    set_BV
    set_FV

    Private methods
    ---------------
    __CheckModeNumber
    __GetPropagationVector
    __GetPropagationQVector
    __GetFnn
    __GetAk
    __GetBk

    Examples
    --------
    Example of calculation of the dispersion relation `f(k_xi)`, and
    other important quantities, for the lowest-order mode in a 30 nm
    thick NiFe (Permalloy) layer.

    .. code-block:: python

        kxi = np.linspace(1e-6, 150e6, 150)

        PyChar = SingleLayer(Bext=20e-3, kxi=kxi, theta=np.pi/2,
                             phi=np.pi/2, d=30e-9, weff=2e-6,
                             boundary_cond=1, material=SWT.NiFe)
        DispPy = PyChar.GetDispersion()*1e-9/(2*np.pi)  # GHz
        vgPy = PyChar.GetGroupVelocity()*1e-3  # km/s
        lifetimePy = PyChar.GetLifetime()*1e9  # ns
        decLen = PyChar.GetDecLen()*1e6  # um

    See also
    --------
    SingleLayerNumeric, DoubleLayerNumeric, Material, SingleLayerSCcoupled

    """

    def __init__(
        self,
        Bext,
        material,
        d,
        kxi=np.linspace(1e-12, 25e6, 200),
        theta=np.pi / 2,
        phi=np.pi / 2,
        weff=3e-6,
        boundary_cond=1,
        dp=0,
        theta_H=None,
        phi_H=None,
        Nd=None,
        Na=None,
    ):
        self._Bext = Bext
        self._Ms = material.Ms
        self._gamma = material.gamma
        self._Aex = material.Aex
        self._theta = theta
        self._phi = phi
        self._theta_H = self.theta if (theta_H is None) else theta_H
        self._phi_H = phi if (phi_H is None) else phi_H
        # Demag tensors in laboratory frame (z = film normal)
        self._Nd = np.diag([0.0, 0.0, 1.0]) if Nd is None else np.array(Nd)
        self._Na = np.zeros((3, 3)) if Na is None else np.array(Na)

        self.kxi = np.array(kxi)
        self.d = d
        self.weff = weff
        self.boundary_cond = boundary_cond
        self.dp = dp
        self.alpha = material.alpha
        self.mu0dH0 = material.mu0dH0
        # Compute Kalinikos-Slavin parameters wM, w0, A
        self.wM = self.Ms * self.gamma * MU0
        self.w0 = self.gamma * self.Bext
        self.A = self.Aex * 2 / (self.Ms**2 * MU0)

        self.__update_w0()

    @property
    def Bext(self):
        """External field value (T)."""
        return self._Bext

    @Bext.setter
    def Bext(self, val):
        self._Bext = val
        self.__update_w0()

    @property
    def Ms(self):
        """Saturation magnetization (A/m)."""
        return self._Ms

    @Ms.setter
    def Ms(self, val):
        self._Ms = val
        self.wM = val * self.gamma * MU0
        self.A = self.Aex * 2 / (val**2 * MU0)
        self.__update_w0()

    @property
    def gamma(self):
        """Gyromagnetic ratio (rad*Hz/T)."""
        return self._gamma

    @gamma.setter
    def gamma(self, val):
        self._gamma = val
        self.wM = self.Ms * val * MU0
        self.__update_w0()

    @property
    def Aex(self):
        """Exchange stiffness constant (J/m)."""
        return self._Aex

    @Aex.setter
    def Aex(self, val):
        self._Aex = val
        self.A = val * 2 / (self.Ms**2 * MU0)

    @property
    def theta(self):
        """Polar (out-of-plane) angle of static M (rad)."""
        return self._theta

    @theta.setter
    def theta(self, val):
        self._theta = val
        self.__update_w0()

    @property
    def phi(self):
        """Azimuthal (in-plane) angle of static M (rad)."""
        return self._phi

    @phi.setter
    def phi(self, val):
        self._phi = val
        self.__update_w0()

    @property
    def theta_H(self):
        """Polar angle of external field wrt. film normal (rad)."""
        return self._theta_H

    @theta_H.setter
    def theta_H(self, val):
        self._theta_H = val
        self.__update_w0()

    @property
    def phi_H(self):
        """Azimuthal angle of external field wrt. M (rad)."""
        return self._phi_H

    @phi_H.setter
    def phi_H(self, val):
        self._phi_H = val
        self.__update_w0()

    @property
    def Nd(self):
        """Shape demag tensor in lab frame."""
        return self._Nd

    @Nd.setter
    def Nd(self, val):
        self._Nd = val
        self.__update_w0()

    @property
    def Na(self):
        """Anisotropy tensor in lab frame."""
        return self._Na

    @Na.setter
    def Na(self, val):
        self._Na = val
        self.__update_w0()

    def __tensor_in_Mframe(self, Tlab):
        """
        Transform tensor `Tlab` from lab frame to M frame.
        Supports self.theta and self.phi as scalars or vectors.
        Returns: (3,3) if scalar, (3,3,N) if broadcasted shape is (N,)
        """
        theta, phi = np.broadcast_arrays(self.theta, self.phi)
        m = sphr2cart(theta, phi)  # shape (3,) or (3, N)
        if m.ndim == 1:  # scalar case
            zlab = np.array([0.0, 0.0, 1.0])
            x_try = zlab - np.dot(zlab, m) * m
            if np.linalg.norm(x_try) < 1e-14:
                x_try = np.cross(m, np.array([1.0, 0.0, 0.0]))
                if np.linalg.norm(x_try) < 1e-14:
                    x_try = np.cross(m, np.array([0.0, 1.0, 0.0]))
            x = x_try / np.linalg.norm(x_try)
            y = np.cross(m, x)
            rot = np.column_stack([x, y, m])  # (3,3)
            return rot.T @ Tlab @ rot
        # else vectorized case
        # ### needs to be checked if works well
        zlab = np.array([0.0, 0.0, 1.0])[:, None]  # shape (3,1)
        x_try = zlab - np.sum(zlab * m, axis=0, keepdims=True) * m
        mask = np.linalg.norm(x_try, axis=0) < 1e-14
        if np.any(mask):
            x_try[:, mask] = np.cross(
                m[:, mask], np.array([1.0, 0.0, 0.0])[:, None], axis=0
            )
            mask2 = np.linalg.norm(x_try[:, mask], axis=0) < 1e-14
            if np.any(mask2):
                x_try[:, mask2] = np.cross(
                    m[:, mask2], np.array([0.0, 1.0, 0.0])[:, None], axis=0
                )
        x = x_try / np.linalg.norm(x_try, axis=0)
        y = np.cross(m, x, axis=0)
        rot = np.stack([x, y, m], axis=1)  # shape (3,3,N)
        return np.einsum("jin,jk,kln->iln", rot, Tlab, rot)

    def __update_w0(self):
        """
        Update the w0 parameter when any part changes.
        Supports self.theta, self.phi, self.Bext, self.theta_H, and
        self.phi_H as scalars or vectors.
        """
        # Broadcast all relevant parameters to a common shape
        theta, phi, Bext, theta_H, phi_H = np.broadcast_arrays(
            self.theta, self.phi, self.Bext, self.theta_H, self.phi_H
        )
        mhat = sphr2cart(theta, phi)  # shape (3, ...)
        hhat = sphr2cart(theta_H, phi_H)  # shape (3, ...)
        # Dot product along the first axis (vector axis)
        B_eff = Bext * np.sum(mhat * hhat, axis=0)

        # Demag/anisotropy terms
        # mhat: (3, ...), Nd: (3,3), result: shape (...)
        B_eff += -MU0 * self.Ms * np.einsum("i...,ij,j...->...", mhat, self.Nd, mhat)
        B_eff += -MU0 * self.Ms * np.einsum("i...,ij,j...->...", mhat, self.Na, mhat)
        self.w0 = self.gamma * B_eff  # shape matches broadcasted input

    def __CheckModeNumber(self, n):
        """Raise an error if the thickness mode `n` does not exist for
        the current boundary conditions.
        """
        if self.boundary_cond == 2 and n < 1:
            raise ValueError(
                "Totally pinned modes (`boundary_cond=2`) are numbered from n = 1, "
                + f"mode n = {n} does not exist."
            )

    def __GetPropagationVector(self, n=0, nc=-1, nT=0):
        """Gives dimensionless propagation vector.
        The boundary condition is chosen based on the object property.

        Parameters
        ----------
        n : int
            Quantization number.
        nc : int, optional
            Second quantization number, used for hybridization.
        nT : int, optional
            Waveguide (transversal) quantization number.
        """
        if nc == -1:
            nc = n
        self.__CheckModeNumber(n)
        self.__CheckModeNumber(nc)
        kxi = np.sqrt(self.kxi**2 + (nT * np.pi / self.weff) ** 2)
        kappa = n * np.pi / self.d
        kappac = nc * np.pi / self.d
        k = np.sqrt(np.power(kxi, 2) + kappa**2)
        kc = np.sqrt(np.power(kxi, 2) + kappac**2)
        # Totally unpinned boundary condition
        if self.boundary_cond == 1:
            Fn = 2 / (kxi * self.d) * (1 - (-1) ** n * np.exp(-kxi * self.d))
            if n == 0 and nc == 0:
                Pnn = (kxi**2) / (kc**2) - (kxi**4) / (
                    k**2 * kc**2
                ) * 1 / 2 * ((1 + (-1) ** (n + nc)) / 2) * Fn
            elif n == 0 and nc != 0 or nc == 0 and n != 0:
                Pnn = (
                    -(kxi**4)
                    / (k**2 * kc**2)
                    * 1
                    / np.sqrt(2)
                    * ((1 + (-1) ** (n + nc)) / 2)
                    * Fn
                )
            elif n == nc:
                Pnn = (kxi**2) / (kc**2) - (kxi**4) / (k**2 * kc**2) * (
                    (1 + (-1) ** (n + nc)) / 2
                ) * Fn
            else:
                Pnn = -(kxi**4) / (k**2 * kc**2) * ((1 + (-1) ** (n + nc)) / 2) * Fn
        # Totally pinned boundary condition, eq. (A10) in Kalinikos & Slavin
        # (1986), valid for n, nc >= 1
        elif self.boundary_cond == 2:
            if n == nc:
                Pnn = (kxi**2) / (kc**2) + (kxi**2) / (k**2) * (
                    kappa * kappac
                ) / (kc**2) * ((1 + (-1) ** (n + nc)) / 2) * 2 / (kxi * self.d) * (
                    1 - (-1) ** n * np.exp(-kxi * self.d)
                )
            else:
                Pnn = (
                    (kxi**2)
                    / (k**2)
                    * (kappa * kappac)
                    / (kc**2)
                    * ((1 + (-1) ** (n + nc)) / 2)
                    * 2
                    / (kxi * self.d)
                    * (1 - (-1) ** n * np.exp(-kxi * self.d))
                )
        # Totally unpinned condition - long wave limit
        elif self.boundary_cond == 3:
            if n == 0:
                Pnn = kxi * self.d / 2
            else:
                Pnn = (kxi * self.d) ** 2 / (n**2 * np.pi**2)
        # Partially pinned boundary condition
        elif self.boundary_cond == 4:
            dp = self.dp
            kappa = self.GetPartiallyPinnedKappa(
                n
            )  # We have to get correct kappa from transversal eq.
            kappac = self.GetPartiallyPinnedKappa(nc)
            if kappa == 0:
                kappa = 1e1
            if kappac == 0:
                kappac = 1e1
            k = np.sqrt(np.power(kxi, 2) + kappa**2)
            kc = np.sqrt(np.power(kxi, 2) + kappac**2)
            An = np.sqrt(
                2
                * (
                    (kappa**2 + dp**2) / kappa**2
                    + np.sin(kappa * self.d)
                    / (kappa * self.d)
                    * (
                        (kappa**2 - dp**2) / kappa**2 * np.cos(kappa * self.d)
                        + 2 * dp / kappa * np.sin(kappa * self.d)
                    )
                )
                ** -1
            )
            Anc = np.sqrt(
                2
                * (
                    (kappac**2 + dp**2) / kappac**2
                    + np.sin(kappac * self.d)
                    / (kappac * self.d)
                    * (
                        (kappac**2 - dp**2) / kappac**2 * np.cos(kappac * self.d)
                        + 2 * dp / kappac * np.sin(kappac * self.d)
                    )
                )
                ** -1
            )
            Pnnc = (
                kxi
                * An
                * Anc
                / (2 * self.d * k**2 * kc**2)
                * (
                    (kxi**2 - dp**2)
                    * np.exp(-kxi * self.d)
                    * (np.cos(kappa * self.d) + np.cos(kappac * self.d))
                    + (kxi - dp)
                    * np.exp(-kxi * self.d)
                    * (
                        (dp * kxi - kappa**2) * np.sin(kappa * self.d) / kappa
                        + (dp * kxi - kappac**2) * np.sin(kappac * self.d) / kappac
                    )
                    - (kxi**2 - dp**2)
                    * (1 + np.cos(kappa * self.d) * np.cos(kappac * self.d))
                    + (kappa**2 * kappac**2 - dp**2 * kxi**2)
                    * np.sin(kappa * self.d)
                    / kappa
                    * np.sin(kappac * self.d)
                    / kappac
                    - dp
                    * (
                        k**2 * np.cos(kappac * self.d) * np.sin(kappa * self.d) / kappa
                        + kc**2
                        * np.cos(kappa * self.d)
                        * np.sin(kappac * self.d)
                        / kappac
                    )
                )
            )
            if n == nc:
                Pnn = kxi**2 / kc**2 + Pnnc
            else:
                Pnn = Pnnc
        else:
            raise ValueError("Sorry, there is no boundary condition with this number.")
        return Pnn

    def __GetPropagationQVector(self, n=0, nc=-1, nT=0):
        """Gives dimensionless propagation vector Q.  This vector
        accounts for interaction between odd and even spin wave modes.
        The boundary condition is chosen based on the object property.

        Parameters
        ----------
        n : int
            Quantization number.
        nc : int, optional
            Second quantization number, used for hybridization.
        nT : int, optional
            Waveguide (transversal) quantization number.
        """
        if nc == -1:
            nc = n
        self.__CheckModeNumber(n)
        self.__CheckModeNumber(nc)
        kxi = np.sqrt(self.kxi**2 + (nT * np.pi / self.weff) ** 2)
        kappa = n * np.pi / self.d
        kappac = nc * np.pi / self.d
        if kappa == 0:
            kappa = 1
        if kappac == 0:
            kappac = 1
        k = np.sqrt(np.power(kxi, 2) + kappa**2)
        kc = np.sqrt(np.power(kxi, 2) + kappac**2)
        # Totally unpinned boundary conditions
        if self.boundary_cond == 1:
            # The norm 1/sqrt((1 + delta_0n)*(1 + delta_0nc)) is missing in
            # eq. (A13) of Kalinikos & Slavin (1986), although eq. (A12) for P
            # contains it.  It follows from the definition of Q in eq. (26)
            # with the modes normalized according to eq. (19), so it is
            # intentionally included here.
            norm = 1 / np.sqrt((1 + (n == 0)) * (1 + (nc == 0)))
            Fn = 2 / (kxi * self.d) * (1 - (-1) ** n * np.exp(-kxi * self.d))
            Qnn = (
                kxi**2
                / kc**2
                * (
                    kappac**2 / (kappac**2 - kappa**2) * 2 / (kxi * self.d)
                    - kxi**2 / (2 * k**2) * Fn
                )
                * ((1 - (-1) ** (n + nc)) / 2)
                * norm
            )
        # Totally pinned boundary conditions, eq. (A11) in Kalinikos & Slavin
        # (1986), valid for n, nc >= 1
        elif self.boundary_cond == 2:
            Fn = 2 / (kxi * self.d) * (1 - (-1) ** n * np.exp(-kxi * self.d))
            Qnn = (
                kxi**2
                / kc**2
                * (
                    kappa * kappac / (kappac**2 - kappa**2) * 2 / (kxi * self.d)
                    + kappa * kappac / (2 * k**2) * Fn
                )
                * ((1 - (-1) ** (n + nc)) / 2)
            )
        # Partially pinned boundary conditions
        elif self.boundary_cond == 4:
            dp = self.dp
            kappa = self.GetPartiallyPinnedKappa(n)
            kappac = self.GetPartiallyPinnedKappa(nc)
            if kappa == 0:
                kappa = 1
            if kappac == 0:
                kappac = 1
            An = np.sqrt(
                2
                * (
                    (kappa**2 + dp**2) / kappa**2
                    + np.sin(kappa * self.d)
                    / (kappa * self.d)
                    * (
                        (kappa**2 - dp**2) / kappa**2 * np.cos(kappa * self.d)
                        + 2 * dp / kappa * np.sin(kappa * self.d)
                    )
                )
                ** -1
            )
            Anc = np.sqrt(
                2
                * (
                    (kappac**2 + dp**2) / kappac**2
                    + np.sin(kappac * self.d)
                    / (kappac * self.d)
                    * (
                        (kappac**2 - dp**2) / kappac**2 * np.cos(kappac * self.d)
                        + 2 * dp / kappac * np.sin(kappac * self.d)
                    )
                )
                ** -1
            )
            Qnn = (
                kxi
                * An
                * Anc
                / (2 * self.d * k**2 * kc**2)
                * (
                    (kxi**2 - dp**2)
                    * np.exp(-kxi * self.d)
                    * (np.cos(kappa * self.d) - np.cos(kappac * self.d))
                    + (kxi - dp)
                    * np.exp(-kxi * self.d)
                    * (
                        (dp * kxi - kappa**2) * np.sin(kappa * self.d) / kappa
                        - (dp * kxi - kappac**2) * np.sin(kappac * self.d) / kappac
                    )
                    + (kxi - dp)
                    * (
                        (dp * kxi - kappac**2)
                        * np.cos(kappa * self.d)
                        * np.sin(kappac * self.d)
                        / kappac
                        - (dp * kxi - kappa**2)
                        * np.cos(kappac * self.d)
                        * np.sin(kappa * self.d)
                        / kappa
                    )
                    + (
                        1
                        - np.cos(kappac * self.d)
                        * np.cos(kappa * self.d)
                        * 2
                        * (
                            kxi**2 * dp**2
                            + kappa**2 * kappac**2
                            + (kappac**2 + kappa**2) * (kxi**2 + dp**2)
                        )
                        / (kappac**2 - kappa**2)
                        - np.sin(kappa * self.d)
                        * np.sin(kappac**2 * self.d)
                        / (kappa * kappac * (kappac**2 - kappa**2))
                        * (
                            dp * kxi * (kappa**4 + kappac**4)
                            + (dp**2 * kxi**2 - kappa**2 * kappac**2)
                            * (kappa**2 + kappac**2)
                            - 2 * kappa**2 * kappac**2 * (dp**2 + kxi**2 - dp * kxi)
                        )
                    )
                )
            )
        else:
            raise ValueError("Sorry, there is no boundary condition with this number.")
        return Qnn

    def GetPartiallyPinnedKappa(self, n):
        """Gives kappa from the transverse equation (in rad/m).

        Parameters
        ----------
        n : int
            Quantization number.
        """

        def trans_eq(kappa, d, dp):
            e = (kappa**2 - dp**2) * np.tan(kappa * d) - kappa * dp * 2
            return e

        kappa0 = roots(
            trans_eq,
            n * np.pi / self.d,
            (n + 1) * np.pi / self.d,
            np.pi / self.d * 4e-4,  # try decreasing dx if an error occurs
            np.pi / self.d * 1e-9,
            args=(self.d, self.dp),
        )
        for i in range(n + 1):
            # omit singularities at tan(kappa*d) when kappa*d = (n+0.5)pi
            kappa0[np.isclose(kappa0, np.pi / self.d * (i + 0.5))] = np.nan
            kappa0[kappa0 == 0.0] = np.nan  # omit 0 (probably only first is 0)
        kappa0 = kappa0[~np.isnan(kappa0)]  # remove NaNs
        return kappa0[0]

    def __GetFnn(self, n, nc, nT):
        """Gives Fnn from the Kalinikos-Slavin dispersion relation.

        Parameters
        ----------
        n : int
            Quantization number.
        nc : int
            Second quantization number, used for hybridization.
        nT : int
            Waveguide (transversal) quantization number.
        """

        if nc == -1:
            nc = n
        if self.boundary_cond == 4:
            kappa = self.GetPartiallyPinnedKappa(n)
        else:
            kappa = n * np.pi / self.d
        kxi = np.sqrt(self.kxi**2 + (nT * np.pi / self.weff) ** 2)
        k = np.sqrt(np.power(kxi, 2) + kappa**2)
        phi = np.arctan((nT * np.pi / self.weff) / self.kxi) - self.phi
        Pnn = self.__GetPropagationVector(n=n, nc=nc, nT=nT)
        Fnn = Pnn + np.power(np.sin(self.theta), 2) * (
            1
            - Pnn * (1 + np.power(np.cos(phi), 2))
            + self.wM
            * (Pnn * (1 - Pnn) * np.power(np.sin(phi), 2))
            / (self.w0 + self.A * self.wM * np.power(k, 2))
        )
        # anisotropy correction in M-frame [Eq. (17b) in KS 1990]
        NaM = self.__tensor_in_Mframe(self.Na)
        Nxx, Nyy = NaM[0, 0], NaM[1, 1]
        Nxy = NaM[0, 1]  # = Nyx

        Qn = self.w0 + self.A * self.wM * (k**2)
        sT, cT = np.sin(self.theta), np.cos(self.theta)

        Fnna = (
            Nxx
            + Nyy
            + (self.wM / Qn) * (Nxx * Nyy + Nyy * sT**2 - Nxy**2 / 4)
            + (self.wM / Qn)
            * Pnn
            * (
                Nyy * (np.cos(phi) ** 2 - sT**2 * (1.0 - np.cos(phi) ** 2))
                + Nxx * (np.sin(phi) ** 2)
                - Nxy * (cT * np.sin(2.0 * phi)) / 2
            )
        )
        return Fnn + Fnna

    def GetDispersion(self, n=0, nT=0):
        """Gives frequencies for defined k (dispersion relation).

        Parameters
        ----------
        n : int
            Quantization number.
        nT : int, optional
            Waveguide (transversal) quantization number.

        Returns
        -------
        w : ndarray
            (rad*Hz) mode frequencies.
        """
        if self.boundary_cond == 4:
            kappa = self.GetPartiallyPinnedKappa(n)
        else:
            kappa = n * np.pi / self.d
        kxi = np.sqrt(self.kxi**2 + (nT * np.pi / self.weff) ** 2)
        k = np.sqrt(np.power(kxi, 2) + kappa**2)
        Fnn = self.__GetFnn(n=n, nc=n, nT=nT)
        f = np.sqrt(
            (self.w0 + self.A * self.wM * np.power(k, 2))
            * (self.w0 + self.A * self.wM * np.power(k, 2) + self.wM * Fnn)
        )
        return f

    def GetGroupVelocity(self, n=0, nT=0):
        """Gives (tangential) group velocities for defined k.
        The group velocity is computed as vg = dw/dk.
        The result is given in m/s.

        .. warning::
            Works only when ``kxi.shape[0] >= 2``.

        Parameters
        ----------
        n : int
            Quantization number.
        nT : int, optional
            Waveguide (transversal) quantization number.

        Returns
        -------
        vg : ndarray
            (m/s) tangential group velocity.
        """
        f = self.GetDispersion(n=n, nT=nT)
        vg = np.gradient(f) / np.gradient(self.kxi)
        return vg

    def GetLifetime(self, n=0, nT=0):
        """Gives lifetimes for defined k.
        Lifetime is computed as tau = (alpha*w*dw/dw0)^-1.
        The result is given in s.

        Parameters
        ----------
        n : int
            Quantization number.
        nT : int, optional
            Waveguide (transversal) quantization number.

        Returns
        -------
        lifetime : ndarray
            (s ) lifetime.
        """
        w0_ori = self.w0
        step = 1e-5
        self.w0 = w0_ori * (1 - step)
        dw_lo = self.GetDispersion(n=n, nT=nT)
        self.w0 = w0_ori * (1 + step)
        dw_hi = self.GetDispersion(n=n, nT=nT)
        self.w0 = w0_ori
        lifetime = (
            (self.alpha * self.GetDispersion(n=n, nT=nT) + self.gamma * self.mu0dH0)
            * (dw_hi - dw_lo)
            / (w0_ori * 2 * step)
        ) ** -1
        return lifetime

    def GetDecLen(self, n=0, nT=0):
        """Give decay lengths for defined k.
        Decay length is computed as lambda = v_g*tau.
        The result is given in m.

        .. warning::
            Works only when ``kxi.shape[0] >= 2``.

        Parameters
        ----------
        n : int
            Quantization number.
        nT : int, optional
            Waveguide (transversal) quantization number.

        Returns
        -------
        declen : ndarray
            (m ) decay length.
        """
        return self.GetLifetime(n=n, nT=nT) * self.GetGroupVelocity(n=n, nT=nT)

    def GetSecondPerturbation(self, n, nc):
        """Give degenerate dispersion relation based on the secular
        equation (54).
        Output is dispersion relation in the vicinity of the crossing of
        the two different modes.

        Parameters
        ----------
        n : int
            Quantization number.
        nc : int
            Quantization number of the crossing mode.

        Returns
        -------
        wdn, wdnc : tuple[ndarray]
            (rad*Hz) frequencies of corresponding `kxi` for the two
            crossing modes.
        """
        if self.boundary_cond == 4:
            kappa = self.GetPartiallyPinnedKappa(n)
            kappac = self.GetPartiallyPinnedKappa(nc)
        else:
            kappa = n * np.pi / self.d
            kappac = nc * np.pi / self.d
        Om = self.w0 + self.wM * self.A * (kappa**2 + self.kxi**2)
        Omc = self.w0 + self.wM * self.A * (kappac**2 + self.kxi**2)
        Pnnc = self.__GetPropagationVector(n=n, nc=nc)
        Pnn = self.__GetPropagationVector(n=n, nc=n)
        Pncnc = self.__GetPropagationVector(n=nc, nc=nc)
        Qnnc = self.__GetPropagationQVector(n=n, nc=nc)
        wnn = self.GetDispersion(n=n)
        wncnc = self.GetDispersion(n=nc)
        if self.theta == 0:
            wdn = np.sqrt(
                wnn**2
                + wncnc**2
                - np.sqrt(
                    wnn**4
                    - 2 * wnn**2.0 * wncnc**2
                    + wncnc**4
                    + 4 * Om * Omc * Pnnc**2 * self.wM**2
                )
            ) / np.sqrt(2)
            wdnc = np.sqrt(
                wnn**2
                + wncnc**2
                + np.sqrt(
                    wnn**4
                    - 2 * wnn**2.0 * wncnc**2
                    + wncnc**4
                    + 4 * Om * Omc * Pnnc**2 * self.wM**2
                )
            ) / np.sqrt(2)
        elif self.theta == np.pi / 2:
            wdn = (1 / np.sqrt(2)) * (
                np.sqrt(
                    wnn**2
                    + wncnc**2
                    - 2 * Pnnc**2 * self.wM**2
                    - 8 * Qnnc**2 * self.wM**2
                    - np.sqrt(
                        wnn**4
                        + wncnc**4
                        - 4 * (Pnnc**2 + 4 * Qnnc**2) * wncnc**2 * self.wM**2
                        - 2
                        * wnn**2
                        * (wncnc**2 + 2 * (Pnnc**2 + 4 * Qnnc**2) * self.wM**2)
                        + 4
                        * self.wM**2
                        * (
                            Om * (Pnnc**2 + 4 * Qnnc**2) * (2 * Omc + self.wM)
                            + self.wM
                            * (
                                Omc * (Pnnc**2 + 4 * Qnnc**2)
                                + 4
                                * (Pncnc + Pnn - 2 * Pncnc * Pnn)
                                * Qnnc**2
                                * self.wM
                                + Pnnc**2
                                * (1 - Pnn + Pncnc * (-1 + 2 * Pnn) + 16 * Qnnc**2)
                                * self.wM
                            )
                        )
                    )
                )
            )
            wdnc = (1 / np.sqrt(2)) * (
                np.sqrt(
                    wnn**2
                    + wncnc**2
                    - 2 * Pnnc**2 * self.wM**2
                    - 8 * Qnnc**2 * self.wM**2
                    + np.sqrt(
                        wnn**4
                        + wncnc**4
                        - 4 * (Pnnc**2 + 4 * Qnnc**2) * wncnc**2 * self.wM**2
                        - 2
                        * wnn**2
                        * (wncnc**2 + 2 * (Pnnc**2 + 4 * Qnnc**2) * self.wM**2)
                        + 4
                        * self.wM**2
                        * (
                            Om * (Pnnc**2 + 4 * Qnnc**2) * (2 * Omc + self.wM)
                            + self.wM
                            * (
                                Omc * (Pnnc**2 + 4 * Qnnc**2)
                                + 4
                                * (Pncnc + Pnn - 2 * Pncnc * Pnn)
                                * Qnnc**2
                                * self.wM
                                + Pnnc**2
                                * (1 - Pnn + Pncnc * (-1 + 2 * Pnn) + 16 * Qnnc**2)
                                * self.wM
                            )
                        )
                    )
                )
            )
        else:
            raise ValueError(
                "Sorry, for degenerate perturbation you have"
                + " to choose theta = pi/2 or 0."
            )
        return wdn, wdnc

    def GetDensityOfStates(self, n=0, nT=0):
        """Give density of states for given mode.
        Density of states is computed as DoS = 1/v_g.
        Output is density of states in 1D for given dispersion
        characteristics.

        .. warning::
            Works only when ``kxi.shape[0] >= 2``.

        Parameters
        ----------
        n : int
            Quantization number.
        nT : int, optional
            Waveguide (transversal) quantization number.

        Returns
        -------
        dos : ndarray
            (s/m) value proportional to density of states.
        """
        return 1 / self.GetGroupVelocity(n=n, nT=nT)

    def GetBlochFunction(
        self,
        n=0,
        nT=0,
        Nf=200,
        temp=None,
        mu=None,
        lifetime=None,
        w=None,
        margin=0.1,
    ):
        """Gives Bloch function for given mode.

        The Bloch function is calculated by
        :func:`~SpinWaveToolkit.bloch_function` from the dispersion and
        the lifetime of the mode, on a frequency axis with a `margin`
        around the lowest and the highest frequency (including the
        Gilbert broadening).

        Parameters
        ----------
        n : int
            Quantization number.
        nT : int, optional
            Waveguide (transversal) quantization number.
        Nf : int, optional
            Number of frequency levels for the Bloch function.
        temp : float or None, optional
            (K ) temperature for the Bose-Einstein distribution.
            If `temp` or `mu` is None, no distribution is applied.
        mu : float or None, optional
            (J ) chemical potential for the Bose-Einstein distribution.
            If `temp` or `mu` is None, no distribution is applied.
            Otherwise, the Bloch function is weighted by
            ``sqrt(2*n_BE)``, where ``n_BE`` is the Bose-Einstein
            distribution (see :func:`~SpinWaveToolkit.distBE`).
        lifetime : float or array_like or None, optional
            (s ) lifetime of the mode used instead of the one from
            :meth:`GetLifetime`, a single value or one per wavevector
            (e.g. a measured value, or when the calculated lifetime is
            not meaningful).  Default is None.
        w : array_like or None, optional
            (rad*Hz) frequency axis of the Bloch function.  If None,
            `Nf` equidistant points covering the frequencies of the mode
            (broadened by the lifetime) with a margin are used.  Default
            is None.
        margin : float, optional
            () relative margin of the constructed frequency axis (if `w`
            is None), i.e. the fraction of the broadened frequency range
            of the mode added below and above it.  Default is 0.1.

        Returns
        -------
        w : ndarray
            (rad*Hz) frequency axis of the 2D Bloch function (the given
            `w`, or the constructed axis of `Nf` points).
        blochFunc : ndarray
            () 2D Bloch function for given `w` and `kxi` with shape
            ``(Nf, kxi.shape[0])``.
        """
        w_k = self.GetDispersion(n=n, nT=nT)
        if lifetime is None:
            lifetime = self.GetLifetime(n=n, nT=nT)
        return bloch_function(w_k, lifetime, Nf, temp, mu, w, margin)

    def GetExchangeLen(self):
        """Calculate exchange length in meters from the parameter `A`."""
        return np.sqrt(self.A)

    def __GetAk(self):
        """Calculate semi-major axis of the precession ellipse for
        all `kxi`.

        Taking that wk^2 = Ak^2 - |Bk|^2,
        where wk is the frequency `w` from `GetDispersion()` function.
        """
        Fnn = self.__GetFnn(n=0, nc=0, nT=0)

        # gk = 1 - (1 - np.exp(-self.kxi * self.d))
        # return (
        #     self.w0
        #     + self.wM * self.A * self.kxi**2
        #     + self.wM / 2 * (gk * np.sin(self.phi) ** 2 + (1 - gk))
        # )
        return self.w0 + self.wM * self.A * self.kxi**2 + self.wM / 2 * Fnn

    def __GetBk(self):
        """Calculate semi-minor axis of the precession ellipse for
        all `kxi`.

        Taking that wk^2 = Ak^2 - |Bk|^2,
        where wk is the frequency `f` from `GetDispersion()` function.
        """
        Fnn = self.__GetFnn(n=0, nc=0, nT=0)

        # gk = 1 - (1 - np.exp(-self.kxi * self.d))
        # return self.wM / 2 * (gk * np.sin(self.phi) ** 2 - (1 - gk))
        return self.wM / 2 * Fnn

    def GetEllipticity(self):
        """Calculate ellipticity of the precession ellipse for
        all `kxi`.  It is defined such that it falls within [0, 1].
        1 = circular precession,
        0 = elliptical precession with zero minor axis (linear precession).

        Returns
        -------
        ellipticity : ndarray
            () ellipticity for all `kxi`.
        """
        return (self.__GetAk() - np.abs(self.__GetBk())) / (
            self.__GetAk() + np.abs(self.__GetBk())
        )

    def GetCouplingParam(self):
        """Calculate coupling parameter of the parallel pumped
        spin wave modes.

        Vk = gamma * Bk / (2 * wk)

        Returns
        -------
        Vk : float
            (rad*Hz/T) coupling parameter for parallel pumping.
        """
        return self.gamma * self.__GetBk() / (2 * self.GetDispersion(n=0, nT=0))

    def GetThresholdField(self):
        """Calculate threshold field for parallel pumping.

        mu_0 * h_th = w_r / Vk
        (relaxation frequency / coupling parameter)

        Returns
        -------
        mu_0 * h_th : float
            (T ) threshold field for parallel pumping.
        """

        return 2 * np.pi / self.GetLifetime(n=0, nT=0) / abs(self.GetCouplingParam())

    def GetThresholdFieldNonAdiabatic(self, L=1e-6):
        """Threshold field for parallel pumping including
        radiative losses in the non-adiabatic case.

        This is an approximation which only works when
        radiative losses are greater than intrinsic,
        i.e. when: v_g / L >> w_r (relaxation frequency).

        Parameters
        ----------
        L : float
            (m) pumping field localization length.
            (i.e. width of the excitation antenna)

        Returns
        -------
        mu_0 * h_th : float
            (T ) threshold field for parallel pumping including
            radiative losses.
        """

        alfa = np.abs(np.sinc(self.kxi * L / np.pi))
        return (
            self.GetGroupVelocity(n=0, nT=0)
            / (L * self.GetCouplingParam())
            * (np.arccos(alfa) / np.sqrt(1 - alfa**2))
        )

    def set_DE(self):
        """Changes angles theta and phi to match the Damon Eshbach
        geometry, i.e. M || y, Bext || y.
        """
        self.theta, self.phi = np.pi / 2, np.pi / 2
        self.theta_H, self.phi_H = np.pi / 2, np.pi / 2

    def set_BV(self):
        """Changes angles theta and phi to match the backward volume
        geometry, i.e. M || x, Bext || x.
        """
        self.theta, self.phi = np.pi / 2, 0
        self.theta_H, self.phi_H = np.pi / 2, 0

    def set_FV(self):
        """Changes angles theta and phi to match the forward volume
        geometry, i.e. M || z, Bext || z.
        """
        self.theta = 0
        self.theta_H, self.phi_H = 0, 0
