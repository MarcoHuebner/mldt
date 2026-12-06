# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
# cython: cdivision=True
"""Native MLDT forward solve and fused analytic adjoint Jacobian.

See mldt/_system.py for the mathematical formulation and original notation.
This kernel uses the same split phi = H + P, with P(0) = 0, and homogeneous
endpoint unknowns [u0, v0, ..., u_last]. Current is J = -D*phi'; the surface
condition is D*phi'(0) = A*phi(0), with continuous fluence and current at each
interface. The final layer is semi-infinite, and unit illumination gives
reflectance A*u0.

The Python wrapper in mldt/cython.py validates inputs and computes the Fresnel
constant A. Each wavelength is assembled, factorized, and solved independently
in thread-private workspaces, so wavelengths are distributed across OpenMP
threads when the extension is compiled with OpenMP support.

Linear algebra
--------------
The five-diagonal system is factorized by a partially pivoted band LU that
follows LAPACK dgbtf2 (kl = ku = 2) in the same column-major storage with
ldab = 7, where rows 0 and 1 hold pivoting fill-in. Implementing it inline
avoids per-call LAPACK overhead for these small systems and keeps every
OpenMP thread free of external library state. One factorization serves both
the forward solve A*c = b and the adjoint solve A.T*lam = dRd/dc.

Jacobian
--------
Rd = A_bc*c[0] with A(theta)*c = b(theta). For every parameter theta,
dRd/dtheta = lam.T*(db/dtheta - dA/dtheta*c). Rather than differentiating
matrix entries by finite differences, the kernel evaluates G = lam.T*(b - A*c)
with c and lam frozen and propagates its partial derivatives backward through
the assembly (reverse-mode differentiation by hand). The cost per wavelength
is one factorization, two triangular solve pairs, and O(n_layers) scalar work.
"""

import math

import numpy as np

from cython.parallel cimport parallel, prange
from libc.math cimport exp, expm1, fabs, sqrt
from libc.stdlib cimport calloc, free, malloc
from libc.string cimport memset

cdef extern from *:
    """
    #ifndef MLDT_OPENMP
    #define MLDT_OPENMP 0
    #endif
    """
    int MLDT_OPENMP

# Band storage: kl = ku = 2, kv = kl + ku, ldab = 2*kl + ku + 1.
cdef enum:
    KL = 2
    KU = 2
    KV = 4
    LDAB = 7

# Taylor coefficients of (g - h**2)/x and h*(1 - g)/x in odd powers of x,
# where g = x*coth(x) and h = x/sinh(x). The series converge for |x| < pi;
# below the 0.25 cutoff the omitted x**17 terms are under 1e-19 relatively.
cdef double RATE_A_SERIES[8]
cdef double RATE_B_SERIES[8]
RATE_A_SERIES[:] = [
    2.0 / 3.0, -4.0 / 45.0, 4.0 / 315.0, -8.0 / 4725.0, 4.0 / 18711.0,
    -5528.0 / 212837625.0, 8.0 / 2606175.0, -57872.0 / 162820783125.0,
]
RATE_B_SERIES[:] = [
    -1.0 / 3.0, 7.0 / 90.0, -31.0 / 2520.0, 127.0 / 75600.0, -73.0 / 342144.0,
    1414477.0 / 54486432000.0, -8191.0 / 2668723200.0,
    16931177.0 / 47636709120000.0,
]

# Taylor coefficients for phi2(w) = sum_{n>=2} w**(n-2)/n! and its reflected
# form exp(w)*phi2(-w) = sum_{n>=2} (n-1)/n! * w**(n-2), for n = 2..18.
# Through n = 18 the remainder is below 1e-16 relatively for |w| < 1.
cdef double PHI2_SERIES[17]
cdef double PHI2R_SERIES[17]
PHI2_SERIES[:] = [1.0 / math.factorial(n) for n in range(2, 19)]
PHI2R_SERIES[:] = [(n - 1.0) / math.factorial(n) for n in range(2, 19)]


cdef inline double *band(double *ab, int row, int col) noexcept nogil:
    """Return the storage location of matrix entry (row, col)."""
    # For kl = ku = 2 the diagonal sits at storage row 4; rows 0 and 1 reserve
    # fill-in space for pivoting. SciPy's input instead puts the diagonal at
    # row 2 and omits these two workspace rows.
    return &ab[KV + row - col + LDAB * col]


cdef inline void set_band(double *ab, int row, int col, double value) noexcept nogil:
    """Store matrix entry (row, col) in the column-major band buffer."""
    band(ab, row, col)[0] = value


cdef int band_factor(double *ab, int *ipiv, int n) noexcept nogil:
    """Factorize A = P*L*U in place, following LAPACK dgbtf2 for kl = ku = 2.

    Returns 0 on success, or j + 1 when U[j, j] is exactly zero. Fill-in rows
    must be zero on entry, which the assembler guarantees.
    """
    cdef int j, i, c, km, jp, ju = 0, info = 0
    cdef double best, value, scale, pivot_row_value
    for j in range(n):
        km = KL if KL < n - 1 - j else n - 1 - j
        # IDAMAX semantics: the first entry of largest magnitude wins.
        jp = 0
        best = fabs(band(ab, j, j)[0])
        for i in range(1, km + 1):
            value = fabs(band(ab, j + i, j)[0])
            if value > best:
                best = value
                jp = i
        ipiv[j] = j + jp
        if band(ab, j + jp, j)[0] != 0.0:
            c = j + KU + jp
            if c > n - 1:
                c = n - 1
            if c > ju:
                ju = c
            if jp != 0:
                for c in range(j, ju + 1):
                    value = band(ab, j, c)[0]
                    band(ab, j, c)[0] = band(ab, j + jp, c)[0]
                    band(ab, j + jp, c)[0] = value
            if km > 0:
                scale = 1.0 / band(ab, j, j)[0]
                for i in range(1, km + 1):
                    band(ab, j + i, j)[0] *= scale
                for c in range(j + 1, ju + 1):
                    pivot_row_value = band(ab, j, c)[0]
                    if pivot_row_value != 0.0:
                        for i in range(1, km + 1):
                            band(ab, j + i, c)[0] -= band(ab, j + i, j)[0] * pivot_row_value
        elif info == 0:
            info = j + 1
    return info


cdef void band_solve(double *ab, int *ipiv, int n, double *b) noexcept nogil:
    """Solve A*x = b in place from band_factor output (dgbtrs, trans = 'N')."""
    cdef int j, i, lm, l, lo
    cdef double value
    for j in range(n - 1):
        lm = KL if KL < n - 1 - j else n - 1 - j
        l = ipiv[j]
        if l != j:
            value = b[l]
            b[l] = b[j]
            b[j] = value
        for i in range(1, lm + 1):
            b[j + i] -= band(ab, j + i, j)[0] * b[j]
    for j in range(n - 1, -1, -1):
        b[j] /= band(ab, j, j)[0]
        lo = j - KV if j - KV > 0 else 0
        for i in range(lo, j):
            b[i] -= band(ab, i, j)[0] * b[j]


cdef void band_solve_transposed(double *ab, int *ipiv, int n, double *b) noexcept nogil:
    """Solve A.T*x = b in place from band_factor output (dgbtrs, trans = 'T')."""
    cdef int j, i, lm, l, lo
    cdef double value
    for j in range(n):
        value = b[j]
        lo = j - KV if j - KV > 0 else 0
        for i in range(lo, j):
            value -= band(ab, i, j)[0] * b[i]
        b[j] = value / band(ab, j, j)[0]
    for j in range(n - 2, -1, -1):
        lm = KL if KL < n - 1 - j else n - 1 - j
        value = b[j]
        for i in range(1, lm + 1):
            value -= band(ab, j + i, j)[0] * b[j + i]
        b[j] = value
        l = ipiv[j]
        if l != j:
            value = b[l]
            b[l] = b[j]
            b[j] = value


cdef inline void endpoint_rates(
    double lam, double thickness, double *left, double *cross
) noexcept nogil:
    """Write a = lam*coth(lam*d) and b = lam/sinh(lam*d) to output pointers."""
    # H'(0) = -a*u + b*v and H'(d) = -b*u + a*v for u = H(0), v = H(d).
    cdef double x = lam * thickness
    cdef double x2
    cdef double decay
    cdef double denom
    # Series through x**4 has relative remainder O(x**6); both rates approach
    # 1/d at zero absorption. Decaying exponentials avoid thick-layer overflow.
    if fabs(x) < 1e-4:
        x2 = x * x
        left[0] = (1.0 + x2 / 3.0 - x2 * x2 / 45.0) / thickness
        cross[0] = (1.0 - x2 / 6.0 + 7.0 * x2 * x2 / 360.0) / thickness
    else:
        decay = exp(-x)
        denom = -expm1(-2.0 * x)
        left[0] = lam * (1.0 + decay * decay) / denom
        cross[0] = lam * 2.0 * decay / denom


cdef inline void endpoint_rate_partials(
    double lam, double thickness, double left, double cross,
    double *left_lam, double *left_d, double *cross_lam, double *cross_d,
) noexcept nogil:
    """Write partial derivatives of the endpoint rates a and b.

    With x = lam*d, g = a*d = x*coth(x), and h = b*d = x/sinh(x):
    da/dlam = (g - h**2)/x, db/dlam = h*(1 - g)/x, da/dd = -h**2/d**2, and
    db/dd = -g*h/d**2. The thickness partials are cancellation free; the
    absorption partials use a series below x = 0.25 to avoid cancellation.
    """
    cdef double x = lam * thickness
    cdef double g = left * thickness
    cdef double h = cross * thickness
    cdef double x2, sa, sb
    cdef int i
    left_d[0] = -h * h / (thickness * thickness)
    cross_d[0] = -g * h / (thickness * thickness)
    if fabs(x) < 0.25:
        x2 = x * x
        sa = RATE_A_SERIES[7]
        sb = RATE_B_SERIES[7]
        for i in range(6, -1, -1):
            sa = sa * x2 + RATE_A_SERIES[i]
            sb = sb * x2 + RATE_B_SERIES[i]
        left_lam[0] = sa * x
        cross_lam[0] = sb * x
    else:
        left_lam[0] = (g - h * h) / x
        cross_lam[0] = h * (1.0 - g) / x


cdef inline void source_terms(
    double lam, double mu, double distance, double *value, double *derivative
) noexcept nogil:
    """Write P/F and P'/F at local depth distance to output pointers."""
    # P/F = (exp(-mu*z) - exp(-lam*z))/(lam**2 - mu**2).
    # The shifted source preserves the original solution while making P(0) = 0.
    cdef double gap = fabs(lam - mu)
    cdef double az = gap * distance
    cdef double h
    cdef double base
    cdef double exp_base
    # Evaluate h = (1 - exp(-gap*z))/gap by series for small gap*z.
    # Resonance means lam == mu: h -> z, and P/F -> z*exp(-lam*z)/(2*lam).
    # The relative series remainder O((gap*z)**3/24) is below float64 precision.
    if az <= 1e-7:
        h = distance - gap * distance * distance / 2.0
        h += gap * gap * distance * distance * distance / 6.0
    else:
        h = -expm1(-az) / gap
    base = lam if lam < mu else mu
    exp_base = exp(-base * distance)
    value[0] = exp_base * h / (lam + mu)
    derivative[0] = exp_base * (exp(-az) - base * h) / (lam + mu)


cdef inline double phi2(double w) noexcept nogil:
    """Return (exp(w) - 1 - w)/w**2 for w <= 0, stable near zero."""
    cdef double s
    cdef int i
    if fabs(w) < 1.0:
        s = PHI2_SERIES[16]
        for i in range(15, -1, -1):
            s = s * w + PHI2_SERIES[i]
        return s
    return (expm1(w) - w) / (w * w)


cdef inline double phi2_reflected(double w) noexcept nogil:
    """Return exp(w)*phi2(-w) = (1 - exp(w) + w*exp(w))/w**2 for w <= 0."""
    # The closed form is safe once |w| >= 1 because its two exponential
    # terms no longer nearly cancel.
    cdef double s
    cdef int i
    if fabs(w) < 1.0:
        s = PHI2R_SERIES[16]
        for i in range(15, -1, -1):
            s = s * w + PHI2R_SERIES[i]
        return s
    return (w * exp(w) - expm1(w)) / (w * w)


cdef inline void source_partials(
    double lam, double mu, double distance, double p, double q,
    double *p_lam, double *p_mu, double *q_lam, double *q_mu,
) noexcept nogil:
    """Write lam and mu partials of p = P/F and q = P'/F at depth distance.

    With f(t) = exp(-t*z), p = -f[lam, mu]/(lam + mu) and, for k(t) = t*f(t),
    q = k[lam, mu]/(lam + mu), where brackets are divided differences. Their
    partials need the confluent second divided differences f[lam, lam, mu]
    and f[lam, mu, mu], which are evaluated about the smaller rate m with
    w = -z*|lam - mu| <= 0: f[m, m, M] = exp(-m*z)*z**2*phi2(w) and
    f[m, M, M] = exp(-m*z)*z**2*exp(w)*phi2(-w). Both are finite at resonance.
    The z partials follow from the ODE: dp/dz = q, dq/dz = lam**2*p - exp(-mu*z).
    """
    cdef double s = lam + mu
    cdef double base = lam if lam < mu else mu
    cdef double w = -distance * fabs(lam - mu)
    cdef double scale = exp(-base * distance) * distance * distance
    cdef double f_mmM = scale * phi2(w)
    cdef double f_mMM = scale * phi2_reflected(w)
    cdef double f_lm = -s * p
    cdef double f_llm, f_lmm
    if lam <= mu:
        f_llm = f_mmM
        f_lmm = f_mMM
    else:
        f_llm = f_mMM
        f_lmm = f_mmM
    p_lam[0] = -(f_llm + p) / s
    p_mu[0] = -(f_lmm + p) / s
    # Leibniz rule: (t*f)[x0, x1, x2] = x0*f[x0, x1, x2] + f[x1, x2].
    q_lam[0] = (lam * f_llm + f_lm - q) / s
    q_mu[0] = (mu * f_lmm + f_lm - q) / s


cdef struct Workspace:
    # Per-layer optical quantities (nl entries).
    double *mutr
    double *diffusion
    double *lam
    double *forcing
    double *dp_left
    # Per-finite-layer source values and endpoint rates (nf entries).
    double *p_unit
    double *dp_unit
    double *rate_left
    double *rate_cross
    # Band matrix (7*ncoef), solution c, and adjoint lam (ncoef each).
    double *ab
    double *coef
    double *adj
    # Reverse-mode accumulators (nl or nf entries).
    double *bar_d
    double *bar_lam
    double *bar_mu
    double *bar_f
    double *bar_dpl
    double *bar_a
    double *bar_b
    double *bar_pr
    double *bar_dpr
    double *bar_thick
    int *ipiv
    double *block
    int *iblock


cdef Workspace *workspace_new(int nl, int jacobian) noexcept nogil:
    """Allocate one thread-private workspace, or return NULL."""
    cdef int nf = nl - 1
    cdef int ncoef = 2 * nf + 1
    cdef size_t total = 5 * nl + 4 * nf + (LDAB + 2) * ncoef
    cdef double *p
    cdef Workspace *ws = <Workspace *>malloc(sizeof(Workspace))
    if ws == NULL:
        return NULL
    if jacobian:
        total += 5 * nl + 5 * nf
    ws.block = <double *>malloc(total * sizeof(double))
    ws.iblock = <int *>malloc(ncoef * sizeof(int))
    if ws.block == NULL or ws.iblock == NULL:
        free(ws.block)
        free(ws.iblock)
        free(ws)
        return NULL
    p = ws.block
    ws.mutr = p; p += nl
    ws.diffusion = p; p += nl
    ws.lam = p; p += nl
    ws.forcing = p; p += nl
    ws.dp_left = p; p += nl
    ws.p_unit = p; p += nf
    ws.dp_unit = p; p += nf
    ws.rate_left = p; p += nf
    ws.rate_cross = p; p += nf
    ws.ab = p; p += LDAB * ncoef
    ws.coef = p; p += ncoef
    ws.adj = p; p += ncoef
    if jacobian:
        ws.bar_d = p; p += nl
        ws.bar_lam = p; p += nl
        ws.bar_mu = p; p += nl
        ws.bar_f = p; p += nl
        ws.bar_dpl = p; p += nl
        ws.bar_a = p; p += nf
        ws.bar_b = p; p += nf
        ws.bar_pr = p; p += nf
        ws.bar_dpr = p; p += nf
        ws.bar_thick = p; p += nf
    ws.ipiv = ws.iblock
    return ws


cdef void workspace_free(Workspace *ws) noexcept nogil:
    """Release a workspace from workspace_new; NULL is ignored."""
    if ws != NULL:
        free(ws.block)
        free(ws.iblock)
        free(ws)


cdef void assemble(
    const double *mua, const double *musp, const double *thick,
    double boundary, int nl, Workspace *ws,
) noexcept nogil:
    """Fill layer quantities, band matrix, and right-hand side (in ws.coef)."""
    cdef int nf = nl - 1
    cdef int ncoef = 2 * nf + 1
    cdef int k, r1, r2, col
    cdef double cumulative = 1.0
    cdef double *ab = ws.ab
    cdef double *rhs = ws.coef
    cdef double *diffusion = ws.diffusion
    cdef double *rate_left = ws.rate_left
    cdef double *rate_cross = ws.rate_cross
    for k in range(nl):
        ws.mutr[k] = mua[k] + musp[k]
        diffusion[k] = 1.0 / (3.0 * ws.mutr[k])
        ws.lam[k] = sqrt(3.0 * mua[k] * ws.mutr[k])
        ws.forcing[k] = cumulative * musp[k] / diffusion[k]
        # P'(0) = F/(lam + mu) remains finite at resonance.
        ws.dp_left[k] = ws.forcing[k] / (ws.lam[k] + ws.mutr[k])
        if k < nf:
            cumulative *= exp(-ws.mutr[k] * thick[k])
    for k in range(nf):
        source_terms(ws.lam[k], ws.mutr[k], thick[k], &ws.p_unit[k], &ws.dp_unit[k])
        endpoint_rates(ws.lam[k], thick[k], &rate_left[k], &rate_cross[k])

    # Band factorization overwrites ab, so every entry is rebuilt from zero.
    memset(ab, 0, LDAB * ncoef * sizeof(double))
    memset(rhs, 0, ncoef * sizeof(double))
    rhs[0] = diffusion[0] * ws.dp_left[0]
    if nf == 0:
        # A single semi-infinite layer: (D*lam + A)*u = D*P'(0).
        set_band(ab, 0, 0, diffusion[0] * ws.lam[0] + boundary)
        return
    # Surface row: (D*a + A)*u - D*b*v = D*P'(0).
    set_band(ab, 0, 0, diffusion[0] * rate_left[0] + boundary)
    set_band(ab, 0, 1, -diffusion[0] * rate_cross[0])
    for k in range(nf):
        r1 = 2 * k + 1
        r2 = r1 + 1
        col = 2 * k
        # Fluence continuity: v_k + P_k(d_k) = u_(k+1).
        set_band(ab, r1, col + 1, 1.0)
        set_band(ab, r1, col + 2, -1.0)
        rhs[r1] = -ws.forcing[k] * ws.p_unit[k]
        # Current continuity: -D_k*phi_k'(d_k) = -D_(k+1)*phi_(k+1)'(0).
        set_band(ab, r2, col, diffusion[k] * rate_cross[k])
        set_band(ab, r2, col + 1, -diffusion[k] * rate_left[k])
        if k + 1 < nf:
            set_band(ab, r2, col + 2, -diffusion[k + 1] * rate_left[k + 1])
            set_band(ab, r2, col + 3, diffusion[k + 1] * rate_cross[k + 1])
        else:
            # The last layer has H'(0) = -lam*u and no growing mode.
            set_band(ab, r2, col + 2, -diffusion[k + 1] * ws.lam[k + 1])
        rhs[r2] = (
            diffusion[k] * ws.forcing[k] * ws.dp_unit[k]
            - diffusion[k + 1] * ws.dp_left[k + 1]
        )


cdef int forward_one(
    const double *mua, const double *musp, const double *thick,
    double boundary, int nl, Workspace *ws, double *rd,
) noexcept nogil:
    """Solve one wavelength; return 0 or the band_factor singularity code."""
    cdef int ncoef = 2 * nl - 1
    cdef int info
    assemble(mua, musp, thick, boundary, nl, ws)
    info = band_factor(ws.ab, ws.ipiv, ncoef)
    if info != 0:
        return info
    band_solve(ws.ab, ws.ipiv, ncoef, ws.coef)
    # P(0) = 0, so coef[0] is surface fluence after the solve.
    rd[0] = boundary * ws.coef[0]
    return 0


cdef int jacobian_one(
    const double *mua, const double *musp, const double *thick,
    double boundary, int nl, Workspace *ws,
    double *rd, double *d_mua, double *d_musp, double *d_thick,
) noexcept nogil:
    """Solve one wavelength and its reflectance gradient by the adjoint method."""
    cdef int nf = nl - 1
    cdef int ncoef = 2 * nf + 1
    cdef int info, k, kk
    cdef double l0, lf, lc, u, v, u1, v1, r
    cdef double a_lam, a_d, b_lam, b_d, p_lam, p_mu, q_lam, q_mu
    cdef double fk, lamk, muk, s, t, suffix
    cdef double *c = ws.coef
    cdef double *adj = ws.adj
    cdef double *D = ws.diffusion
    cdef double *a = ws.rate_left
    cdef double *b = ws.rate_cross

    info = forward_one(mua, musp, thick, boundary, nl, ws, rd)
    if info != 0:
        return info
    # Adjoint: A.T*lam = dRd/dc = boundary*e0, reusing the LU factors.
    memset(adj, 0, ncoef * sizeof(double))
    adj[0] = boundary
    band_solve_transposed(ws.ab, ws.ipiv, ncoef, adj)

    memset(ws.bar_d, 0, 5 * nl * sizeof(double))  # bar_d .. bar_dpl
    if nf:
        memset(ws.bar_a, 0, 5 * nf * sizeof(double))  # bar_a .. bar_thick

    # Reverse pass through G = lam.T*(b - A*c), with c and lam frozen.
    l0 = adj[0]
    u = c[0]
    ws.bar_dpl[0] += l0 * D[0]
    if nf == 0:
        # Surface row (D*lam + A)*u = D*P'(0).
        ws.bar_d[0] += l0 * (ws.dp_left[0] - ws.lam[0] * u)
        ws.bar_lam[0] += -l0 * D[0] * u
    else:
        v = c[1]
        ws.bar_d[0] += l0 * (ws.dp_left[0] - a[0] * u + b[0] * v)
        ws.bar_a[0] += -l0 * D[0] * u
        ws.bar_b[0] += l0 * D[0] * v
    for k in range(nf):
        lf = adj[2 * k + 1]
        lc = adj[2 * k + 2]
        u = c[2 * k]
        v = c[2 * k + 1]
        u1 = c[2 * k + 2]
        # Fluence row: only the right-hand side -P_k(d_k) depends on parameters.
        ws.bar_pr[k] += -lf
        # Current row, left layer: D_k*b_k*u_k - D_k*a_k*v_k = D_k*P_k'(d_k) - ...
        ws.bar_dpr[k] += lc * D[k]
        ws.bar_d[k] += lc * (ws.forcing[k] * ws.dp_unit[k] - b[k] * u + a[k] * v)
        ws.bar_b[k] += -lc * D[k] * u
        ws.bar_a[k] += lc * D[k] * v
        # Current row, right layer.
        ws.bar_dpl[k + 1] += -lc * D[k + 1]
        if k + 1 < nf:
            v1 = c[2 * k + 3]
            ws.bar_d[k + 1] += lc * (-ws.dp_left[k + 1] + a[k + 1] * u1 - b[k + 1] * v1)
            ws.bar_a[k + 1] += lc * D[k + 1] * u1
            ws.bar_b[k + 1] += -lc * D[k + 1] * v1
        else:
            ws.bar_d[k + 1] += lc * (-ws.dp_left[k + 1] + ws.lam[k + 1] * u1)
            ws.bar_lam[k + 1] += lc * D[k + 1] * u1

    # Finite-layer rates and particular-source endpoint values.
    for k in range(nf):
        lamk = ws.lam[k]
        muk = ws.mutr[k]
        fk = ws.forcing[k]
        endpoint_rate_partials(lamk, thick[k], a[k], b[k], &a_lam, &a_d, &b_lam, &b_d)
        ws.bar_lam[k] += ws.bar_a[k] * a_lam + ws.bar_b[k] * b_lam
        ws.bar_thick[k] += ws.bar_a[k] * a_d + ws.bar_b[k] * b_d
        source_partials(
            lamk, muk, thick[k], ws.p_unit[k], ws.dp_unit[k], &p_lam, &p_mu, &q_lam, &q_mu
        )
        # P_k(d) = F*p and P_k'(d) = F*q; d/dz: p' = q, q' = lam**2*p - exp(-mu*z).
        ws.bar_f[k] += ws.bar_pr[k] * ws.p_unit[k] + ws.bar_dpr[k] * ws.dp_unit[k]
        ws.bar_lam[k] += fk * (ws.bar_pr[k] * p_lam + ws.bar_dpr[k] * q_lam)
        ws.bar_mu[k] += fk * (ws.bar_pr[k] * p_mu + ws.bar_dpr[k] * q_mu)
        ws.bar_thick[k] += fk * (
            ws.bar_pr[k] * ws.dp_unit[k]
            + ws.bar_dpr[k] * (lamk * lamk * ws.p_unit[k] - exp(-muk * thick[k]))
        )

    # Surface slope P'(0) = F/(lam + mu), forcing F = 3*C*musp*mu with
    # C = exp(-sum_{j<k} mu_j*d_j), D = 1/(3*mu), and lam**2 = 3*mua*mu.
    suffix = 0.0
    for kk in range(nl):
        k = nl - 1 - kk
        lamk = ws.lam[k]
        muk = ws.mutr[k]
        fk = ws.forcing[k]
        s = lamk + muk
        ws.bar_f[k] += ws.bar_dpl[k] / s
        t = ws.bar_dpl[k] * fk / (s * s)
        ws.bar_lam[k] -= t
        ws.bar_mu[k] -= t
        # Attenuation from layers above: suffix = sum_{i>k} bar_f_i*F_i.
        if k < nf:
            ws.bar_mu[k] -= thick[k] * suffix
            ws.bar_thick[k] -= muk * suffix
        suffix += ws.bar_f[k] * fk
        ws.bar_mu[k] += ws.bar_f[k] * fk / muk
        ws.bar_mu[k] -= ws.bar_d[k] * D[k] / muk
        # dlam/dmu at fixed mua is lam/(2*mu); dlam/dmua at fixed mu is
        # lam/(2*mua). Positive absorption is required by the wrapper.
        ws.bar_mu[k] += ws.bar_lam[k] * lamk / (2.0 * muk)
        d_mua[k] = ws.bar_mu[k] + ws.bar_lam[k] * lamk / (2.0 * mua[k])
        d_musp[k] = ws.bar_mu[k] + ws.bar_f[k] * fk / musp[k]
    for k in range(nf):
        d_thick[k] = ws.bar_thick[k]
    return 0


def reflectance(
    double[:, ::1] mua,
    double[:, ::1] musp,
    double[::1] thicknesses,
    double boundary_constant,
    int num_threads=1,
) -> np.ndarray:
    """Return float64 reflectance (n_wavelengths,) for validated optical inputs.

    mua and musp are float64 arrays (n_wavelengths, n_layers) contiguous along
    the layer axis. thicknesses is a contiguous float64 vector of n_layers - 1
    positive thicknesses. boundary_constant is the scalar Fresnel constant A.
    The wrapper enforces shapes and physical domains before entering this
    kernel, whose bounds checks are disabled. Inputs are read without mutation.
    num_threads > 1 distributes wavelengths across OpenMP threads.
    """
    cdef int nw = mua.shape[0]
    cdef int nl = mua.shape[1]
    cdef int w, failed
    cdef int *status = <int *>calloc(nw if nw > 0 else 1, sizeof(int))
    cdef Workspace *ws = NULL
    cdef object result_array = np.empty(nw, dtype=np.float64)
    cdef double[::1] result = result_array
    cdef const double *thick = &thicknesses[0] if thicknesses.shape[0] else NULL
    if status == NULL:
        raise MemoryError("unable to allocate native MLDT workspace")
    if num_threads < 1:
        num_threads = 1

    with nogil, parallel(num_threads=num_threads):
        # Assignments inside parallel() make ws a thread-private pointer.
        ws = workspace_new(nl, 0)
        for w in prange(nw, schedule="static"):
            if ws == NULL:
                status[w] = -1
                continue
            status[w] = forward_one(
                &mua[w, 0], &musp[w, 0], thick, boundary_constant, nl, ws, &result[w]
            )
        workspace_free(ws)

    failed = _first_failure(status, nw)
    free(status)
    return _finish(result_array, failed)


def reflectance_jacobian(
    double[:, ::1] mua,
    double[:, ::1] musp,
    double[::1] thicknesses,
    double boundary_constant,
    int num_threads=1,
):
    """Return (rd, d_mua, d_musp, d_thickness) from one fused adjoint pass.

    Inputs follow reflectance; mua must additionally be strictly positive.
    d_mua and d_musp have shape (n_wavelengths, n_layers); d_thickness has
    shape (n_wavelengths, n_layers - 1) and is not summed over wavelengths.
    """
    cdef int nw = mua.shape[0]
    cdef int nl = mua.shape[1]
    cdef int nf = nl - 1
    cdef int w, failed
    cdef int *status = <int *>calloc(nw if nw > 0 else 1, sizeof(int))
    cdef Workspace *ws = NULL
    cdef object rd_array = np.empty(nw, dtype=np.float64)
    cdef object dm_array = np.empty((nw, nl), dtype=np.float64)
    cdef object ds_array = np.empty((nw, nl), dtype=np.float64)
    cdef object dd_array = np.empty((nw, nf), dtype=np.float64)
    cdef double[::1] rd = rd_array
    cdef double[:, ::1] dm = dm_array
    cdef double[:, ::1] ds = ds_array
    cdef double[:, ::1] dd_view = dd_array
    # A single layer has no thickness columns; its row pointers are unused.
    cdef double *dd = &dd_view[0, 0] if nf else NULL
    cdef const double *thick = &thicknesses[0] if nf else NULL
    if status == NULL:
        raise MemoryError("unable to allocate native MLDT workspace")
    if num_threads < 1:
        num_threads = 1

    with nogil, parallel(num_threads=num_threads):
        # Assignments inside parallel() make ws a thread-private pointer.
        ws = workspace_new(nl, 1)
        for w in prange(nw, schedule="static"):
            if ws == NULL:
                status[w] = -1
                continue
            status[w] = jacobian_one(
                &mua[w, 0], &musp[w, 0], thick, boundary_constant, nl, ws,
                &rd[w], &dm[w, 0], &ds[w, 0], dd + w * nf if nf else NULL,
            )
        workspace_free(ws)

    failed = _first_failure(status, nw)
    free(status)
    return _finish(rd_array, failed), dm_array, ds_array, dd_array


cdef int _first_failure(int *status, int nw) noexcept:
    """Return the first wavelength with a nonzero status, or -1."""
    cdef int w
    for w in range(nw):
        if status[w] != 0:
            if status[w] < 0:
                return -2
            return w
    return -1


cdef object _finish(object result, int failed):
    """Raise for allocation or singular-system failures; otherwise pass through."""
    if failed == -2:
        raise MemoryError("unable to allocate native MLDT workspace")
    if failed >= 0:
        raise np.linalg.LinAlgError(
            f"native MLDT banded system is singular at wavelength index {failed}"
        )
    return result


def openmp_enabled() -> bool:
    """Report whether the extension was compiled with OpenMP support."""
    return bool(MLDT_OPENMP)


def backend_info() -> dict[str, str | bool]:
    """Return implementation details for the native backend."""
    return {
        "implementation": "native-cython-banded",
        "linear_solver": "inline partially pivoted band LU (dgbtf2 equivalent)",
        "jacobian": "fused analytic adjoint",
        "openmp": bool(MLDT_OPENMP),
    }
