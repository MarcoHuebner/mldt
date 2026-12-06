"""Fused native adjoint Jacobian and OpenMP scheduling of the Cython backend."""

import numpy as np
import pytest

from mldt import cython
from mldt._jacobian import adjoint
from mldt._validation import validate_numpy
from mldt.numpy import reflectance

pytestmark = pytest.mark.skipif(
    not cython.is_available(), reason="optional native extension unavailable"
)


def _case(
    rng: np.random.Generator,
    nw: int,
    nl: int,
    mua: tuple[float, float] = (0.001, 0.5),
    musp: tuple[float, float] = (0.3, 30.0),
    d: tuple[float, float] = (0.01, 0.3),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        rng.uniform(*mua, (nw, nl)),
        rng.uniform(*musp, (nw, nl)),
        rng.uniform(*d, nl - 1),
    )


def _scaled_error(actual: np.ndarray, expected: np.ndarray) -> float:
    """Maximum absolute error relative to the largest expected magnitude."""
    return float(np.max(np.abs(actual - expected)) / np.max(np.abs(expected)))


@pytest.mark.parametrize("nl", [1, 2, 3, 10])
def test_native_jacobian_matches_finite_difference_oracle(nl: int) -> None:
    """Agree with the finite-difference adjoint oracle to its truncation error."""
    rng = np.random.default_rng(100 + nl)
    mua, musp, d = _case(rng, 12, nl)
    native = cython.reflectance_jacobian(mua, musp, d, 1.4)
    oracle = adjoint(validate_numpy(mua, musp, d, 1.4))
    np.testing.assert_allclose(native.reflectance, reflectance(mua, musp, d, 1.4), rtol=1e-13)
    assert _scaled_error(native.d_mua, oracle.d_mua) < 1e-7
    assert _scaled_error(native.d_musp, oracle.d_musp) < 1e-6
    if nl > 1:
        assert _scaled_error(native.d_thickness, oracle.d_thickness) < 1e-7
    assert native.d_thickness.shape == (12, nl - 1)


def test_native_jacobian_matches_torch_autograd() -> None:
    """Match exact reverse-mode derivatives of the Torch backend tightly."""
    torch = pytest.importorskip("torch")
    from mldt.torch import reflectance as torch_reflectance

    rng = np.random.default_rng(7)
    mua, musp, d = _case(rng, 20, 6)
    tm, ts, td = (torch.tensor(x, requires_grad=True) for x in (mua, musp, d))
    torch_reflectance(tm, ts, td, 1.4).sum().backward()
    native = cython.reflectance_jacobian(mua, musp, d, 1.4)
    assert _scaled_error(native.d_mua, tm.grad.numpy()) < 1e-11
    assert _scaled_error(native.d_musp, ts.grad.numpy()) < 1e-11
    assert _scaled_error(native.d_thickness.sum(0), td.grad.numpy()) < 1e-11


@pytest.mark.parametrize("relative_offset", [0.0, 1e-9, 1e-6, 1e-3])
def test_native_jacobian_is_finite_and_accurate_at_source_resonance(
    relative_offset: float,
) -> None:
    """Differentiate through lam == mu (musp = 2*mua) without cancellation."""
    rng = np.random.default_rng(11)
    mua = rng.uniform(0.1, 1.0, (3, 4))
    musp = 2.0 * mua * (1.0 + relative_offset)
    d = rng.uniform(0.05, 1.0, 3)
    native = cython.reflectance_jacobian(mua, musp, d, 1.4)
    assert np.isfinite(native.d_mua).all() and np.isfinite(native.d_musp).all()
    # Independent fourth-order central differences of the stable forward solve.
    for w, k in ((0, 0), (1, 2), (2, 3)):
        for name, array, grad in (("mua", mua, native.d_mua), ("musp", musp, native.d_musp)):
            h = 1e-4 * array[w, k]
            samples = []
            for step in (2.0, 1.0, -1.0, -2.0):
                changed = array.copy()
                changed[w, k] += step * h
                args = (changed, musp) if name == "mua" else (mua, changed)
                samples.append(reflectance(*args, d, 1.4)[w])
            expected = (-samples[0] + 8 * samples[1] - 8 * samples[2] + samples[3]) / (12 * h)
            assert grad[w, k] == pytest.approx(expected, rel=1e-7, abs=1e-12)


def test_native_jacobian_handles_optically_thick_layers() -> None:
    """Stay finite where growing exponentials would overflow."""
    rng = np.random.default_rng(5)
    mua, musp, d = _case(rng, 4, 4, mua=(0.5, 5.0), musp=(1.0, 30.0), d=(5.0, 50.0))
    native = cython.reflectance_jacobian(mua, musp, d, 1.4)
    for array in (native.reflectance, native.d_mua, native.d_musp, native.d_thickness):
        assert np.isfinite(array).all()


def test_native_forward_matches_numpy_for_many_layers() -> None:
    """Agree with the NumPy/SciPy solver on a 101-layer system."""
    rng = np.random.default_rng(3)
    mua, musp, d = _case(rng, 8, 101, d=(0.0005, 0.01))
    np.testing.assert_allclose(
        cython.reflectance(mua, musp, d, 1.4), reflectance(mua, musp, d, 1.4), rtol=1e-11
    )


def test_threaded_results_are_bitwise_identical_to_serial() -> None:
    """Distribute wavelengths across threads without changing any result."""
    rng = np.random.default_rng(9)
    mua, musp, d = _case(rng, 257, 5)
    serial_rd = cython.reflectance(mua, musp, d, 1.4, num_threads=1)
    threaded_rd = cython.reflectance(mua, musp, d, 1.4, num_threads=4)
    assert np.array_equal(serial_rd, threaded_rd)
    serial = cython.reflectance_jacobian(mua, musp, d, 1.4, num_threads=1)
    threaded = cython.reflectance_jacobian(mua, musp, d, 1.4, num_threads=4)
    for field in ("reflectance", "d_mua", "d_musp", "d_thickness"):
        assert np.array_equal(getattr(serial, field), getattr(threaded, field))


def test_thread_count_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Respect explicit counts, environment caps, and the work threshold."""
    with pytest.raises(ValueError, match="num_threads"):
        cython.reflectance([[0.1]], [[1.0]], [], 1.4, num_threads=0)
    assert cython._thread_count((10, 3), 6) == 6
    monkeypatch.setenv("MLDT_NUM_THREADS", "3")
    expected = 3 if cython._core.openmp_enabled() else 1
    assert cython._thread_count((100_000, 20), None) == expected
    assert cython._thread_count((1, 3), None) == 1


def test_singular_system_reports_wavelength() -> None:
    """Report LU breakdown rather than returning non-finite values."""
    from mldt._native import core

    # The one-layer pivot is D*lam + A. Zero absorption (lam = 0) with A = 0
    # makes it exactly zero under any rounding; cancelling A = -D*lam instead
    # is not, because compilers may fuse D*lam + A into an FMA (Apple Clang
    # does by default on arm64), which leaves a ~1e-17 residual pivot.
    mua = np.array([[0.1], [0.0]])
    musp = np.array([[1.0], [1.0]])
    with pytest.raises(np.linalg.LinAlgError, match="wavelength index 1"):
        core.reflectance(mua, musp, np.empty(0), 0.0, 1)
