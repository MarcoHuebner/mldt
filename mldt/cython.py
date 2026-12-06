"""Optional compiled backend and explicit Jacobian API."""

import os

import numpy as np
import numpy.typing as npt

from ._validation import require_positive_absorption, validate_numpy
from .boundary import partial_current_constant
from .types import ReflectanceJacobian

try:
    from ._native import core as _core
except ImportError as exc:  # pragma: no cover - environment dependent
    _core = None
    _native_error = exc
else:
    _native_error = None


def is_available() -> bool:
    """Report whether the optional native backend can be imported."""
    return _core is not None


def _require_native() -> None:
    """Load the native backend or raise an actionable installation error."""
    if _core is None:
        raise ImportError(
            "the optional MLDT native extension is not installed; reinstall "
            "with native build support or use mldt.numpy.reflectance"
        ) from _native_error


# Minimum layer-wavelength products per OpenMP thread. Below this, thread
# start-up costs more than the work it distributes (tuned on a 16-core CPU).
_WORK_PER_THREAD = 512


def _default_max_threads() -> int:
    """Return the thread cap from MLDT_NUM_THREADS, OMP_NUM_THREADS, or CPUs.

    Without an explicit setting, half the CPUs available to this process are
    used: SMT siblings add little to this arithmetic-bound kernel, and leaving
    headroom avoids stalls from other spinning thread pools.
    """
    for name in ("MLDT_NUM_THREADS", "OMP_NUM_THREADS"):
        value = os.environ.get(name, "").split(",")[0].strip()
        if value.isdigit() and int(value) > 0:
            return int(value)
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - non-Linux platforms
        available = os.cpu_count() or 1
    return max(1, available // 2)


def _thread_count(shape: tuple[int, int], num_threads: int | None) -> int:
    """Choose the OpenMP thread count for a (wavelengths, layers) problem."""
    if num_threads is not None:
        if int(num_threads) < 1:
            raise ValueError("num_threads must be a positive integer")
        return int(num_threads)
    if not _core.openmp_enabled():
        return 1
    work_limited = max(1, (shape[0] * shape[1]) // _WORK_PER_THREAD)
    return min(work_limited, shape[0], _default_max_threads())


def reflectance(
    mua: npt.ArrayLike,
    musp: npt.ArrayLike,
    thicknesses: npt.ArrayLike,
    refractive_index: float,
    *,
    outside_refractive_index: float = 1.0,
    num_threads: int | None = None,
) -> np.ndarray:
    """Compute reflectance with the optional native backend.

    ``num_threads`` overrides the automatic OpenMP thread count; it has no
    effect when the extension was built without OpenMP.
    """
    # Fail early when the optional extension is unavailable, then normalize
    # inputs through the same validation path as the NumPy backend.
    _require_native()
    inputs = validate_numpy(mua, musp, thicknesses, refractive_index, outside_refractive_index)
    # The native kernel receives the scalar boundary constant, not indices.
    boundary = partial_current_constant(inputs.refractive_index, inputs.outside_refractive_index)
    return _core.reflectance(
        inputs.mua,
        inputs.musp,
        inputs.thicknesses,
        boundary,
        _thread_count(inputs.mua.shape, num_threads),
    )


def reflectance_jacobian(
    mua: npt.ArrayLike,
    musp: npt.ArrayLike,
    thicknesses: npt.ArrayLike,
    refractive_index: float,
    *,
    outside_refractive_index: float = 1.0,
    num_threads: int | None = None,
) -> ReflectanceJacobian:
    """Compute reflectance and Jacobians with one fused native adjoint pass.

    The kernel reuses each wavelength's band LU factors for the adjoint solve
    and propagates analytic derivatives through the system assembly, so the
    cost is a small multiple of the forward solve. ``d_thickness`` is returned
    per wavelength; see ReflectanceJacobian. ``num_threads`` behaves as in
    reflectance. Gradients are undefined at zero absorption.
    """
    _require_native()
    inputs = validate_numpy(mua, musp, thicknesses, refractive_index, outside_refractive_index)
    require_positive_absorption(inputs.mua)
    boundary = partial_current_constant(inputs.refractive_index, inputs.outside_refractive_index)
    rd, d_mua, d_musp, d_thickness = _core.reflectance_jacobian(
        inputs.mua,
        inputs.musp,
        inputs.thicknesses,
        boundary,
        _thread_count(inputs.mua.shape, num_threads),
    )
    return ReflectanceJacobian(rd, d_mua, d_musp, d_thickness)
