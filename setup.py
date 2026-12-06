"""Optional native-extension declaration; project metadata is in pyproject.toml."""

import os
import sys

from Cython.Build import cythonize
from setuptools import Extension, setup


def _enabled(name: str) -> bool:
    """Interpret an opt-out environment variable."""
    return os.environ.get(name, "0") not in {"1", "true", "TRUE"}


def _openmp_flags() -> tuple[list[str], list[str], list[tuple[str, str]]]:
    """Return compile flags, link flags, and macros for OpenMP, if supported.

    GCC (Linux) and MSVC (Windows) ship OpenMP. Apple Clang does not, so macOS
    builds stay serial; the kernel then runs its wavelength loop sequentially.
    Set MLDT_DISABLE_OPENMP=1 to force a serial build anywhere.
    """
    if not _enabled("MLDT_DISABLE_OPENMP"):
        return [], [], []
    if sys.platform.startswith("linux"):
        return ["-fopenmp"], ["-fopenmp"], [("MLDT_OPENMP", "1")]
    if sys.platform == "win32":
        return ["/openmp"], [], [("MLDT_OPENMP", "1")]
    return [], [], []


extensions = []
if _enabled("MLDT_DISABLE_NATIVE"):
    compile_args, link_args, macros = _openmp_flags()
    extensions = cythonize(
        [
            Extension(
                "mldt._native.core",
                ["mldt/_native/core.pyx"],
                extra_compile_args=compile_args,
                extra_link_args=link_args,
                define_macros=macros,
                optional=True,
            )
        ]
    )

setup(ext_modules=extensions)
