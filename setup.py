"""setuptools entrypoint: Python package under ``src/`` + LibTorch extension ``torch_utils._losses``."""

from __future__ import annotations

import os

from setuptools import find_packages, setup
from torch.utils import cpp_extension

_ROOT = os.path.dirname(os.path.abspath(__file__))
_CSRC_LOSSES = os.path.join(_ROOT, "csrc", "losses")
_CSRC_BINDINGS = os.path.join(_ROOT, "csrc", "bindings")

ext_modules = [
    cpp_extension.CppExtension(
        name="torch_utils._losses",
        sources=[
            "csrc/bindings/losses_module.cpp",
            "csrc/losses/custom_loss_functions.cpp",
        ],
        # Absolute so ninja finds headers when its cwd is a temp build dir.
        include_dirs=[_CSRC_LOSSES, _CSRC_BINDINGS],
        extra_compile_args=["-O3"] if os.name != "nt" else ["/O2"],
    ),
]

setup(
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    package_data={"torch_utils": ["py.typed"]},
    ext_modules=ext_modules,
    cmdclass={"build_ext": cpp_extension.BuildExtension},
)
