# torch_utils installation and native build

## Requirements

- Python **3.14+** (see `pyproject.toml`)
- **PyTorch** and **pybind11** available when building the extension (listed in `[build-system] requires` for isolated builds, or pre-install for `--no-build-isolation`)

## Editable install (recommended)

From the repository root (after creating and activating a venv if you use one):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install torch pybind11 numpy
pip install -e ".[dev]" --no-build-isolation
```

`setup.py` uses `torch.utils.cpp_extension` to compile **`torch_utils._losses`** from `csrc/`. The build imports `torch`, so isolated metadata-only phases can fail if `torch` is not yet installed; using `--no-build-isolation` after installing `torch` avoids that.

## CPU vs CUDA PyTorch

- **CPU wheel**: simpler for machines **without** a full CUDA toolkit; enough for this extension and typical CPU training.
- **CUDA wheel**: fine for training; if you later add **CMake** targets that call `find_package(Torch)`, you may need a local CUDA toolkit matching the wheel, or reinstall a CPU wheel for header-only CMake experiments.

## Source layout (`csrc`)

- `csrc/losses/custom_loss_functions.{h,cpp}` — LibTorch loss implementations
- `csrc/bindings/losses_module.cpp` — `PYBIND11_MODULE(_losses, …)` for import `torch_utils._losses`

`setup.py` passes **absolute** `include_dirs` for `csrc/losses` and `csrc/bindings` so the ninja step finds `custom_loss_functions.h` when the build cwd is a temp directory. Extension **sources** must stay as paths relative to the repo root (setuptools rejects absolute source paths).

## sdist / packaging

`MANIFEST.in` **grafts** `csrc/` so source distributions include native sources.

## Headers, link, and install prefixes (C++ consumers)

- **Headers** are used at **compile time** (`-I/path/to/include`). They are not linked.
- **Libraries** (`.so` / `.a`) are used at **link time** (`-L…`, `-l…`) and, for shared libs, at **run time** (`LD_LIBRARY_PATH`, `rpath`, or system lib dirs).

If you install artifacts under e.g. `/opt/torch_utils` with `include/` and `lib/`, downstream C++ projects should point the compiler and linker at those prefixes. The Python wheel places `torch_utils/_losses*.so` inside the `torch_utils` package directory.

## Troubleshooting

- **`ModuleNotFoundError: torch` during `pip install`**: install `torch` first, then `pip install -e . --no-build-isolation`.
- **ImportError for `torch_utils._losses`**: rebuild after clean (`pip install -e . --no-build-isolation` or `python setup.py build_ext --inplace` from repo root with `PYTHONPATH=src`).
