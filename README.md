# torch_utils

Small PyTorch utilities — not a neural network framework.

`torch_utils` bundles **native** (LibTorch + pybind11) direction-aware adjusted MSE/MAE losses and lightweight **pedagogical** activation helpers you can drop into existing PyTorch code. Use it for experiments, teaching, or as building blocks; it does not define models, trainers, or a full stack.

## Install (development)

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip setuptools wheel
pip install torch pybind11 numpy
pip install -e ".[dev]" --no-build-isolation
```

`--no-build-isolation` is recommended so the build can import `torch` (required to compile `torch_utils._losses`). See [docs/INSTALLATION.md](docs/INSTALLATION.md) for CPU vs CUDA wheels, native build details, and troubleshooting.

Run tests:

```bash
pytest
```

## Layout

- `src/torch_utils/` — Python package (loss wrappers, activation helpers)
- `csrc/losses/` — LibTorch loss implementations + header
- `csrc/bindings/` — pybind11 module (`torch_utils._losses`)
- `examples/` — minimal runnable demos
- `docs/` — installation and build notes

## Usage

### Adjusted MSE loss

```python
import torch
from torch_utils.losses.custom import AdjMSELoss1

out = torch.randn(8, 1)
y = torch.randn(8, 1)
loss = AdjMSELoss1(alpha=2.0)(out, y)
```

### Activation helpers

```python
import torch
from torch_utils.activation import softmax, sigmoid

x = torch.randn(2, 4)
probs = softmax(x, dim=-1)
gate = sigmoid(torch.tensor(0.0))
```

See `examples/basic_losses.py` and `examples/basic_activations.py` for more.
