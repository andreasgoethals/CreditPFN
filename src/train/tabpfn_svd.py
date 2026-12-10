"""Reproducible random projection in the pinned TabPFN torch preprocessor."""
import torch
from tabpfn.preprocessing.torch import steps
from tabpfn.preprocessing.torch.torch_svd import TorchTruncatedSVD
from torch.utils._python_dispatch import TorchDispatchMode


class _ProjectionGenerator(TorchDispatchMode):
    """Supply a private generator to the normal draw inside torch.svd_lowrank."""

    def __init__(self):
        super().__init__()
        self.generator = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten.randn.default:
            if self.generator is None:
                self.generator = torch.Generator(device=kwargs["device"]).manual_seed(0)
            return torch.ops.aten.randn.generator(*args, generator=self.generator, **kwargs)
        return func(*args, **kwargs)


class _ReproducibleSVD(TorchTruncatedSVD):
    def fit(self, x):
        # A fresh projection per fit, independent of call order, thread and ambient
        # CPU/CUDA RNG state. TabPFN still chooses the solver, rank and oversampling.
        with _ProjectionGenerator():
            return super().fit(x)


def install_svd_projection():
    """Use the seeded implementation at the native GPU preprocessing step's factory."""
    steps.TorchTruncatedSVD = _ReproducibleSVD
