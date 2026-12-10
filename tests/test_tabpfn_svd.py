"""A large context must use the same native projection across evaluation workers."""
import pytest
import torch

from src.train.tabpfn_svd import TorchTruncatedSVD, install_svd_projection, steps


@pytest.mark.parametrize("shape", [(64, 32), (16000, 64)])
def test_svd_matches_native_solver_and_preserves_rng(shape, monkeypatch):
    x = torch.randn(shape, generator=torch.Generator().manual_seed(751))
    monkeypatch.setattr(steps, "TorchTruncatedSVD", TorchTruncatedSVD)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        expected = TorchTruncatedSVD(12).fit(x)
        install_svd_projection()
        for seed in (17, 91):
            torch.manual_seed(seed)
            before = torch.get_rng_state()
            got = steps.TorchTruncatedSVD(12).fit(x)
            assert torch.equal(torch.get_rng_state(), before)
            for key, tensor in expected.items():
                torch.testing.assert_close(got[key], tensor, rtol=0, atol=0)
