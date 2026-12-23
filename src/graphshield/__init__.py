"""GraphShield: Graph-Based Financial Fraud Detection & GraphRAG Investigation System."""

__version__ = "0.1.0"


def _ensure_pyg_torch_compat() -> None:
    """Restore ``torch.jit.script`` as a pass-through if removed (e.g., PyTorch >=2.16)
    so ``torch_geometric`` pool/select imports succeed cleanly.
    """
    try:
        import torch

        if not hasattr(torch.jit, "script"):
            torch.jit.script = lambda obj, *args, **kwargs: obj  # type: ignore[attr-defined]
    except ImportError:
        pass


_ensure_pyg_torch_compat()
