from __future__ import annotations


def seed_everything(seed: int) -> None:
    try:
        import lightning as L

        L.seed_everything(seed, workers=True)
    except Exception:
        import random

        import numpy as np
        import torch

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
