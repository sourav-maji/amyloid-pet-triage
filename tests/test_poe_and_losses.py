"""Tests for PoE fusion invariance, 3D MRI hook, and the 4 survival losses."""

import torch

from pet_triage.models.losses import compute_total_loss
from pet_triage.models.mri_3d_hook import BrainMRI3DEncoder, compute_3d_saliency
from pet_triage.models.poe_survival import PoESurvivalModel


def test_poe_ignores_masked_modality_completely() -> None:
    torch.manual_seed(0)
    model = PoESurvivalModel(clinical_dim=16, mri_dim=30, pet_dim=4, hidden_dim=32, num_intervals=6)
    model.eval()

    xc = torch.randn(5, 16)
    xm = torch.randn(5, 30)
    xp_real = torch.randn(5, 4)
    xp_garbage = torch.randn(5, 4) * 500.0 + 999.0
    no_pet_mask = torch.tensor([[1.0, 1.0, 0.0]]).expand(5, -1)

    out1 = model(xc, xm, xp_real, no_pet_mask)
    out2 = model(xc, xm, xp_garbage, no_pet_mask)

    assert torch.allclose(out1["risk"], out2["risk"], atol=1e-6)
    assert torch.all((out1["risk"] > 0.0) & (out1["risk"] < 1.0))


def test_four_losses_finite_and_backward_pass() -> None:
    torch.manual_seed(1)
    model = PoESurvivalModel(clinical_dim=16, mri_dim=30, pet_dim=4, hidden_dim=32, num_intervals=6)
    batch = {
        "clinical": torch.randn(16, 16),
        "mri": torch.randn(16, 30),
        "pet": torch.randn(16, 4),
        "mask": torch.tensor([[1.0, 1.0, 1.0]] * 10 + [[1.0, 1.0, 0.0]] * 6),
        "last_interval": torch.randint(1, 7, (16,)),
        "event": torch.randint(0, 2, (16,)).float(),
        "known_24m": torch.ones(16),
        "y_24m": torch.randint(0, 2, (16,)).float(),
        "ipcw_24m": torch.ones(16),
    }

    loss, logs = compute_total_loss(model, batch)
    assert torch.isfinite(loss)
    assert set(logs.keys()) == {"total", "surv", "consistency", "balance", "calibration"}
    loss.backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0


def test_evidential_mode_and_3d_mri_hook() -> None:
    model = PoESurvivalModel(clinical_dim=8, mri_dim=10, pet_dim=4, fusion_mode="evidential")
    out = model(torch.randn(4, 8), torch.randn(4, 10), torch.randn(4, 4), torch.ones(4, 3))
    assert out["risk"].shape == (4, 6)

    enc = BrainMRI3DEncoder(in_channels=1, embedding_dim=16)
    vol = torch.randn(2, 1, 24, 24, 24)
    emb = enc(vol)
    assert emb.shape == (2, 16)
    sal = compute_3d_saliency(enc, torch.nn.Linear(16, 1), vol[:1])
    assert sal.shape == (1, 1, 24, 24, 24)
    assert float(sal.min()) >= 0.0 and float(sal.max()) <= 1.0 + 1e-5
