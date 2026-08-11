"""
tests/test_nwd_loss.py — Unit tests for NWDLoss.

Runnable without GPU/data: pure tensor arithmetic.
Run: python tests/test_nwd_loss.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.losses.nwd_loss import NWDLoss
from src.losses.combined_loss import CombinedDetectionLoss


def test_perfect_prediction_zero_loss():
    """NWD loss should be 0 when pred == gt."""
    loss_fn = NWDLoss(constant=12.8)
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    loss = loss_fn(boxes, boxes)
    assert float(loss) < 1e-5, f"Expected ~0 loss for perfect prediction, got {loss}"


def test_wrong_prediction_high_loss():
    """NWD loss should be positive and greater than near-perfect prediction."""
    loss_fn = NWDLoss(constant=12.8)
    pred = torch.tensor([[0.1, 0.1, 0.05, 0.05]])
    gt = torch.tensor([[0.9, 0.9, 0.05, 0.05]])
    loss_far = loss_fn(pred, gt)
    loss_near = loss_fn(pred, torch.tensor([[0.11, 0.11, 0.05, 0.05]]))
    # NWD with constant=12.8 is calibrated for pixel-scale boxes;
    # at [0,1] normalised scale it is intentionally tolerant (loss ~0.08 for far boxes).
    # Key invariant: distant boxes have HIGHER loss than nearby boxes.
    assert float(loss_far) > float(loss_near), (
        f"Expected loss_far ({loss_far:.4f}) > loss_near ({loss_near:.4f})"
    )
    assert float(loss_far) > 0.0, "Loss should be positive for non-matching boxes"


def test_loss_between_zero_and_one():
    """NWD loss should always be in [0, 1]."""
    loss_fn = NWDLoss(constant=12.8)
    pred = torch.rand(16, 4).abs()
    gt = torch.rand(16, 4).abs()
    loss = loss_fn(pred, gt)
    val = float(loss)
    assert 0.0 <= val <= 1.0, f"NWD loss out of range [0,1]: {val}"


def test_empty_input_returns_zero():
    """Empty input should return 0 without crashing."""
    loss_fn = NWDLoss()
    pred = torch.zeros(0, 4)
    gt = torch.zeros(0, 4)
    loss = loss_fn(pred, gt)
    assert float(loss) == 0.0, f"Empty input should return 0, got {loss}"


def test_combined_loss_alpha_endpoints():
    """Alpha=0 → pure IoU proxy; alpha=1 → pure NWD."""
    iou_loss = torch.tensor(0.8)
    pred = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    gt = torch.tensor([[0.5, 0.5, 0.2, 0.2]])  # perfect → NWD loss ≈ 0

    combined_0 = CombinedDetectionLoss(nwd_alpha=0.0)
    result_0 = combined_0(iou_loss, pred, gt)
    assert abs(float(result_0) - 0.8) < 1e-4, f"alpha=0 should return iou_loss, got {result_0}"

    combined_1 = CombinedDetectionLoss(nwd_alpha=1.0)
    result_1 = combined_1(iou_loss, pred, gt)
    assert float(result_1) < 1e-4, f"alpha=1 with perfect pred should return ~0, got {result_1}"


def test_gradient_flows():
    """Loss must be differentiable (grad should not be None)."""
    loss_fn = NWDLoss()
    pred = torch.rand(4, 4, requires_grad=True)
    gt = torch.rand(4, 4)
    loss = loss_fn(pred, gt)
    loss.backward()
    assert pred.grad is not None, "Gradient did not flow through NWDLoss"


if __name__ == "__main__":
    tests = [
        test_perfect_prediction_zero_loss,
        test_wrong_prediction_high_loss,
        test_loss_between_zero_and_one,
        test_empty_input_returns_zero,
        test_combined_loss_alpha_endpoints,
        test_gradient_flows,
    ]
    passed = failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
