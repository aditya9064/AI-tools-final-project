import torch

from neurodrive.models.train_city_left_residual_retention import retention_loss


def test_replaying_an_unchanged_gate_has_no_training_force():
    teacher = torch.tensor([[2.0, -1.0, 0.5, 0.0, 1.0, -2.0]])
    logits = teacher.clone().requires_grad_()
    loss = retention_loss(logits, teacher, torch.tensor([4]), torch.tensor([False]), 4.0)
    loss.backward()
    assert abs(float(loss.detach())) < 1e-6
    assert logits.grad.abs().max() < 1e-6


def test_executed_stop_correction_can_override_a_confident_source_go_decision():
    teacher = torch.tensor([[0.0, -4.0, 0.0, 0.0, 4.0, 0.0]])
    logits = teacher.clone().requires_grad_()
    loss = retention_loss(logits, teacher, torch.tensor([1]), torch.tensor([True]), 4.0)
    loss.backward()
    assert logits.grad[0, 1] < 0 and logits.grad[0, 4] > 0
