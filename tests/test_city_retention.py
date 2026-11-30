import torch

from neurodrive.models.train_city_retention import retention_loss


def test_retention_uses_expert_only_on_corrections_and_detaches_previous_policy():
    pred = torch.tensor([[0.0, 0.8, -2.0], [0.0, 0.8, -2.0]], requires_grad=True)
    previous = pred.detach().clone().requires_grad_(True)
    correction = torch.tensor([False, True])
    target = torch.tensor([0.0, 0.0])
    loss = retention_loss(pred, target, previous, correction)
    changed_old_expert = retention_loss(pred, torch.tensor([1.0, 0.0]), previous, correction)
    assert torch.equal(loss, changed_old_expert)
    loss.backward()
    assert previous.grad is None
    assert pred.grad[1, 1] > 0  # Gradient descent reduces unsafe desired speed.
    assert pred.grad[1, 2] < 0  # Gradient descent raises the learned stop logit.
    assert pred.grad[0, 1:].abs().max() < 1e-6


def test_retention_has_finite_loss_for_a_batch_with_no_replay_or_no_corrections():
    prediction = torch.zeros(2, 3, requires_grad=True)
    for flag in [False, True]:
        loss = retention_loss(
            prediction, torch.ones(2), prediction.detach(), torch.full((2,), flag)
        )
        assert torch.isfinite(loss)
