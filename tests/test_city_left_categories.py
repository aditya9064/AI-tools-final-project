import torch

from neurodrive.models.train_city_left_categories import applied_safe_set_loss, class_targets


def test_new_forecast_targets_choose_a_safe_class_and_unknown_rows_keep_cnn_targets():
    previous = torch.tensor([[0.0, 10 / 18, -4.0], [0.0, 14 / 18, -4.0]])
    risks = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    classes, stop, corrected = class_targets(
        previous,
        torch.tensor([10 / 18, 0.0]),
        torch.ones(2, dtype=torch.bool),
        risks,
        torch.ones(2, dtype=torch.bool),
    )
    assert classes.tolist() == [3, 3]
    assert corrected.tolist() == [True, False]
    assert stop[0] == 0 and 0 < stop[1] < 0.1


def test_applied_safe_set_loss_trains_the_stop_gate_when_stopping_is_unsafe():
    raw = torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0, 2.0]], requires_grad=True)
    risk = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])
    loss = applied_safe_set_loss(raw, risk, torch.tensor([True]))
    loss.backward()
    assert loss.isfinite() and raw.grad[0, 5] > 0
    assert raw.grad[0, 4] < 0


def test_unknown_or_all_unsafe_forecasts_supply_no_safe_set_gradient():
    raw = torch.randn(2, 6, requires_grad=True)
    risk = torch.ones(2, 5)
    loss = applied_safe_set_loss(raw, risk, torch.tensor([True, False]))
    loss.backward()
    assert loss == 0 and raw.grad.count_nonzero() == 0
