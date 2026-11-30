"""Separate learned visual features for left turns and the retained non-left policy."""

from copy import deepcopy

import torch

from neurodrive.models.city_multiview import MultiViewCityCNN, MultiViewTrafficCNN


class ManeuverVisionTrafficCNN(MultiViewTrafficCNN):
    def __init__(self):
        super().__init__()
        self.left_vision = deepcopy(self.vision)

    def navigation_enabled(self, commands):
        return commands == 1

    def forward(self, images, speeds, commands, navigation):
        batch = len(images)
        views = images.reshape(batch * 3, 15, 64, 128)
        retained = self.vision(views).reshape(batch, 384)
        left = self.left_vision(views).reshape(batch, 384)
        use_left = (commands == 1).reshape(-1, 1)
        visual = torch.where(use_left, left, retained)
        navigation = torch.where(
            self.navigation_enabled(commands).reshape(-1, 1),
            navigation,
            torch.zeros_like(navigation),
        )
        features = torch.cat([visual, speeds.reshape(-1, 1) / 30, navigation], dim=1)
        outputs = torch.stack([branch(features) for branch in self.branches], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=images.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)


class ManeuverVisionCityCNN(MultiViewCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = ManeuverVisionTrafficCNN()


class ContextManeuverVisionTrafficCNN(ManeuverVisionTrafficCNN):
    """Use the existing causal navigation context for forward and left instructions."""

    def navigation_enabled(self, commands):
        return commands != 2


class ContextManeuverVisionCityCNN(ManeuverVisionCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = ContextManeuverVisionTrafficCNN()


def initialize_learned_maneuvers(model, retained, left):
    """Copy trained functions; this performs no optimizer or runtime teacher operation."""
    if any(torch.count_nonzero(retained.branches[i][0].weight[:, -50:]) for i in (0, 2)):
        raise ValueError("Retained non-left source must use the visual navigation ablation")
    model.vision.load_state_dict(retained.vision.state_dict())
    model.left_vision.load_state_dict(left.vision.state_dict())
    for index in (0, 2):
        model.branches[index].load_state_dict(retained.branches[index].state_dict())
    model.branches[1].load_state_dict(left.branches[1].state_dict())


class WideContextManeuverVisionTrafficCNN(ContextManeuverVisionTrafficCNN):
    """Extra forward-head capacity with the same existing visual/navigation inputs."""

    def __init__(self):
        super().__init__()
        self.branches[0][0] = torch.nn.Linear(435, 128)
        self.branches[0][2] = torch.nn.Linear(128, 3)


class WideContextManeuverVisionCityCNN(ContextManeuverVisionCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = WideContextManeuverVisionTrafficCNN()


class WideAllManeuverVisionTrafficCNN(WideContextManeuverVisionTrafficCNN):
    """Continuous learned speed/stop heads with equal capacity for every maneuver."""

    def __init__(self):
        super().__init__()
        for index in (1, 2):
            self.branches[index][0] = torch.nn.Linear(435, 128)
            self.branches[index][2] = torch.nn.Linear(128, 3)

    def heads_from_features(self, features, commands):
        outputs = torch.stack([branch(features) for branch in self.branches], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=commands.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)


class WideAllManeuverVisionCityCNN(WideContextManeuverVisionCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = WideAllManeuverVisionTrafficCNN()


def initialize_all_continuous(model, source):
    """Expand head capacity while keeping the source continuous branch functions initially."""
    state = model.state_dict()
    old = source.state_dict()
    for key, value in state.items():
        if key in old and value.shape == old[key].shape:
            value.copy_(old[key])
    for index in (1, 2):
        prefix = f"branches.{index}."
        state[prefix + "0.weight"][:64].copy_(old[prefix + "0.weight"])
        state[prefix + "0.bias"][:64].copy_(old[prefix + "0.bias"])
        state[prefix + "2.weight"][:, :64].copy_(old[prefix + "2.weight"])
        state[prefix + "2.weight"][:, 64:].zero_()
        if index == 1 and "left_gate.0.weight" in old:
            state[prefix + "0.weight"][64:].copy_(old["left_gate.0.weight"][:, :435])
            state[prefix + "0.bias"][64:].copy_(old["left_gate.0.bias"])
    model.load_state_dict(state)


def initialize_wide_forward(model, retained, correction):
    """Retain the complete initial function while adding trained correction features."""
    for key, value in retained.state_dict().items():
        if not key.startswith("branches.0."):
            if not torch.equal(value, correction.state_dict()[key]):
                raise ValueError("Widening sources must share all non-forward tensors")
    if torch.count_nonzero(retained.branches[0][0].weight[:, -50:]):
        raise ValueError("Initial forward source must ignore navigation")
    model.vision.load_state_dict(retained.vision.state_dict())
    model.left_vision.load_state_dict(retained.left_vision.state_dict())
    for index in (1, 2):
        model.branches[index].load_state_dict(retained.branches[index].state_dict())
    branch, original, new = model.branches[0], retained.branches[0], correction.branches[0]
    with torch.no_grad():
        branch[0].weight[:64].copy_(original[0].weight)
        branch[0].weight[64:].copy_(new[0].weight)
        branch[0].bias[:64].copy_(original[0].bias)
        branch[0].bias[64:].copy_(new[0].bias)
        branch[2].weight[:, :64].copy_(original[2].weight)
        branch[2].weight[:, 64:].zero_()
        branch[2].bias.copy_(original[2].bias)


class DiscreteLeftManeuverVisionTrafficCNN(WideContextManeuverVisionTrafficCNN):
    """A learned five-class left speed decision, plus the existing learned stop gate."""

    def __init__(self):
        super().__init__()
        self.branches[1][0] = torch.nn.Linear(435, 128)
        self.branches[1][2] = torch.nn.Linear(128, 6)
        self.register_buffer(
            "speed_categories", torch.tensor([0.0, 6.0, 10.0, 14.0, 18.0]) / 18, persistent=False
        )

    def decode_left(self, raw):
        speed = self.speed_categories[raw[:, :5].argmax(dim=1)]
        return torch.stack([torch.zeros_like(speed), speed, raw[:, 5]], dim=1)

    def heads_from_features(self, features, commands):
        outputs = torch.stack(
            [
                self.branches[0](features),
                self.decode_left(self.branches[1](features)),
                self.branches[2](features),
            ],
            dim=1,
        )
        selected = (commands[:, None] == torch.arange(3, device=commands.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)

    def forward(self, images, speeds, commands, navigation):
        batch = len(images)
        views = images.reshape(batch * 3, 15, 64, 128)
        base = self.vision(views).reshape(batch, 384)
        left = self.left_vision(views).reshape(batch, 384)
        visual = torch.where((commands == 1)[:, None], left, base)
        navigation = torch.where(self.navigation_enabled(commands)[:, None], navigation, 0.0)
        features = torch.cat([visual, speeds.reshape(-1, 1) / 30, navigation], dim=1)
        return self.heads_from_features(features, commands)


class DiscreteLeftManeuverVisionCityCNN(WideContextManeuverVisionCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = DiscreteLeftManeuverVisionTrafficCNN()


def initialize_left_categories(model, source, sharpness=30.0):
    """Copy fixed functions; initialize class logits from nearest-speed linear discriminants."""
    model.vision.load_state_dict(source.vision.state_dict())
    model.left_vision.load_state_dict(source.left_vision.state_dict())
    for index in (0, 2):
        model.branches[index].load_state_dict(source.branches[index].state_dict())
    branch, original = model.branches[1], source.branches[1]
    with torch.no_grad():
        branch[0].weight[:64].copy_(original[0].weight)
        branch[0].bias[:64].copy_(original[0].bias)
        branch[2].weight.zero_()
        centers = model.speed_categories
        branch[2].weight[:5, :64].copy_(2 * sharpness * centers[:, None] * original[2].weight[1])
        branch[2].bias[:5].copy_(
            2 * sharpness * centers * original[2].bias[1] - sharpness * centers.square()
        )
        branch[2].weight[5, :64].copy_(original[2].weight[2])
        branch[2].bias[5].copy_(original[2].bias[2])
