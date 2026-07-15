import torch

from htpn import HTPN, HTPNConfig


def small_config() -> HTPNConfig:
    return HTPNConfig(num_classes=8, dim=32, num_heads=4, num_layers=1, dropout=0.0)


def test_forward_shapes_and_attention_normalization() -> None:
    config = small_config()
    model = HTPN(config).eval()
    skeleton = torch.randn(2, config.observation_frames, config.num_joints, 3)
    horizon = torch.tensor([0.5, 2.0])

    with torch.no_grad():
        outputs = model(skeleton, horizon)

    assert outputs["logits"].shape == (2, config.num_classes)
    assert outputs["scale_weights"].shape == (2, len(config.scales))
    assert torch.allclose(outputs["scale_weights"].sum(-1), torch.ones(2), atol=1e-6)
    for attention, scale in zip(outputs["scale_attention"], config.scales):
        assert attention.shape == (2, scale.num_slices * model.num_parts)
        assert torch.allclose(attention.sum(-1), torch.ones(2), atol=1e-6)


def test_horizon_changes_selection() -> None:
    config = small_config()
    model = HTPN(config).eval()
    skeleton = torch.randn(1, config.observation_frames, config.num_joints, 3).repeat(2, 1, 1, 1)

    with torch.no_grad():
        outputs = model(skeleton, torch.tensor([0.25, 3.0]))

    assert not torch.allclose(outputs["scale_weights"][0], outputs["scale_weights"][1])


def test_rejects_short_observation() -> None:
    config = small_config()
    model = HTPN(config)
    skeleton = torch.randn(1, config.observation_frames - 1, config.num_joints, 3)

    try:
        model(skeleton, torch.tensor([1.0]))
    except ValueError as error:
        assert "Expected at least" in str(error)
    else:
        raise AssertionError("Expected short input to raise ValueError")

