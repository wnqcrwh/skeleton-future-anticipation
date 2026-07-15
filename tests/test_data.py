import numpy as np

from htpn.data import SkeletonAnticipationDataset


def test_target_is_label_at_requested_future_horizon() -> None:
    sequence = np.zeros((20, 5, 3), dtype=np.float32)
    labels = np.arange(20, dtype=np.int64)
    dataset = SkeletonAnticipationDataset(
        [sequence],
        [labels],
        observation_frames=8,
        horizons_seconds=(0.5,),
        fps=4,
        stride=100,
    )

    sample = dataset[0]
    assert sample["skeleton"].shape == (8, 5, 3)
    assert sample["horizon"].item() == 0.5
    assert sample["target"].item() == 9

