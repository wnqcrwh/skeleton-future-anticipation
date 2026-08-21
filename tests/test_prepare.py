from pathlib import Path
from types import SimpleNamespace

import torch

from skeleton_future_anticipation.ego_exo4d import load_label_mapping
from skeleton_future_anticipation.prepare import GroundingDinoDetector, main


class FakeInputs(dict):
    input_ids = torch.ones(2, 1, dtype=torch.long)

    def to(self, _device: torch.device) -> "FakeInputs":
        return self


class FakeProcessor:
    def __init__(self) -> None:
        self.arguments = None

    def __call__(self, **kwargs) -> FakeInputs:
        self.arguments = kwargs
        return FakeInputs(pixel_values=torch.ones(2, 3, 4, 5))

    def post_process_grounded_object_detection(self, *_args, **_kwargs):
        return [
            {"boxes": torch.tensor([[0.0, 0.0, 2.0, 2.0]]), "scores": torch.tensor([0.8])},
            {"boxes": torch.empty(0, 4), "scores": torch.empty(0)},
        ]


class FakeModel:
    def __call__(self, **_kwargs) -> SimpleNamespace:
        return SimpleNamespace()


def test_grounding_dino_does_not_rescale_unit_range_frames_twice() -> None:
    detector = GroundingDinoDetector.__new__(GroundingDinoDetector)
    detector.processor = FakeProcessor()
    detector.model = FakeModel()
    detector.device = torch.device("cpu")
    detector.box_threshold = 0.15
    detector.text_threshold = 0.2

    detections = detector(torch.ones(2, 3, 4, 5), ("cup",))

    assert detector.processor.arguments["do_rescale"] is False
    assert [result.shape for result in detections] == [(1, 5), (0, 5)]


def test_development_label_mapping_is_deterministic_and_explicitly_nonbenchmark(
    tmp_path: Path, capsys
) -> None:
    annotations = (
        Path(__file__).parents[1]
        / "experiments/ego_exo4d_probe/sample/keystep_segment_train.json"
    )
    output = tmp_path / "mapping.csv"
    main(
        [
            "label-mapping",
            "--annotations",
            str(annotations),
            "--output",
            str(output),
            "--num-classes",
            "2",
        ]
    )
    assert load_label_mapping(output) == {824: 0, 843: 1}
    assert output.with_suffix(".csv.metadata.json").is_file()
    assert '"benchmark_comparable": false' in capsys.readouterr().out
