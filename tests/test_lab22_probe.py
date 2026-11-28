from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "experiments/ego_exo4d_probe/lab22_probe.py"
)
SPEC = importlib.util.spec_from_file_location("lab22_probe", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
lab22_probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lab22_probe)


def test_discovers_only_complete_dataset_roots(tmp_path: Path) -> None:
    complete = tmp_path / "mounted/ego_exo4d"
    incomplete = tmp_path / "old_copy"
    (complete / "annotations").mkdir(parents=True)
    incomplete.mkdir()
    (complete / "takes.json").write_text("{}", encoding="utf-8")
    (complete / "annotations/keystep_train.json").write_text(
        json.dumps({"annotations": {}}), encoding="utf-8"
    )
    (incomplete / "takes.json").write_text("{}", encoding="utf-8")

    found = lab22_probe.discover_data_roots(
        [tmp_path], max_depth=3, max_directories=20
    )

    assert found == [complete.resolve()]
