import csv

import pytest
import torch

from galadrive.evaluation.runner import check_coverage, mapping_tokens, summarize_csv
from galadrive.evaluation.sampling import fixed_gaussian_noise
from galadrive.visualization.render import occupancy_surface, quaternion_matrices


def test_noise_is_independent_of_batch_order_and_stream():
    reference = torch.empty(2, 8, 3)
    a = fixed_gaussian_noise(reference, ["scene-a", "scene-b"], seed=1701, stream="action")
    b = fixed_gaussian_noise(reference, ["scene-b", "scene-a"], seed=1701, stream="action")
    single = fixed_gaussian_noise(reference[:1], ["scene-a"], seed=1701, stream="action")
    world = fixed_gaussian_noise(reference, ["scene-a", "scene-b"], seed=1701, stream="world")
    assert torch.equal(a, b.flip(0))
    assert torch.equal(a[:1], single)
    assert not torch.equal(a, world)


def test_navhard_mapping_includes_both_adjacent_frames():
    first, second = mapping_tokens([["current", "previous", [["s1", "s2"], ["s3", "s4"]]]])
    assert first == {"current", "previous"}
    assert second == {"s1", "s2", "s3", "s4"}
    with pytest.raises(ValueError, match="missing 1"):
        check_coverage(first | second, {"current", "previous", "s1", "s2", "s3"}, "test")


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["token", "valid", "score"])
        writer.writeheader()
        writer.writerows(rows)


def test_result_summary_uses_official_aggregate(tmp_path):
    path = tmp_path / "scores.csv"
    rows = [dict(token="a", valid=True, score=0.1), dict(token="b", valid=True, score=0.9),
            dict(token="average_all_frames", valid=True, score=0.6)]
    write_csv(path, rows)
    result = summarize_csv(path, {"a", "b"}, "navtest")
    assert result["official_summary"][0]["score"] == "0.6"
    assert result["evaluated"] == 2
    rows[0]["valid"] = False
    write_csv(path, rows)
    with pytest.raises(ValueError, match="failed for 1"):
        summarize_csv(path, {"a", "b"}, "navtest")


def test_invalid_pseudo_closed_loop_aggregation_is_rejected(tmp_path):
    path = tmp_path / "scores.csv"
    rows = [dict(token="a", valid=True, score=0.5)]
    rows += [dict(token=name, valid=name != "extended_pdm_score_combined", score=0.3)
             for name in ("extended_pdm_score_stage_one", "extended_pdm_score_stage_two",
                          "extended_pdm_score_combined")]
    write_csv(path, rows)
    with pytest.raises(ValueError, match="aggregation invalid"):
        summarize_csv(path, {"a"}, "navhard")


def test_occupancy_surface_removes_internal_faces():
    import numpy as np
    labels = np.full((3, 2, 2), 10)
    labels[0, 0, 0] = 1
    labels[1, 0, 0] = 1
    faces, classes = occupancy_surface(labels)
    assert faces.shape == (10, 4, 3)
    assert (classes == 1).all()
    assert np.allclose(quaternion_matrices([[1, 0, 0, 0]])[0], np.eye(3))
