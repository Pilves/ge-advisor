import hashlib
import json

import pytest

from ml.publish_live import publish


def make_source(path, base):
    data = json.dumps({"base": base, "trees": [[[0]]] * 40}).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_all_published_pointers_keep_their_original_weights(tmp_path):
    target = tmp_path / "live"
    source = tmp_path / "source.json"
    first_sha = make_source(source, 1)
    first = publish(target, source, first_sha, "warm", "Earlier fit won.")
    assert first["file"] == "weights.json"
    earlier_pointer = (target / "current.json").read_bytes()
    assert publish(target, source, first_sha, "warm", "Earlier fit won.") == first
    assert (target / "current.json").read_bytes() == earlier_pointer

    second_sha = make_source(source, 2)
    second = publish(target, source, second_sha, "warm", "New fit won.")
    assert first["model_id"] != second["model_id"]
    assert json.loads((target / "current.json").read_bytes()) == second
    for pointer in (first, second):
        data = (target / pointer["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == pointer["sha256"]


def test_rejected_publication_leaves_prior_pick_readable(tmp_path):
    source = tmp_path / "weights"
    target = tmp_path / "live"
    first_sha = make_source(source, 1)
    first = publish(target, source, first_sha, "v1", "Test fit.")
    original = (target / "current.json").read_bytes()
    bad = json.dumps({"base": 1, "trees": [[[0, 1, 0, 0]]] * 40}).encode()
    source.write_bytes(bad)
    with pytest.raises(ValueError, match="digest"):
        publish(target, source, first_sha, "v2", "Test fit.")
    with pytest.raises(ValueError, match="child"):
        publish(target, source, hashlib.sha256(bad).hexdigest(), "v2", "Test fit.")
    assert (target / "current.json").read_bytes() == original
    assert hashlib.sha256((target / first["file"]).read_bytes()).hexdigest() == first_sha


def test_tree_children_must_follow_their_parent_in_the_app_format(tmp_path):
    source = tmp_path / "weights"
    target = tmp_path / "live"
    # This is a valid decision tree, but the app requires parent-first node order.
    tree = [[0, 5, 3, 4], [8], [9], [0, 3, 1, 2], [11]]
    data = json.dumps({"base": 0, "trees": [tree] * 40}).encode()
    source.write_bytes(data)
    with pytest.raises(ValueError, match="child"):
        publish(target, source, hashlib.sha256(data).hexdigest(), "warm", "Test fit.")
    assert not (target / "current.json").exists()
