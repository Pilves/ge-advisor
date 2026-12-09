"""Publish a reviewed native warm ranker to the private ML slot."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from ml.ranker_refit import FORMAT, Ranker


def validate_weights(data):
    def finite(x):
        return type(x) in (int, float) and math.isfinite(x)

    weights = json.loads(data)
    if not isinstance(weights, dict) or not finite(weights.get("base")):
        raise ValueError("Expected a finite base prediction")
    model = Ranker(weights, {})
    for tree in model.trees:
        if not isinstance(tree, list) or not tree:
            raise ValueError("Expected a nonempty tree")
        pending, seen = [0], set()
        while pending:
            index = pending.pop()
            if index in seen:
                raise ValueError("Repeated tree child")
            seen.add(index)
            node = tree[index]
            if not isinstance(node, list):
                raise ValueError("Expected a tree node")
            if len(node) == 1 and finite(node[0]):
                continue
            if len(node) != 4:
                raise ValueError("Invalid leaf or split")
            feature, threshold, left, right = node
            if type(feature) is not int or not 0 <= feature < 10 or not finite(threshold):
                raise ValueError("Invalid feature or threshold")
            if any(
                type(child) is not int or not index < child < len(tree) for child in (left, right)
            ):
                raise ValueError("Expected a child index after its parent")
            pending.extend((left, right))
        if len(seen) != len(tree):
            raise ValueError("Unreachable model node")


def install(target, data, directory_fd):
    staged = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    temporary = Path(staged.name)
    try:
        with staged as f:
            f.write(data)
            os.fchmod(f.fileno(), 0o644)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, target)
        os.fsync(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def publish(directory, source, expected_sha256, name, evidence):
    """Keep old pointer/weight pairs readable across retries and simultaneous readers."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,48}", name):
        raise ValueError("Give the model a short lowercase name")
    if not evidence.strip() or len(evidence.splitlines()) != 1:
        raise ValueError("Supply one evidence line")
    data = source.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != expected_sha256:
        raise ValueError("Unreviewed weight digest")
    validate_weights(data)
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        pointer = directory / "current.json"
        old = json.loads(pointer.read_bytes()) if pointer.exists() else None
        # The initial publication uses the agreed basename. Once installed, every
        # weight file is immutable so a reader holding an older pointer can finish.
        first = directory / "weights.json"
        weights = first
        if first.exists() and first.read_bytes() != data:
            weights = directory / f"weights-{sha}.json"
        if weights.exists():
            if weights.read_bytes() != data:
                raise ValueError("Existing immutable weight file differs")
        else:
            install(weights, data, fd)
        manifest = dict(
            schema=FORMAT,
            model_id=f"{name}-{sha[:12]}",
            file=weights.name,
            sha256=sha,
            evidence=evidence,
        )
        if old and all(old.get(k) == v for k, v in manifest.items()):
            return old
        manifest["published_utc"] = (
            datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        )
        install(pointer, (json.dumps(manifest, indent=2) + "\n").encode(), fd)
        return manifest
    finally:
        os.close(fd)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--evidence", required=True)
    args = parser.parse_args()
    print(json.dumps(publish(args.directory, args.weights, args.sha256, args.name, args.evidence)))
