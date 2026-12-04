"""Content-addressed artifact store: identity, atomic publication, verification on read."""

import threading

import pytest

from cognitive_core import artifacts as artifacts_module
from cognitive_core import canonical
from cognitive_core.artifacts import CANONICAL_JSON_MEDIA_TYPE, ArtifactRef, ArtifactStore
from cognitive_core.errors import ArtifactError, ArtifactIntegrityError, ArtifactNotFound

PAYLOAD = b"exact bytes \x00\xff that are not text"


@pytest.fixture()
def store(tmp_path):
    return ArtifactStore(tmp_path / "artifacts")


def test_identity_includes_digest_length_media_and_schema(store):
    ref = store.put(PAYLOAD, "application/octet-stream", schema="demo.blob/1")
    assert ref.algorithm == "sha256"
    assert ref.digest == canonical.sha256_hex(PAYLOAD)
    assert ref.length == len(PAYLOAD)
    assert (ref.media_type, ref.schema) == ("application/octet-stream", "demo.blob/1")
    assert ArtifactRef.from_dict(ref.to_dict()) == ref
    assert store.read(ref) == PAYLOAD


def test_same_bytes_different_metadata_are_distinct_refs_sharing_one_object(store):
    a = store.put(PAYLOAD, "application/octet-stream")
    b = store.put(PAYLOAD, "application/octet-stream", schema="demo.blob/1")
    c = store.put(PAYLOAD, "text/plain")
    assert len({a, b, c}) == 3
    assert a.digest == b.digest == c.digest
    assert len(list(store.digests())) == 1
    assert store.read(b) == store.read(c) == PAYLOAD


def test_put_is_idempotent_and_json_artifacts_are_canonical(store):
    value = {"b": [1, 2], "a": "x"}
    first = store.put_json(value, schema="demo.spec/1")
    assert store.put_json({"a": "x", "b": [1, 2]}, schema="demo.spec/1") == first
    assert first.media_type == CANONICAL_JSON_MEDIA_TYPE
    assert store.read(first) == b'{"a":"x","b":[1,2]}'
    assert store.read_json(first) == value
    with pytest.raises(ArtifactError):
        store.read_json(store.put(b"{}", "application/octet-stream"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"digest": "A" * 64}, {"digest": "ab"}, {"digest": "g" * 64},
        {"length": -1}, {"length": True}, {"media_type": "NotAMediaType"},
        {"schema": "no-version"}, {"schema": "x/0"}, {"algorithm": "md5"},
    ],
)
def test_ref_validation_is_strict(kwargs):
    fields = {"algorithm": "sha256", "digest": "a" * 64, "length": 1, "media_type": "text/plain", "schema": None}
    fields.update(kwargs)
    with pytest.raises(ArtifactError):
        ArtifactRef.from_dict(fields)
    with pytest.raises(ArtifactError):
        ArtifactRef.from_dict({**{"algorithm": "sha256", "digest": "a" * 64, "length": 1, "media_type": "text/plain", "schema": None}, "extra": 1})


def test_missing_object_fails_explicitly(store):
    ref = ArtifactRef(digest=canonical.sha256_hex(b"never stored"), length=12, media_type="text/plain")
    assert not store.exists(ref)
    with pytest.raises(ArtifactNotFound):
        store.read(ref)
    with pytest.raises(ArtifactNotFound):
        store.verify(ref)


def test_truncated_object_fails_on_every_read(store):
    ref = store.put(PAYLOAD, "application/octet-stream")
    path = store.path_for(ref.digest)
    path.write_bytes(PAYLOAD[:-3])
    for _ in range(2):
        with pytest.raises(ArtifactIntegrityError, match="length"):
            store.read(ref)
    with pytest.raises(ArtifactIntegrityError):
        store.verify(ref)


def test_same_length_corruption_fails_hash_check(store):
    ref = store.put(PAYLOAD, "application/octet-stream")
    store.path_for(ref.digest).write_bytes(b"X" * len(PAYLOAD))
    with pytest.raises(ArtifactIntegrityError, match="digest"):
        store.read(ref)
    assert [p.digest for p in store.verify_all()] == [ref.digest]


def test_ref_with_right_digest_but_wrong_length_is_rejected(store):
    ref = store.put(PAYLOAD, "application/octet-stream")
    wrong = ArtifactRef(digest=ref.digest, length=ref.length + 1, media_type=ref.media_type)
    with pytest.raises(ArtifactIntegrityError, match="length"):
        store.read(wrong)


def test_put_never_silently_overwrites_a_corrupt_object_but_can_repair(store):
    ref = store.put(PAYLOAD, "application/octet-stream")
    store.path_for(ref.digest).write_bytes(b"")
    with pytest.raises(ArtifactIntegrityError):
        store.put(PAYLOAD, "application/octet-stream")
    assert store.put(PAYLOAD, "application/octet-stream", repair=True) == ref
    assert store.read(ref) == PAYLOAD


def test_short_write_is_detected_before_publication(store, monkeypatch):
    real_write = artifacts_module._write_staged

    def short_write(path, data):
        real_write(path, data[: len(data) // 2])

    monkeypatch.setattr(artifacts_module, "_write_staged", short_write)
    with pytest.raises(ArtifactIntegrityError):
        store.put(PAYLOAD, "application/octet-stream")
    assert list(store.digests()) == []
    assert list(store.staging_files()) == []


def test_publication_failure_leaves_no_visible_object(store, monkeypatch):
    def failing_replace(src, dst):
        raise OSError("simulated crash during publish")

    monkeypatch.setattr(artifacts_module, "_replace", failing_replace)
    with pytest.raises(ArtifactError):
        store.put(PAYLOAD, "application/octet-stream")
    assert list(store.digests()) == []
    assert not store.exists(ArtifactRef(canonical.sha256_hex(PAYLOAD), len(PAYLOAD), "application/octet-stream"))


def test_orphaned_staging_file_is_invisible_and_swept(store):
    orphan = store.root / "staging" / "deadbeef.tmp"
    orphan.write_bytes(b"half written")
    assert list(store.digests()) == []
    assert [p.name for p in store.staging_files()] == ["deadbeef.tmp"]
    assert store.sweep_staging() == 1
    assert list(store.staging_files()) == []


def test_concurrent_identical_puts_all_succeed(store):
    results, errors = [], []

    def worker():
        try:
            results.append(store.put(PAYLOAD, "application/octet-stream"))
        except Exception as exc:  # pragma: no cover - failure path is asserted below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(set(results)) == 1
    assert store.read(results[0]) == PAYLOAD
    assert list(store.staging_files()) == []
