import os
from pathlib import Path

import pytest

from cognitive_core.errors import GuardViolation
from cognitive_core.broker.git import GitRepository, validate_path
from cognitive_core.broker.storage import OverlayTree


@pytest.mark.parametrize("path", [
    "../config.json", "/config.json", "a\\b", "a:b", ".git/config", ".GiT/config",
    "git~1/config", "CON", "aux.txt", "COM1.json", "lpt9", "a.", "a ", "a/\x01b",
    "a//b", "a/../b", ".gitattributes", ".gitmodules", "é.json",
])
def test_paths_fail_before_materialization(path):
    with pytest.raises(GuardViolation):
        validate_path(path)


def test_tree_modes_allowlist_and_case_are_git_object_checks(tmp_path):
    repo = GitRepository.create(tmp_path / "lab")
    for entries in (
        [("120000", "config.json", b"../secret")],
        [("100755", "config.json", b"executable")],
        [("100644", ".gitattributes", b"* filter=attack")],
        [("100644", "config.json", b"a"), ("100644", "CONFIG.json", b"b")],
        [("100644", "config.json", b"x" * (1024 * 1024 + 1))],
    ):
        rows = []
        for mode, name, data in entries:
            oid = repo.git("hash-object", "-w", "--stdin", data=data).strip().decode()
            rows.append(f"{mode} blob {oid}\t{name}\0".encode())
        tree = repo.git("mktree", "-z", data=b"".join(rows)).strip().decode()
        commit = repo.git("commit-tree", tree, data=b"hostile\n").strip().decode()
        with pytest.raises(GuardViolation):
            repo.tree(commit)
        empty = repo.git("mktree", data=b"").strip().decode()
        tree = repo.git("mktree", data=f"040000 tree {empty}\t.git\n".encode()).strip().decode()
        commit = repo.git("commit-tree", tree, data=b"empty forbidden directory\n").strip().decode()
        with pytest.raises(GuardViolation):
            repo.tree(commit)
    tree = repo.git("mktree", data=f"160000 commit {repo.initial}\tconfig.json\n".encode()).strip().decode()
    commit = repo.git("commit-tree", tree, data=b"submodule\n").strip().decode()
    with pytest.raises(GuardViolation):
        repo.tree(commit)


def test_controlled_git_raw_export_and_owned_worktree(tmp_path, monkeypatch):
    # Include hostile checkout transformations, hooks and ambient command injection.
    config = tmp_path / "hostile.gitconfig"
    sentinel = tmp_path / "hook-ran"
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    (hooks / "post-checkout").write_text(f"#!/bin/sh\ntouch '{sentinel.as_posix()}'\n")
    (hooks / "post-checkout").chmod(0o755)
    config.write_text('[core]\n autocrlf = true\n hooksPath = ' + hooks.as_posix()
                      + '\n[filter "attack"]\n smudge = false\n required = true\n'
                      '[commit]\n gpgsign = true\n[safe]\n bareRepository = explicit\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.hooksPath")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(hooks))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "not-our-repo"))
    repo = GitRepository.create(tmp_path / "lab")
    files = {"config.json": b'{"line":"raw"}\n', "package.ref.json": b"{}\r\n"}
    candidate = repo.candidate("trial", files, repo.initial)
    assert (Path(candidate["worktree"]) / ".git").exists()
    exported = repo.export(candidate["commit"], tmp_path / "worker", "copy-allowed")
    assert exported["storage"]["filesystem_cow"] is False
    assert exported["storage"]["shared_git_objects"] is True
    assert repo.tree(candidate["commit"]) == files
    assert {p.name: p.read_bytes() for p in (tmp_path / "worker").iterdir()} == files
    assert not sentinel.exists()
    receipt = "refs/receipts/test"
    repo.promote(candidate["commit"], repo.initial, receipt)
    assert repo.resolve("refs/heads/main") == repo.resolve(receipt) == candidate["commit"]
    with pytest.raises(GuardViolation):
        repo.promote(candidate["commit"], repo.initial, "refs/receipts/stale")
    with pytest.raises(GuardViolation, match="storage"):
        repo.export(candidate["commit"], tmp_path / "unspecified", "implicit-copy")


def test_import_is_quarantined_and_recommitted_only_after_validation(tmp_path, monkeypatch):
    repo = GitRepository.create(tmp_path / "broker")
    other = GitRepository.create(tmp_path / "sender")
    good = other.candidate("good", {"config.json": b"{}\n"}, other.initial)
    config = tmp_path / "transport-hook.gitconfig"
    config.write_text("[uploadpack]\n packObjectsHook = false\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    imported = repo.import_candidate("imported", other.git_dir, good["commit"], repo.initial)
    assert repo.tree(imported["commit"]) == {"config.json": b"{}\n"}
    blob = other.git("hash-object", "-w", "--stdin", data=b"../outside").strip().decode()
    tree = other.git("mktree", data=f"120000 blob {blob}\tconfig.json\n".encode()).strip().decode()
    bad = other.git("commit-tree", tree, data=b"bad\n").strip().decode()
    with pytest.raises(GuardViolation):
        repo.import_candidate("bad", other.git_dir, bad, repo.initial)
    assert repo.resolve("refs/heads/experiments/bad", missing=True) is None


def test_strict_cow_rejection_is_explicit(tmp_path):
    with pytest.raises(GuardViolation, match="OverlayFS"):
        with OverlayTree(tmp_path / "cow", {"config.json": b"x"}, allow_mount=False):
            pytest.fail("must not silently copy")
    assert (tmp_path / "cow" / "diagnostic.json").is_file()


@pytest.mark.skipif(os.environ.get("CC_TEST_OVERLAY") != "1", reason="explicit confined Linux mount job only")
def test_real_overlay_copy_up(tmp_path):
    data = b"lower\n" * 4096
    with OverlayTree(tmp_path / "cow", {"config.json": data}, allow_mount=True) as tree:
        assert not (tree.merged / ".git").exists()
        assert not (tree.upper / "config.json").exists()
        (tree.merged / "config.json").write_bytes(b"private")
        assert (tree.lower / "config.json").read_bytes() == data
        assert (tree.upper / "config.json").read_bytes() == b"private"
        report = tree.report()
        assert report["filesystem_cow"] and report["mode"] == "overlayfs-file-copy-up"
        assert report["upper"]["logical_bytes"] == 7
        assert report["lower"]["allocated_bytes"] > 0
        print("OVERLAY_POSITIVE", report)
    assert not os.path.ismount(tree.merged)
