"""Unit tests for the GitHub workspace plugin helpers.

Only the pure helper functions are tested here; network calls to the GitHub
REST API are exercised in real usage, not in these tests.
"""

import hashlib
import io
import json
import tarfile

import pytest

from taut_mcp.server.tools.github import (
    SYNC_DIRECTORY,
    _safe_member_path,
    _summary_paths,
    collect_workspace_files,
    diff_against_snapshot,
    extract_repo_tarball,
    git_blob_sha,
    load_snapshot,
    parse_repo_spec,
    redact_token,
    save_snapshot,
    write_workspace_files,
)


def test_parse_repo_spec_accepts_owner_name():
    assert parse_repo_spec(" kartheekbvs/taut ") == "kartheekbvs/taut"
    assert parse_repo_spec("octocat/Hello-World") == "octocat/Hello-World"


@pytest.mark.parametrize(
    "value",
    [
        "not-a-repo",
        "onlyowner",
        "a/b/c",
        "",
        "owner with spaces/repo",
        "x" * 141,
    ],
)
def test_parse_repo_spec_rejects_invalid(value):
    with pytest.raises(ValueError):
        parse_repo_spec(value)


def test_redact_token_removes_secret():
    token = "ghp_" + "a" * 30
    message = f"failed with token {token} visible"
    assert redact_token(message, token) == "failed with token [REDACTED] visible"
    assert redact_token("no token here", token) == "no token here"
    assert redact_token("anything", "") == "anything"


def test_git_blob_sha_matches_git_empty_blob():
    assert git_blob_sha(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_git_blob_sha_matches_known_content():
    content = b"hello world\n"
    expected = hashlib.sha1(b"blob 12\x00" + content).hexdigest()
    assert git_blob_sha(content) == expected


def test_safe_member_path_strips_archive_prefix():
    assert _safe_member_path("owner-repo-abc123/README.md") == "README.md"
    assert _safe_member_path("owner-repo-abc123/src/main.py") == "src/main.py"
    assert _safe_member_path("README.md") is None
    assert _safe_member_path("owner-repo/../../etc/passwd") is None
    assert _safe_member_path("/etc/passwd") is None
    assert _safe_member_path("owner-repo/sub/../../escape") is None


def _build_archive(prefix: str, entries: dict[str, bytes], executable: str | None = None):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in entries.items():
            info = tarfile.TarInfo(name=f"{prefix}/{name}")
            info.size = len(content)
            if executable == name:
                info.mode = 0o755
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def test_extract_repo_tarball_reads_files(tmp_path):
    archive = _build_archive(
        "kartheekbvs-taut-abc1234",
        {
            "README.md": b"# taut\n",
            "backend/app/server.py": b"print('hi')\n",
        },
        executable="backend/app/server.py",
    )
    files, executables = extract_repo_tarball(tmp_path, archive)
    assert files == {
        "README.md": b"# taut\n",
        "backend/app/server.py": b"print('hi')\n",
    }
    assert executables == ["backend/app/server.py"]


def test_extract_repo_tarball_skips_unsafe_entries(tmp_path):
    archive = _build_archive(
        "prefix",
        {
            "ok.txt": b"fine",
            "sub/../../escape.txt": b"bad",
        },
    )
    files, _ = extract_repo_tarball(tmp_path, archive)
    assert files == {"ok.txt": b"fine"}


def test_write_workspace_files_replace_and_merge(tmp_path):
    (tmp_path / "old.txt").write_text("previous work")
    write_workspace_files(tmp_path, {"README.md": b"repo readme"}, replace=True)
    assert (tmp_path / "old.txt").exists() is False
    assert (tmp_path / "README.md").read_bytes() == b"repo readme"

    write_workspace_files(tmp_path, {"src/app.py": b"print(1)"}, replace=False)
    assert (tmp_path / "README.md").exists()
    assert (tmp_path / "src" / "app.py").read_bytes() == b"print(1)"


def test_snapshot_round_trip_and_validation(tmp_path):
    assert load_snapshot(tmp_path) is None

    snapshot = {
        "version": 1,
        "repo": "kartheekbvs/taut",
        "branch": "main",
        "commit_sha": "a" * 40,
        "tree_sha": "b" * 40,
        "files": {"README.md": git_blob_sha(b"readme")},
        "executables": [],
        "pulled_at": "2026-01-01T00:00:00+00:00",
    }
    save_snapshot(tmp_path, snapshot)
    assert load_snapshot(tmp_path) == snapshot
    assert (tmp_path / SYNC_DIRECTORY / "github-sync.json").is_file()

    broken = tmp_path / SYNC_DIRECTORY / "github-sync.json"
    broken.write_text(json.dumps({"version": 99}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_snapshot(tmp_path)


def test_collect_workspace_files_skips_sync_and_ignored_dirs(tmp_path):
    (tmp_path / "README.md").write_text("repo")
    (tmp_path / SYNC_DIRECTORY).mkdir()
    (tmp_path / SYNC_DIRECTORY / "github-sync.json").write_text("{}")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('app')")

    collected = collect_workspace_files(tmp_path)
    assert set(collected) == {"README.md", "src/app.py"}
    assert collected["README.md"][0] == git_blob_sha(b"repo")
    assert collected["README.md"][1] == "100644"


def test_diff_against_snapshot_classifies_changes(tmp_path):
    readme_sha = git_blob_sha(b"readme")
    old_sha = git_blob_sha(b"old")
    new_sha = git_blob_sha(b"new")

    snapshot_files = {
        "README.md": readme_sha,
        "old.txt": old_sha,
        "kept.txt": git_blob_sha(b"kept"),
    }
    workspace = {
        "README.md": (readme_sha, "100644", b"readme"),
        "old.txt": (new_sha, "100644", b"new"),
        "added.txt": (new_sha, "100644", b"new"),
        "kept.txt": (git_blob_sha(b"kept"), "100644", b"kept"),
    }

    diff = diff_against_snapshot(snapshot_files, [], workspace)
    assert diff["changed"] == ["old.txt"]
    assert diff["added"] == ["added.txt"]
    assert diff["deleted"] == []


def test_diff_against_snapshot_detects_mode_change(tmp_path):
    kept_sha = git_blob_sha(b"script")
    snapshot_files = {"run.sh": kept_sha}
    workspace = {"run.sh": (kept_sha, "100755", b"script")}
    diff = diff_against_snapshot(snapshot_files, [], workspace)
    assert diff["changed"] == ["run.sh"]


def test_diff_against_snapshot_reports_deleted(tmp_path):
    snapshot_files = {"gone.txt": git_blob_sha(b"gone")}
    diff = diff_against_snapshot(snapshot_files, [], {})
    assert diff["deleted"] == ["gone.txt"]
    assert diff["changed"] == [] and diff["added"] == []


def test_summary_paths_is_bounded():
    paths = [f"file-{index}.txt" for index in range(50)]
    summary = _summary_paths(paths)
    assert summary["count"] == 50
    assert len(summary["sample"]) == 20
    assert summary["truncated"] is True


def test_validate_branch_accepts_git_names():
    from taut_mcp.server.tools.github import validate_branch

    assert validate_branch("main") == "main"
    assert validate_branch("feature/login-flow") == "feature/login-flow"
    assert validate_branch(" release/v1.0 ") == "release/v1.0"


@pytest.mark.parametrize(
    "value",
    ["", "bad branch", "we?rd", "x" * 201, "a..b", "semi;colon"],
)
def test_validate_branch_rejects_unsafe(value):
    from taut_mcp.server.tools.github import validate_branch

    with pytest.raises(ValueError):
        validate_branch(value)
