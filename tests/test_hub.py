"""Official Hub repositories must resolve to the matching checkpoint pair."""
import sys
from pathlib import Path

import huggingface_hub
import pytest

from gae.hub import MODEL_REPOS, download_weights, files_for, resolve_model_size


@pytest.fixture
def downloads(monkeypatch):
    monkeypatch.delenv("GAE_HF_REPO", raising=False)
    calls = []

    def mock_download(*, repo_id, filename, local_dir):
        calls.append((repo_id, filename))
        path = Path(local_dir) / filename
        path.write_bytes(b"checkpoint")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", mock_download)
    return calls


@pytest.mark.parametrize("size", ["64", "128"])
def test_official_repo_infers_size(downloads, tmp_path, size):
    repo = MODEL_REPOS[size]
    paths = download_weights(repo, out_dir=tmp_path)
    assert list(paths) == files_for(size)
    assert downloads == [(repo, name) for name in paths]


@pytest.mark.parametrize("size", ["64", "128"])
def test_size_selects_official_repo(downloads, tmp_path, size):
    paths = download_weights(size=size, out_dir=tmp_path)
    assert downloads == [(MODEL_REPOS[size], name) for name in paths]


def test_all_downloads_both_repositories(downloads, tmp_path):
    paths = download_weights(size="all", out_dir=tmp_path)
    assert list(paths) == files_for("all")
    for size in MODEL_REPOS:
        assert (MODEL_REPOS[size], f"gae_{size}.pt") in downloads
        assert (MODEL_REPOS[size], f"flow_gae{size}.pt") in downloads
        assert (MODEL_REPOS[size], f"latent_stats_gae_{size}.pt") in downloads


def test_default_and_repo_override(downloads, monkeypatch, tmp_path):
    assert resolve_model_size() == "64"
    monkeypatch.setenv("GAE_HF_REPO", MODEL_REPOS["128"])
    assert resolve_model_size() == "128"
    download_weights("user/custom-model", size=64, out_dir=tmp_path)
    assert all(repo == "user/custom-model" for repo, _ in downloads)


def test_refuses_mismatched_official_repo(downloads, tmp_path):
    with pytest.raises(ValueError, match="contains GAE-128"):
        download_weights(MODEL_REPOS["128"], size=64, out_dir=tmp_path)
    assert downloads == []


@pytest.mark.parametrize("size", ["64", "128"])
def test_i2v_cli_selects_matching_checkpoint_and_config(downloads, monkeypatch, tmp_path, size):
    from gae import hub
    from scripts.demo import generate

    monkeypatch.setattr(hub, "extract_da3_stats", lambda *_: None)
    monkeypatch.setattr(sys, "argv", [
        "generate.py", "--image", "example.jpg", "--prompt", "A forest scene",
        "--hf-repo", MODEL_REPOS[size], "--ckpt-dir", str(tmp_path),
        "--output", str(tmp_path / "output"),
    ])
    args, extra = generate.parse_args()
    assert not extra
    assert args.size == size
    assert args.flow_ckpt.name == f"flow_gae{size}.pt"
    assert args.codec_ckpt.name == f"gae_{size}.pt"
    assert args.config.name == f"flow_gae{size}.yaml"
    assert args.codec_config.name == f"gae_{size}.yaml"
    assert all(repo == MODEL_REPOS[size] for repo, _ in downloads)
