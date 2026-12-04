"""Checkpoints: pinned Hugging Face snapshots for the EXL3 target model (gated) and DFlash2 drafter (Apache-2.0)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from .config import Settings

TARGET_REQUIRED = (
    "config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)

DRAFTER_REQUIRED = (
    "config.json",
    "model.safetensors",
)


def target_complete(snapshot: Path) -> bool:
    """Every required file and every shard named by model.safetensors.index.json exists."""
    if not all((snapshot / f).is_file() for f in TARGET_REQUIRED):
        return False
    try:
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    shards = set(index.get("weight_map", {}).values())
    return bool(shards) and all((snapshot / sh).is_file() for sh in shards)


def drafter_complete(snapshot: Path) -> bool:
    return all((snapshot / f).is_file() for f in DRAFTER_REQUIRED)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def verify_drafter_sha256(snapshot: Path, expected: str) -> None:
    if not expected:
        return
    weights = snapshot / "model.safetensors"
    if not weights.is_file():
        raise RuntimeError(f"missing DFlash2 weights: {weights}")
    have = sha256_file(weights)
    if have != expected:
        raise RuntimeError(
            f"DFlash2 sha256 mismatch for {weights}: got {have}, expected {expected}"
        )


def _hf_token(hf_cache: Path) -> str | None:
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        tok = os.environ.get(var, "").strip()
        if tok:
            return tok
    token_file = hf_cache / "token"
    if token_file.is_file():
        tok = token_file.read_text().strip()
        if tok:
            return tok
    return None


def check_hf_access(repo: str, revision: str, hf_cache: Path) -> None:
    """Send one HEAD request for config.json to catch 401/403 on gated repositories before a 420 GB download."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/config.json"
    headers = {"User-Agent": "glm53-derisked-exl3-m5-ultra/1.0"}
    tok = _hf_token(hf_cache)
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, method="HEAD", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            if resp.status < 400:
                return
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise RuntimeError(
                f"Hugging Face returned 401 Unauthorized for {repo}@{revision[:8]} (gated repository).\n"
                f"1. Accept the model terms at https://huggingface.co/{repo}\n"
                f"2. Create a read token at https://huggingface.co/settings/tokens\n"
                f"3. Run `hf auth login` or pass HF_TOKEN=hf_... in the environment."
            ) from exc
        if exc.code == 403:
            raise RuntimeError(
                f"Hugging Face returned 403 Forbidden for {repo}@{revision[:8]}.\n"
                f"Your account has not yet accepted the gated terms (or your fine-grained token cannot read gated repos).\n"
                f"Visit https://huggingface.co/{repo}, accept the terms, and ensure your token has gated-repo read access."
            ) from exc
        raise RuntimeError(f"Hugging Face HEAD check for {repo}@{revision[:8]} failed: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Hugging Face for {repo}: {exc.reason}") from exc


def _hf_download(repo: str, revision: str, hf_cache: Path) -> None:
    hf = shutil.which("hf") or shutil.which("huggingface-cli")
    if not hf:
        raise RuntimeError("the `hf` CLI is missing: install with `pip install -U huggingface_hub`")
    env = {**os.environ, "HF_HOME": str(hf_cache)}
    cmd = [hf, "download", repo, "--revision", revision]
    print(f"+ {hf} download {repo} --revision {revision}", flush=True)
    p = subprocess.run(cmd, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"hf download {repo}@{revision[:8]} exited with code {p.returncode}")


def ensure_target(s: Settings, download: bool = True) -> Path:
    snap = s.model_path
    if target_complete(snap):
        print(f"Target checkpoint: {snap}", flush=True)
        return snap
    if s.model_dir:
        raise RuntimeError(f"model_dir={snap} is missing required checkpoint files or safetensors shards")
    if not download:
        raise RuntimeError(f"no complete snapshot of {s.repo}@{s.revision[:8]} at {snap} (--no-download)")
    check_hf_access(s.repo, s.revision, s.hf_cache_dir)
    print(f"Downloading {s.repo}@{s.revision[:8]} (~420 GB, 49 shards)...", flush=True)
    _hf_download(s.repo, s.revision, s.hf_cache_dir)
    if not target_complete(snap):
        raise RuntimeError(f"{snap} is incomplete after hf download")
    return snap


def ensure_drafter(s: Settings, download: bool = True, verify_hash: bool = True) -> Path | None:
    if not s.use_drafts:
        return None
    snap = s.drafter_path
    if drafter_complete(snap):
        if verify_hash and not s.drafter_dir:
            verify_drafter_sha256(snap, s.dflash2_sha256)
        print(f"DFlash2 drafter:   {snap}", flush=True)
        return snap
    if s.drafter_dir:
        raise RuntimeError(f"drafter_dir={snap} is missing config.json or model.safetensors")
    if not download:
        raise RuntimeError(f"no complete snapshot of {s.dflash2_repo}@{s.dflash2_revision[:8]} at {snap} (--no-download)")
    print(f"Downloading {s.dflash2_repo}@{s.dflash2_revision[:8]} (~4.6 GB, Apache-2.0)...", flush=True)
    _hf_download(s.dflash2_repo, s.dflash2_revision, s.hf_cache_dir)
    if not drafter_complete(snap):
        raise RuntimeError(f"{snap} is incomplete after hf download")
    if verify_hash:
        verify_drafter_sha256(snap, s.dflash2_sha256)
    return snap
