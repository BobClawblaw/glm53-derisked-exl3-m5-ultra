"""The engine binary: a detached worktree or clone of BobClawblaw/TensorFold at the pinned SHA, built with Zig."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .config import Settings


def _run(cmd: list[str], cwd: Path | None = None, timeout: int = 3600) -> str:
    print("+", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} (exit {p.returncode}):\n{p.stdout[-2000:]}{p.stderr[-4000:]}")
    return p.stdout


def _find_zig(s: Settings) -> Path:
    if s.zig:
        p = s.path(s.zig)
        if p.is_file():
            return p
    found = shutil.which("zig")
    if found:
        return Path(found)
    raise RuntimeError(
        f"zig binary not found (configured zig={s.zig!r}). Install Zig 0.17.0 or set engine.zig in local.toml."
    )


def ensure_source(s: Settings) -> Path:
    if (s.build_dir / "build.zig").is_file():
        head = _run(["git", "-C", str(s.build_dir), "rev-parse", "HEAD"]).strip()
        if head != s.tensorfold_sha:
            raise RuntimeError(
                f"{s.build_dir} is at {head[:12]}, not the pinned {s.tensorfold_sha[:12]}; remove it to rebuild"
            )
        return s.build_dir

    s.build_dir.parent.mkdir(parents=True, exist_ok=True)
    src = s.path(s.tensorfold_src) if s.tensorfold_src else None
    if src is not None and (src / ".git").exists():
        have = subprocess.run(
            ["git", "-C", str(src), "cat-file", "-e", f"{s.tensorfold_sha}^{{commit}}"],
            capture_output=True,
        )
        if have.returncode != 0:
            ref = s.tensorfold_branch or s.tensorfold_sha
            _run(["git", "-C", str(src), "fetch", s.tensorfold_repo, ref])
        _run(["git", "-C", str(src), "worktree", "add", "--detach", str(s.build_dir), s.tensorfold_sha])
    else:
        cmd = ["git", "clone", "--no-checkout"]
        if s.tensorfold_branch:
            cmd += ["--branch", s.tensorfold_branch, "--single-branch"]
        cmd += [s.tensorfold_repo, str(s.build_dir)]
        _run(cmd)
        _run(["git", "-C", str(s.build_dir), "checkout", "--detach", s.tensorfold_sha])
    return s.build_dir


def ensure_binary(s: Settings, rebuild: bool = False) -> Path:
    if s.binary:
        b = s.run_binary
        if not b.is_file():
            raise RuntimeError(f"configured engine.binary does not exist: {b}")
        return b

    src = ensure_source(s)
    if s.built_binary.is_file() and not rebuild:
        return s.built_binary

    zig = _find_zig(s)
    zig_ver_file = src / ".zig-version"
    if zig_ver_file.is_file():
        want = zig_ver_file.read_text().strip()
        have = _run([str(zig), "version"]).strip()
        if have != want:
            raise RuntimeError(f"{zig} is Zig {have}; TensorFold pins Zig {want}")

    print(
        f"Building tensorfold-native at {s.tensorfold_sha[:9]} "
        f"(zig build native -Doptimize=ReleaseFast -Dcpu={s.zig_cpu})...",
        flush=True,
    )
    _run(
        [str(zig), "build", "native", "-Doptimize=ReleaseFast", f"-Dcpu={s.zig_cpu}"],
        cwd=src,
        timeout=3600,
    )
    if not s.built_binary.is_file():
        raise RuntimeError(f"build succeeded but produced no binary at {s.built_binary}")
    return s.built_binary
