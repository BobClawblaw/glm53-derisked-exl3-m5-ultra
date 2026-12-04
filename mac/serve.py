"""Server lifecycle: wired ceiling check, memory headroom check, up/down/status/logs/chat."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import engine, weights
from .config import Settings

ESTIMATED_LOAD_GIB = 355.0  # ~352 GiB resident for EXL3 4bpw + INT4 core + FP8 KV (1M x 2) + DFlash2


def _alive(p: int) -> bool:
    try:
        os.kill(p, 0)
        return True
    except OSError:
        return False


def pid(s: Settings) -> int | None:
    try:
        p = int(s.pid_file.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None
    return p if _alive(p) else None


def _get_json(url: str, timeout: float = 3.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode() or "{}")
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError, ConnectionError, OSError):
        return None


def wired_limit_mb() -> int | None:
    p = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True)
    try:
        return int(p.stdout.strip()) if p.returncode == 0 else None
    except ValueError:
        return None


def total_ram_gib() -> float | None:
    p = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
    try:
        return int(p.stdout.strip()) / (1 << 30) if p.returncode == 0 else None
    except ValueError:
        return None


def free_gib() -> float | None:
    """Available unified memory (RAM minus wired, compressed, and anonymous pages; file cache yields)."""
    ram = total_ram_gib()
    if ram is None:
        return None
    p = subprocess.run(["vm_stat"], capture_output=True, text=True)
    if p.returncode != 0:
        return None
    try:
        page_size = int(p.stdout.split("page size of ")[1].split()[0])
        pages: dict[str, int] = {}
        for line in p.stdout.splitlines()[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                pages[k.strip()] = int(v.strip().rstrip("."))
        held = sum(
            pages.get(k, 0)
            for k in ("Pages wired down", "Pages occupied by compressor", "Anonymous pages")
        )
        return max(0.0, ram - (held * page_size) / (1 << 30))
    except (IndexError, ValueError):
        return None


def check_wired_limit(s: Settings) -> None:
    if s.wired_limit_mb <= 0:
        return
    have = wired_limit_mb()
    if have is None:
        raise RuntimeError("sysctl iogpu.wired_limit_mb is not readable: this recipe serves on macOS")
    if have == 0 or have < s.wired_limit_mb:
        why = "the macOS default cap" if have == 0 else f"below wired_limit_mb={s.wired_limit_mb}"
        raise RuntimeError(
            f"iogpu.wired_limit_mb is {have} ({why}): a ~352 GiB load needs a higher GPU wired ceiling.\n"
            f"Raise it before starting (resets at reboot):\n"
            f"  sudo sysctl iogpu.wired_limit_mb={s.wired_limit_mb}\n"
            f"or set wired_limit_mb = 0 in local.toml to skip this check."
        )
    print(f"GPU wired ceiling: iogpu.wired_limit_mb={have} (required >= {s.wired_limit_mb})", flush=True)


def check_memory(s: Settings) -> None:
    if s.memory_margin_gib <= 0:
        return
    ram = total_ram_gib()
    if ram is not None and ram < 480.0:
        raise RuntimeError(
            f"detected {ram:.0f} GiB unified memory; GLM-5.3 EXL3 4bpw (~352 GiB resident) requires a 512 GB Mac.\n"
            f"Set memory_margin_gib = 0 in local.toml to override."
        )
    avail = free_gib()
    if avail is not None and avail < ESTIMATED_LOAD_GIB + s.memory_margin_gib:
        raise RuntimeError(
            f"only {avail:.1f} GiB available; need ~{ESTIMATED_LOAD_GIB:.0f} GiB plus {s.memory_margin_gib:g} GiB margin.\n"
            f"Close other heavy processes or lower memory_margin_gib in local.toml."
        )
    if avail is not None:
        print(f"Memory headroom:   {avail:.1f} GiB available (need ~{ESTIMATED_LOAD_GIB:.0f} GiB)", flush=True)


def port_busy(s: Settings) -> bool:
    p = subprocess.run(["lsof", "-nP", f"-iTCP:{s.port}", "-sTCP:LISTEN"], capture_output=True, text=True)
    return bool(p.stdout.strip())


def tail(s: Settings, n: int = 40) -> str:
    if not s.log_file.is_file():
        return "no log"
    return "\n".join(s.log_file.read_text(errors="replace").splitlines()[-n:])


def wait_ready(s: Settings, proc: subprocess.Popen, timeout: int = 1800) -> None:
    print(f"Waiting for {s.url}/v1/models (log: {s.log_file})...", flush=True)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}; tail of {s.log_file}:\n{tail(s, 30)}")
        data = _get_json(f"{s.url}/v1/models", timeout=3.0)
        if data and data.get("data"):
            print(f"Ready in {time.time() - t0:.1f}s at {s.url}/v1 ({s.served_name})", flush=True)
            return
        time.sleep(2.0)
    raise RuntimeError(f"timed out after {timeout}s waiting for {s.url}/v1/models; tail:\n{tail(s, 30)}")


def up(s: Settings, *, foreground: bool = False, download: bool = True, verify_hash: bool = True) -> None:
    existing = pid(s)
    if existing is not None:
        raise RuntimeError(f"server is already running (pid {existing}); run `python3 -m mac down` first")
    if port_busy(s):
        raise RuntimeError(f"port {s.port} is already in use; stop the process on it or change local.port")

    check_wired_limit(s)
    check_memory(s)

    model_path = weights.ensure_target(s, download=download)
    drafter_path = weights.ensure_drafter(s, download=download, verify_hash=verify_hash)
    engine.ensure_binary(s)

    cmd = s.serve_args(model_path=model_path, drafter_path=drafter_path)
    env = {**os.environ, **s.serve_env()}
    s.cache.mkdir(parents=True, exist_ok=True)

    if foreground:
        os.execvpe(cmd[0], cmd, env)
        return

    with s.log_file.open("ab") as log_fp:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    s.pid_file.write_text(f"{proc.pid}\n")
    try:
        wait_ready(s, proc)
    except Exception:
        down(s)
        raise


def down(s: Settings) -> None:
    p = pid(s)
    if p is None:
        s.pid_file.unlink(missing_ok=True)
        print("not running")
        return
    print(f"Stopping server (pid {p})...", flush=True)
    try:
        os.kill(p, signal.SIGTERM)
    except OSError:
        pass
    deadline = time.time() + 30.0
    while time.time() < deadline and _alive(p):
        time.sleep(0.5)
    if _alive(p):
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    s.pid_file.unlink(missing_ok=True)
    print("stopped")


def status(s: Settings) -> str:
    p = pid(s)
    wired = wired_limit_mb()
    avail = free_gib()
    models = _get_json(f"{s.url}/v1/models", timeout=3.0)
    lines = [
        f"url: {s.url}",
        f"pid: {p if p is not None else 'not running'}",
        f"iogpu.wired_limit_mb: {wired if wired is not None else 'n/a'} (recipe min {s.wired_limit_mb})",
        f"available_memory: {f'{avail:.1f} GiB' if avail is not None else 'n/a'}",
    ]
    if models and models.get("data"):
        ids = [m.get("id", "?") for m in models["data"]]
        lines.append(f"serving: {', '.join(ids)}")
    else:
        lines.append("serving: unreachable")
    return "\n".join(lines)


def chat(s: Settings, prompt: str, max_tokens: int = 256, thinking: bool | None = None) -> str:
    body: dict = {
        "model": s.served_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if thinking is False:
        body["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "low"}
    elif thinking is True:
        body["chat_template_kwargs"] = {"enable_thinking": True}
    headers = {"Content-Type": "application/json"}
    if s.api_key:
        headers["Authorization"] = f"Bearer {s.api_key}"
    req = urllib.request.Request(
        f"{s.url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    if reasoning and content:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return content or reasoning
