"""python3 -m mac up|down|status|logs|build|download|command|chat|validate|launchd"""

from __future__ import annotations

import argparse
import shlex
import sys

from . import config, engine, launchd, serve, weights


def _fmt_command(s: config.Settings) -> str:
    env_parts = [f"{k}={shlex.quote(v)}" for k, v in sorted(s.serve_env().items())]
    cmd = shlex.join(s.serve_args())
    return (" ".join(env_parts) + " " if env_parts else "") + cmd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m mac", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("up", help="download (if needed), build (if needed), and start the server")
    up.add_argument("--foreground", action="store_true", help="exec in the foreground (for launchd)")
    up.add_argument("--no-download", action="store_true", help="refuse to download missing checkpoints")
    up.add_argument("--no-verify-hash", action="store_true", help="skip DFlash2 sha256 verification")

    sub.add_parser("down", help="stop the server `up` started")
    sub.add_parser("status", help="pid, wired ceiling, available memory, and /v1/models health")

    logs = sub.add_parser("logs", help="show the last lines of the server log")
    logs.add_argument("-n", type=int, default=40)

    b = sub.add_parser("build", help="build the pinned TensorFold binary under tf_cache")
    b.add_argument("--rebuild", action="store_true", help="force zig build even if the binary exists")

    dl = sub.add_parser("download", help="download the pinned target EXL3 model and DFlash2 drafter")
    dl.add_argument("--no-verify-hash", action="store_true", help="skip DFlash2 sha256 verification")

    sub.add_parser("command", help="print the exact serve command and environment")

    c = sub.add_parser("chat", help="send one prompt to the running server")
    c.add_argument("prompt")
    c.add_argument("--max-tokens", type=int, default=256)
    c.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=None, help="override server thinking default")

    sub.add_parser("validate", help="validate settings and print the resolved command without touching anything")

    ld = sub.add_parser("launchd", help="write a launchd plist (not loaded)")
    ld.add_argument("--port", type=int, default=8888)
    ld.add_argument("--host", default="0.0.0.0")

    a = p.parse_args(argv)
    try:
        s = config.load()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if a.cmd == "validate":
        problems = config.validate(s)
        if problems:
            print("\n".join(problems), file=sys.stderr)
            return 1
        print(s.summary())
        print(_fmt_command(s))
        return 0

    problems = config.validate(s)
    if problems and a.cmd in ("up", "build", "download", "command"):
        print("\n".join(problems), file=sys.stderr)
        return 1

    try:
        if a.cmd == "up":
            serve.up(s, foreground=a.foreground, download=not a.no_download, verify_hash=not a.no_verify_hash)
        elif a.cmd == "down":
            serve.down(s)
        elif a.cmd == "status":
            print(serve.status(s))
        elif a.cmd == "logs":
            print(serve.tail(s, a.n))
        elif a.cmd == "build":
            print(engine.ensure_binary(s, rebuild=a.rebuild))
        elif a.cmd == "download":
            weights.ensure_target(s, download=True)
            weights.ensure_drafter(s, download=True, verify_hash=not a.no_verify_hash)
        elif a.cmd == "command":
            print(_fmt_command(s))
        elif a.cmd == "chat":
            print(serve.chat(s, a.prompt, max_tokens=a.max_tokens, thinking=a.thinking))
        elif a.cmd == "launchd":
            print(launchd.write(s, a.port, host=a.host))
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
