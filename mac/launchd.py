"""Generate a macOS launchd user agent plist (not loaded automatically)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from .config import ROOT, Settings

LABEL = "com.tensorfold.glm53-derisked-exl3"


def plist(s: Settings, port: int, host: str = "0.0.0.0") -> str:
    python = sys.executable or shutil.which("python3") or "/usr/bin/python3"
    env = {
        "PORT": str(port),
        "HOST": host,
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    }
    env_xml = "".join(f"<key>{k}</key><string>{escape(v)}</string>" for k, v in env.items())
    log = escape(str(s.cache / "launchd.log"))
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key>
  <array><string>{escape(python)}</string><string>-m</string><string>mac</string><string>up</string><string>--foreground</string></array>
  <key>WorkingDirectory</key><string>{escape(str(ROOT))}</string>
  <key>EnvironmentVariables</key><dict>{env_xml}</dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"""


def write(s: Settings, port: int, host: str = "0.0.0.0") -> str:
    s.cache.mkdir(parents=True, exist_ok=True)
    path = Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(plist(s, port, host))
    return (
        f"wrote {path} (not loaded).\n"
        f"Remember iogpu.wired_limit_mb resets on reboot (sudo sysctl iogpu.wired_limit_mb={s.wired_limit_mb}).\n"
        f"Load with: launchctl bootstrap gui/$(id -u) {path}"
    )
