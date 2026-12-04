"""Settings: recipe.toml defaults, local.toml overrides for this Mac, then upper-case environment variables."""

from __future__ import annotations

import os
import re
import shlex
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPE_TOML = ROOT / "recipe.toml"
LOCAL_TOML = ROOT / "local.toml"

VALID_PROFILES = ("chat", "reference")
VALID_QUANTS = ("int4", "fp8", "bf16")
VALID_EFFORTS = ("", "low", "high", "max")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _parse_bool(raw: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


@dataclass
class Settings:
    # [model]
    repo: str = ""
    revision: str = ""
    served_name: str = ""
    model_dir: str = ""
    dflash2_repo: str = ""
    dflash2_revision: str = ""
    dflash2_sha256: str = ""
    drafter_dir: str = ""

    # [engine]
    tensorfold_repo: str = ""
    tensorfold_branch: str = ""
    tensorfold_sha: str = ""
    tensorfold_src: str = ""
    zig: str = ""
    zig_cpu: str = "native"
    binary: str = ""

    # [local]
    host: str = "127.0.0.1"
    port: int = 8888
    hf_cache: str = "~/.cache/huggingface"
    tf_cache: str = "~/.cache/tensorfold-glm53-derisked-exl3"

    # [serve]
    profile: str = "chat"
    context: int = 1048576
    parallel: int = 2
    drafts: bool = True
    thinking: bool = False
    reasoning_effort: str = ""
    max_tokens: int = 32768
    thinking_reserve: int = 0
    loop_guard: bool = False
    temperature: str = "0"
    prompt_cache_gib: float = 16.0
    core_quant: str = "int4"
    drafter_quant: str = "int4"
    kv_bf16: bool = False
    keep_warm: int = 0
    dashboard: bool = False
    api_key: str = ""
    extra_args: str = ""
    extra_env: str = ""
    wired_limit_mb: int = 471040
    memory_margin_gib: float = 16.0

    @staticmethod
    def path(raw: str) -> Path:
        return Path(raw).expanduser()

    @property
    def hf_cache_dir(self) -> Path:
        return self.path(self.hf_cache)

    @property
    def cache(self) -> Path:
        return self.path(self.tf_cache)

    @property
    def build_dir(self) -> Path:
        return self.cache / f"tensorfold-{self.tensorfold_sha[:12]}"

    @property
    def built_binary(self) -> Path:
        return self.build_dir / "zig-out" / "native" / "bin" / "tensorfold-native"

    @property
    def run_binary(self) -> Path:
        return self.path(self.binary) if self.binary else self.built_binary

    @property
    def pid_file(self) -> Path:
        return self.cache / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.cache / "server.log"

    @property
    def use_drafts(self) -> bool:
        return self.drafts and self.profile != "reference"

    @property
    def url(self) -> str:
        host = "127.0.0.1" if self.host in ("0.0.0.0", "::", "") else self.host
        return f"http://{host}:{self.port}"

    def snapshot_dir(self, repo: str | None = None, revision: str | None = None) -> Path:
        r = repo or self.repo
        rev = revision or self.revision
        return self.hf_cache_dir / "hub" / f"models--{r.replace('/', '--')}" / "snapshots" / rev

    @property
    def model_path(self) -> Path:
        if self.model_dir:
            return self.path(self.model_dir)
        return self.snapshot_dir(self.repo, self.revision)

    @property
    def drafter_path(self) -> Path:
        if self.drafter_dir:
            return self.path(self.drafter_dir)
        return self.snapshot_dir(self.dflash2_repo, self.dflash2_revision)

    def parse_extra_env(self) -> dict[str, str]:
        out: dict[str, str] = {}
        if not self.extra_env.strip():
            return out
        for tok in shlex.split(self.extra_env):
            if "=" not in tok:
                raise ValueError(f"extra_env entry {tok!r} must be KEY=VALUE")
            k, v = tok.split("=", 1)
            if not k or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
                raise ValueError(f"invalid environment variable name in extra_env: {k!r}")
            out[k] = v
        return out

    def serve_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.core_quant != "int4":
            env["GLM_CORE_QUANT"] = self.core_quant
        if self.use_drafts and self.drafter_quant != "int4":
            env["GLM_DRAFTER_QUANT"] = self.drafter_quant
        if self.kv_bf16:
            env["GLM_KV_BF16"] = "1"
        env.update(self.parse_extra_env())
        return env

    def serve_args(self, model_path: Path | None = None, drafter_path: Path | None = None) -> list[str]:
        m_path = model_path or self.model_path
        args = [
            str(self.run_binary),
            "serve",
            str(m_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--name",
            self.served_name,
            "--context",
            str(self.context),
            "--parallel",
            str(self.parallel),
            "--prompt-cache-gib",
            f"{self.prompt_cache_gib:g}",
            "--max-tokens",
            str(self.max_tokens),
            "--temperature",
            self.temperature,
            "--no-update-check",
        ]
        if self.use_drafts:
            d_path = drafter_path or self.drafter_path
            args += ["--drafter", str(d_path)]
        else:
            args += ["--no-drafts"]
        args += ["--thinking" if self.thinking else "--no-thinking"]
        if self.reasoning_effort:
            args += ["--reasoning-effort", self.reasoning_effort]
        if self.thinking_reserve > 0:
            args += ["--thinking-reserve", str(self.thinking_reserve)]
        if self.loop_guard:
            args += ["--loop-guard"]
        if self.dashboard:
            args += ["--dashboard"]
        if self.keep_warm > 0:
            args += ["--keep-warm", str(self.keep_warm)]
        if self.api_key:
            args += ["--api-key", self.api_key]
        if self.extra_args.strip():
            args += shlex.split(self.extra_args)
        return args

    def summary(self) -> str:
        eng = f"binary={self.binary}" if self.binary else f"build@{self.tensorfold_sha[:8]}"
        return (
            f"url={self.url} model={self.served_name} profile={self.profile} "
            f"drafts={int(self.use_drafts)} thinking={int(self.thinking)} context={self.context} parallel={self.parallel} "
            f"temp={self.temperature} core={self.core_quant} drafter_q={self.drafter_quant} "
            f"kv={'bf16' if self.kv_bf16 else 'fp8'} wired_limit={self.wired_limit_mb}MB "
            f"engine={eng}"
        )


def _flatten(data: dict) -> dict:
    flat: dict = {}
    for k, v in data.items():
        if isinstance(v, dict):
            flat.update(v)
        else:
            flat[k] = v
    return flat


def load(local_path: Path | None = None, env: dict[str, str] | None = None) -> Settings:
    env_map = os.environ if env is None else env
    raw = _flatten(tomllib.loads(RECIPE_TOML.read_text()))

    if local_path is None:
        mac_local = env_map.get("MAC_LOCAL", "")
        if mac_local.lower() == "none":
            lp = None
        elif mac_local:
            lp = Path(mac_local).expanduser()
        else:
            lp = LOCAL_TOML
    else:
        lp = local_path

    if lp is not None and lp.is_file():
        raw.update(_flatten(tomllib.loads(lp.read_text())))

    s = Settings()
    by_name = {f.name: f for f in fields(Settings)}
    for k, v in raw.items():
        if k not in by_name:
            raise ValueError(f"unknown setting in toml: {k!r}")
        setattr(s, k, v)

    for f in fields(Settings):
        env_key = f.name.upper()
        if env_key not in env_map:
            continue
        val = env_map[env_key]
        cur = getattr(s, f.name)
        if isinstance(cur, bool):
            setattr(s, f.name, _parse_bool(val))
        elif isinstance(cur, int):
            setattr(s, f.name, int(val))
        elif isinstance(cur, float):
            setattr(s, f.name, float(val))
        else:
            setattr(s, f.name, val)

    return s


def validate(s: Settings) -> list[str]:
    problems: list[str] = []
    if not s.model_dir:
        if not s.repo:
            problems.append("model.repo is empty")
        if not HEX40.match(s.revision):
            problems.append(f"model.revision must be a 40-char git sha, got {s.revision!r}")
    if not s.served_name:
        problems.append("model.served_name is empty")
    if s.profile not in VALID_PROFILES:
        problems.append(f"serve.profile must be one of {VALID_PROFILES}, got {s.profile!r}")
    if not (1 <= s.context <= 1048576):
        problems.append(f"serve.context must be in 1..1048576, got {s.context}")
    if not (1 <= s.parallel <= 16):
        problems.append(f"serve.parallel must be in 1..16, got {s.parallel}")
    if not (1 <= s.port <= 65535):
        problems.append(f"local.port must be in 1..65535, got {s.port}")
    if s.max_tokens < 1:
        problems.append(f"serve.max_tokens must be >= 1, got {s.max_tokens}")
    if s.prompt_cache_gib < 0:
        problems.append(f"serve.prompt_cache_gib must be >= 0, got {s.prompt_cache_gib}")
    if s.temperature.strip() not in ("0", "0.0"):
        problems.append(
            f"serve.temperature={s.temperature!r} is unsupported: native glm_dsa EXL3 is greedy-only (temperature=0)"
        )
    if s.core_quant not in VALID_QUANTS:
        problems.append(f"serve.core_quant must be one of {VALID_QUANTS}, got {s.core_quant!r}")
    if s.drafter_quant not in VALID_QUANTS:
        problems.append(f"serve.drafter_quant must be one of {VALID_QUANTS}, got {s.drafter_quant!r}")
    if s.reasoning_effort not in VALID_EFFORTS:
        problems.append(f"serve.reasoning_effort must be one of {VALID_EFFORTS}, got {s.reasoning_effort!r}")
    if s.wired_limit_mb < 0:
        problems.append(f"serve.wired_limit_mb must be >= 0, got {s.wired_limit_mb}")
    if s.use_drafts and not s.drafter_dir:
        if not s.dflash2_repo:
            problems.append("model.dflash2_repo is empty with drafts enabled")
        if not HEX40.match(s.dflash2_revision):
            problems.append(f"model.dflash2_revision must be a 40-char git sha, got {s.dflash2_revision!r}")
        if s.dflash2_sha256 and not HEX64.match(s.dflash2_sha256):
            problems.append(f"model.dflash2_sha256 must be a 64-char hex sha256, got {s.dflash2_sha256!r}")
    if not s.binary:
        if not HEX40.match(s.tensorfold_sha):
            problems.append(f"engine.tensorfold_sha must be a 40-char git sha, got {s.tensorfold_sha!r}")
        if not s.tensorfold_repo:
            problems.append("engine.tensorfold_repo is empty")
    if s.extra_args.strip():
        try:
            extra = shlex.split(s.extra_args)
        except ValueError as exc:
            problems.append(f"serve.extra_args parse error: {exc}")
            extra = []
        for forbidden in ("--speed-up", "--vision", "--vision-urls"):
            if forbidden in extra:
                problems.append(f"serve.extra_args contains unsupported flag {forbidden} for single-Mac GLM-5.3 EXL3")
    try:
        s.parse_extra_env()
    except ValueError as exc:
        problems.append(str(exc))
    return problems
