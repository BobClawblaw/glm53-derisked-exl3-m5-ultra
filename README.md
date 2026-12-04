# GLM-5.3-DERISKED-Cyber EXL3 4bpw on one 512 GB M5 Ultra

Serve [Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw)
— the full 78-layer GLM-5.3 (`GlmMoeDsaForCausalLM`, DSA attention + shared indexer, 256 routed EXL3 4 bpw `mul1`
experts, top-8) — on a **single 512 GB Apple M5 Ultra Mac Studio** with TensorFold's native Metal engine and
[IncoAI's GLM-5.3 DFlash2](https://huggingface.co/incoai/GLM-5.3-DFlash2) speculative drafter.

- **Context:** the full **1,048,576-token** window (FP8 E4M3 KV cache + FP8 DSA indexer cache).
- **Concurrency:** 2 concurrent streams by default (`parallel = 2`, engine supports up to 16), plus 16 GiB of kept
  prompt states (`--prompt-cache-gib 16`).
- **Drafter:** native Metal DFlash2 (`incoai/GLM-5.3-DFlash2`, Apache-2.0, 6 layers, block size 8, 6 hidden-state taps,
  CPU-resident BF16 candidate selector codebooks), proposing up to 7 tokens per step.
- **Engine:** the [`glm53-exl3-metal-single`](https://github.com/BobClawblaw/TensorFold/tree/glm53-exl3-metal-single)
  branch of [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold), pinned at `3bcfd400d` (based on
  upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) `fabe4c2fb`).
- **API:** OpenAI-compatible (`/v1/chat/completions`, `/v1/models`) and Anthropic-compatible (`/v1/messages`) on port
  `8888`, model `glm-5.3-derisked-cyber`.

## Requirements

- **Hardware:** Mac Studio with **Apple M5 Ultra** and **512 GB unified memory** (tested on `Mac17,15`, 36-core CPU,
  80-core GPU, Metal 4, macOS 27.2.1). Resident server footprint at default settings is ~352 GiB.
- **Disk:** ~430 GB free for the 49-shard EXL3 target checkpoint (420.4 GB / 391.6 GiB) plus the DFlash2 drafter
  (4.6 GB) and Zig build cache.
- **Toolchain:** [Zig 0.17.0](https://ziglang.org/download/) (pinned in TensorFold's `.zig-version`), Python 3.11+
  (stdlib only, no pip packages required by `mac/`), and the Hugging Face CLI (`pip install -U huggingface_hub`) if
  downloading snapshots.
- **macOS GPU wired ceiling:** macOS's default `iogpu.wired_limit_mb` (0) caps GPU wired memory below what a ~352 GiB
  model needs. Raise it before launching (resets on reboot):

```sh
sudo sysctl iogpu.wired_limit_mb=471040   # 460 GiB minimum (491520 / 480 GiB also tested)
```

`python3 -m mac up` refuses to start if `iogpu.wired_limit_mb` is 0 or below `wired_limit_mb` in `recipe.toml`.

## Gated checkpoint access

[Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw](https://huggingface.co/Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw) is a
gated repository (automatic access after accepting the Z.AI GLM-5.3 License and Blackfrost-Research / Mia's AI Lab
responsible-use terms):

1. Open the [model page on Hugging Face](https://huggingface.co/Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw), sign in,
   and accept the terms.
2. Create a read token at <https://huggingface.co/settings/tokens> (if fine-grained, grant read access to gated
   repositories).
3. Authenticate once with `hf auth login`, or pass `HF_TOKEN=hf_...` in the environment of `python3 -m mac download` /
   `python3 -m mac up`.

`mac download` and `mac up` send a single `HEAD` request for the pinned `config.json` before downloading and stop with
actionable instructions on HTTP `401` or `403`. `incoai/GLM-5.3-DFlash2` is public (Apache-2.0) and requires no gate.

## Quick start

```sh
cp local.example.toml local.toml          # edit paths (zig, tensorfold_src, port) if needed
python3 -m mac validate                   # validate config and print the exact serve command
sudo sysctl iogpu.wired_limit_mb=471040   # raise GPU wired ceiling (resets at reboot)
python3 -m mac up                         # downloads snapshots, builds pinned TensorFold, serves
```

Other commands:

| Command | What it does |
|---|---|
| `python3 -m mac validate` | checks `recipe.toml` + `local.toml` + env overrides without touching disk or network |
| `python3 -m mac download` | downloads the pinned target EXL3 checkpoint and DFlash2 drafter (verifies DFlash2 SHA-256) |
| `python3 -m mac build` | creates a detached worktree/clone at `3bcfd400d` under `tf_cache` and runs `zig build native -Doptimize=ReleaseFast` |
| `python3 -m mac up` | checks wired ceiling + free memory, ensures weights & binary, starts the server and waits for `/v1/models` |
| `python3 -m mac status` | prints pid, `iogpu.wired_limit_mb`, available memory, and served model IDs |
| `python3 -m mac logs [-n 40]` | tails the server log |
| `python3 -m mac chat "..."` | sends one greedy prompt to the running server (`--no-thinking` sets `reasoning_effort=low`) |
| `python3 -m mac command` | prints the exact environment variables and `tensorfold-native serve` command |
| `python3 -m mac down` | stops the server started by `up` |
| `python3 -m mac launchd --port 8888` | writes `~/Library/LaunchAgents/com.tensorfold.glm53-derisked-exl3.plist` (not auto-loaded) |

To serve **without** DFlash2 (undrafted reference mode, skips downloading DFlash2):

```sh
PROFILE=reference python3 -m mac up
```

## What the TensorFold branch adds (`glm53-exl3-metal-single`)

Upstream TensorFold's `glm_dsa` family (`fabe4c2fb`) runs GLM-5.3 in EXLR8 format across a two-Mac pair (`--speed-up`).
The pinned branch (`3bcfd400d`) extends `families/glm_dsa` to serve HF EXL3 4 bpw checkpoints natively on one 512 GB Mac:

- **Zero-double-cache EXL3 shard loader (`weights_exl3.zig`):** opens the 49 `.safetensors` shards with `F_NOCACHE` and
  evicts stale file-cache pages via `msync`, streaming directly into Metal buffers so macOS never duplicates 392 GiB in
  the unified buffer cache alongside GPU memory.
- **Load-time core packing (`GLM_CORE_QUANT`, default `int4`):** keeps EXL3 `mul1` routed experts in their native
  trellis format, packs BF16 attention/shared/dense projections into M5-tiled INT4 (or `fp8` / `bf16`), keeps
  `embed_tokens` in BF16, and packs `lm_head` to FP8 (`bf16` when `GLM_CORE_QUANT=bf16`).
- **M5 NAX tensor-unit Metal kernels (`exl3_m5.metal`, `dense_m5.metal`, `mla_m5.metal`):**
  - Fused SWAR `mul1` EXL3 routed-expert matmuls for decode (split-K) and 64-row shared-weight prompt prefill.
  - Split-K and 64-row prompt NAX dense matmuls over tiled INT4/FP8/BF16 weights.
  - Single-pass and split-K NAX FlashMLA attend, latent query absorb, and NAX DSA indexer scoring.
- **FP8 KV and DSA indexer caches (default, `GLM_KV_BF16=1` disables):** stores 648 B/row FP8 E4M3 latent + BF16 RoPE
  KV entries and 132 B/row FP8 indexer keys, fitting 1M context x 2 streams + 16 GiB prompt cache cleanly alongside the
  weights in 512 GB.
- **Native Metal DFlash2 drafter (`dflash2.zig`, `dflash2_m5.metal`):** captures the 6 target residual taps
  `[5, 19, 33, 47, 61, 75]`, runs the 6-layer block-8 drafter with tiled INT4/FP8 linears (`GLM_DRAFTER_QUANT`), batches
  multiple concurrent streams in one forward pass, and traces candidate paths via CPU-resident BF16 selector codebooks.

## Preliminary measured results

Measured on one **Mac Studio M5 Ultra (80-core GPU, 512 GB unified memory, macOS 27.2.1)** with `iogpu.wired_limit_mb=491520`,
serving `Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw@2864dc21` + `incoai/GLM-5.3-DFlash2@8f02251d`,
`--context 1048576 --parallel 2 --prompt-cache-gib 16 --temperature 0`, TensorFold `glm53-exl3-metal-single` (`3bcfd400d`):

- **Resident memory:** ~352 GiB RSS (68.8% of 512 GB) with 1M context x 2 streams and DFlash2 loaded.
- **Drafting speedup (`quality.suite` `drafts`, 12 prompts):** **37 tok/s drafted vs 20 tok/s undrafted** (~1.85x),
  9/12 byte-identical to undrafted (the 3 divergences are coherent late-reply FP rounding tie-breaks after chars 411,
  568, and 971).
- **Preliminary quality suite checks (run `20261204-035636-dsv41-quality`, greedy):**

| Check | Result | Notes |
|---|---|---|
| `streaming` | 4/4 (100%) | streamed equals non-streamed (text and token count) |
| `stop` | 3/3 (100%) | stopped before stop string |
| `thinking` | 10/10 (100%) | `reasoning_content` present, zero `<think>` leaks into `content` |
| `copy` | 2/2 (100%) | byte-identical verbatim copy |
| `max-tokens` | 3/3 (100%) | exact token cap and `finish_reason` |
| `json` | 30/30 (100%) | all valid JSON |
| `tools` | 58/60 (96.7%) | |
| `ifeval` (thinking off) | 104/150 loose (69.3%), 96/150 strict | |
| `multiturn` (thinking on, `reasoning_effort: low`) | 8/8 (100%) | all 8 facts recalled across 6 turns; prompt cache resumed `21 -> 121 -> 287 -> 488 -> 703` tokens |

Full GSM8K, MGSM, MMLU, MATH-500, thinking-on IFEval/GSM8K, and decode/prefill ruler sweeps will be added under
`evidence/` once the harness runs complete.

## Settings

All keys live in `recipe.toml` and can be overridden in `local.toml` or via upper-case environment variables
(e.g. `PORT=8890 PARALLEL=1 python3 -m mac up`).

| Key | Default | Meaning |
|---|---|---|
| `context` | `1048576` | Shared context window in tokens (1 to 1,048,576) |
| `parallel` | `2` | Concurrent request streams (1 to 16) |
| `profile` | `"chat"` | `"chat"` (DFlash2 drafts) or `"reference"` (`--no-drafts`) |
| `drafts` | `true` | Enable DFlash2 speculative decoding (`--drafter`) |
| `thinking` | `true` | Reasoning enabled by default |
| `reasoning_effort` | `""` | `""` (template default `max`), `"low"`, `"high"`, or `"max"` |
| `temperature` | `"0"` | Must be `"0"` (native `glm_dsa` EXL3 is greedy-only) |
| `prompt_cache_gib` | `16` | Prompt-cache snapshot memory budget in GiB |
| `core_quant` | `"int4"` | `GLM_CORE_QUANT`: `"int4"` (tiled), `"fp8"`, or `"bf16"` |
| `drafter_quant` | `"int4"` | `GLM_DRAFTER_QUANT`: `"int4"`, `"fp8"`, or `"bf16"` |
| `kv_bf16` | `false` | `false` uses FP8 E4M3 KV + indexer caches; `true` sets `GLM_KV_BF16=1` |
| `wired_limit_mb` | `471040` | Minimum `iogpu.wired_limit_mb` enforced by `mac up` (`0` skips check) |
| `memory_margin_gib` | `16` | Minimum free headroom above ~355 GiB enforced by `mac up` (`0` skips check) |
| `binary` | `""` | Optional path to a prebuilt `tensorfold-native` binary (skips `zig build`) |

## Known limits

- **Greedy decoding only:** `glm_dsa` currently enforces `temperature = 0`; sampled requests (`temperature > 0`) return
  an error explaining the limit.
- **No native thinking-off toggle in GLM-5.3's chat template:** GLM-5.3's `chat_template.jinja` always renders
  `<|system|>Reasoning Effort: <level>` and opens `<|assistant|><think>`. When a client forces
  `chat_template_kwargs: {"enable_thinking": false}` *without* lowering `reasoning_effort`, TensorFold closes
  `<think></think>` while leaving `Reasoning Effort: Max` in the prompt — on `GLM-5.3-DERISKED-Cyber`, that
  contradiction can trigger a greedy repetition loop on short declarative turns (causing the `behaviour.multiturn`
  thinking-off check to score `0/8` with both `cached=0` and `draft=false`). Keep thinking enabled (the model's trained
  mode, where 6-turn `multiturn` scores **8/8** with prompt-cache reuse) or pass `reasoning_effort: "low"` when
  suppressing thinking.
- **No structured grammar (`response_format` JSON schema) or vision input** on `glm_dsa`.
- **Single-Mac EXL3 only:** do not pass `--speed-up` with EXL3 checkpoints (`--speed-up` is for two-Mac EXLR8 pairs).
- **Other GLM-5.3 EXL3 checkpoints:** `weights_exl3.zig` supports any `GlmMoeDsaForCausalLM` checkpoint with
  `quantization_config.quant_method == "exl3"` and 4 bpw `mul1` routed experts; override `model.repo` + `model.revision`
  (or `model.model_dir`) in `local.toml` to serve another compatible EXL3 checkpoint.

## Running at login (`launchd`)

```sh
python3 -m mac launchd --port 8888
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.tensorfold.glm53-derisked-exl3.plist
```

Note that `sysctl iogpu.wired_limit_mb` resets on reboot; ensure it is raised at boot (or set `wired_limit_mb = 0` only
if you manage it separately) before the agent starts.

## License

- Recipe orchestrator, config, tests, and documentation: **MIT** ([LICENSE](LICENSE)).
- TensorFold engine and `glm53-exl3-metal-single` branch: **Apache-2.0** ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)).
- `incoai/GLM-5.3-DFlash2` drafter weights: **Apache-2.0** (downloaded directly from Hugging Face).
- `Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw` target weights: **GLM-5.3 License** + Blackfrost-Research / Mia's AI
  Lab responsible-use terms (gated; downloaded directly from Hugging Face, never redistributed). See [NOTICE](NOTICE).
