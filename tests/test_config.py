import hashlib
import tempfile
import unittest
from pathlib import Path

from mac import config, launchd, weights


class ConfigTest(unittest.TestCase):
    def test_defaults_validate_cleanly(self):
        s = config.load(Path("/nonexistent"), env={})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.repo, "Mia-AiLab/GLM-5.3-DERISKED-Cyber-EXL3-4bpw")
        self.assertEqual(s.dflash2_repo, "incoai/GLM-5.3-DFlash2")
        self.assertEqual(s.context, 1048576)
        self.assertEqual(s.parallel, 2)
        self.assertEqual(s.wired_limit_mb, 471040)
        self.assertTrue(s.use_drafts)
        self.assertEqual(s.serve_env(), {})

    def test_serve_args_chat_and_reference_profiles(self):
        s = config.load(Path("/nonexistent"), env={"PORT": "9100", "PARALLEL": "4"})
        args = s.serve_args()
        self.assertEqual(args[1], "serve")
        self.assertEqual(args[args.index("--port") + 1], "9100")
        self.assertEqual(args[args.index("--parallel") + 1], "4")
        self.assertIn("--drafter", args)
        self.assertNotIn("--no-drafts", args)
        self.assertIn("--no-thinking", args)
        self.assertNotIn("--thinking", args)
        self.assertIn("--no-update-check", args)

        think_on = config.load(Path("/nonexistent"), env={"THINKING": "true"})
        self.assertIn("--thinking", think_on.serve_args())
        self.assertNotIn("--no-thinking", think_on.serve_args())

        ref = config.load(Path("/nonexistent"), env={"PROFILE": "reference"})
        ref_args = ref.serve_args()
        self.assertFalse(ref.use_drafts)
        self.assertNotIn("--drafter", ref_args)
        self.assertIn("--no-drafts", ref_args)

    def test_quant_and_kv_env_overrides(self):
        s = config.load(
            Path("/nonexistent"),
            env={"CORE_QUANT": "fp8", "DRAFTER_QUANT": "bf16", "KV_BF16": "true", "EXTRA_ENV": "GLM_EXL3_SK=4"},
        )
        self.assertEqual(config.validate(s), [])
        self.assertEqual(
            s.serve_env(),
            {"GLM_CORE_QUANT": "fp8", "GLM_DRAFTER_QUANT": "bf16", "GLM_KV_BF16": "1", "GLM_EXL3_SK": "4"},
        )

    def test_validation_refusals(self):
        cases = [
            {"TEMPERATURE": "0.7"},
            {"CONTEXT": "0"},
            {"CONTEXT": "2000000"},
            {"PARALLEL": "0"},
            {"PARALLEL": "17"},
            {"PROFILE": "turbo"},
            {"CORE_QUANT": "q2"},
            {"DRAFTER_QUANT": "q3"},
            {"REASONING_EFFORT": "extreme"},
            {"EXTRA_ARGS": "--speed-up link.toml"},
            {"EXTRA_ARGS": "--vision"},
            {"EXTRA_ENV": "BROKEN_ENTRY"},
            {"DFLASH2_SHA256": "not-a-sha"},
        ]
        for env in cases:
            with self.subTest(env=env):
                s = config.load(Path("/nonexistent"), env=env)
                self.assertTrue(config.validate(s), f"expected validation failure for {env}")

    def test_drafter_sha256_verification(self):
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td)
            (snap / "config.json").write_text("{}")
            payload = b"dflash2-test-weights"
            (snap / "model.safetensors").write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            self.assertTrue(weights.drafter_complete(snap))
            weights.verify_drafter_sha256(snap, digest)
            with self.assertRaises(RuntimeError):
                weights.verify_drafter_sha256(snap, "0" * 64)

    def test_target_complete_checks_all_shards(self):
        with tempfile.TemporaryDirectory() as td:
            snap = Path(td)
            for name in weights.TARGET_REQUIRED:
                (snap / name).write_text("{}")
            (snap / "model.safetensors.index.json").write_text(
                '{"weight_map": {"a": "shard-1.safetensors", "b": "shard-2.safetensors"}}'
            )
            self.assertFalse(weights.target_complete(snap))
            (snap / "shard-1.safetensors").write_bytes(b"1")
            (snap / "shard-2.safetensors").write_bytes(b"2")
            self.assertTrue(weights.target_complete(snap))

    def test_launchd_plist_contains_port_and_foreground(self):
        s = config.load(Path("/nonexistent"), env={})
        xml = launchd.plist(s, 8888, host="0.0.0.0")
        self.assertIn("<key>PORT</key><string>8888</string>", xml)
        self.assertIn("<key>HOST</key><string>0.0.0.0</string>", xml)
        self.assertIn("<string>--foreground</string>", xml)
        self.assertIn(launchd.LABEL, xml)


if __name__ == "__main__":
    unittest.main()
