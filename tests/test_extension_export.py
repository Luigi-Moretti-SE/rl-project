"""Tests for DQN-to-JS export and MV3 Chrome Extension integrity."""

import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

from agents.dqn import DQNAgent, DQNConfig
from export_extension import build_console_bundle, export_dqn_checkpoint, write_models_js


REPO_ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = REPO_ROOT / "extension"


def _numpy_forward(model_dict: dict, obs: np.ndarray) -> np.ndarray:
    vec = obs.astype(np.float64)
    layers = model_dict["layers"]
    for idx, layer in enumerate(layers):
        weight = np.asarray(layer["weight"], dtype=np.float64)
        bias = np.asarray(layer["bias"], dtype=np.float64)
        vec = weight @ vec + bias
        if idx < len(layers) - 1:
            vec = np.maximum(vec, 0.0)
    return vec


class ExtensionExportTests(unittest.TestCase):
    def test_exported_weights_match_pytorch_q_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "test_dqn.pt"
            agent = DQNAgent(DQNConfig(hidden_dims=(32, 32)), seed=7)
            agent.save(ckpt_path, step=100)

            exported = export_dqn_checkpoint(ckpt_path, label="test_dqn", precision=6)
            self.assertEqual(exported["label"], "test_dqn")
            self.assertEqual(exported["obs_dim"], 11)
            self.assertEqual(exported["n_actions"], 3)
            self.assertEqual(exported["hidden_dims"], [32, 32])
            self.assertEqual(len(exported["layers"]), 3)

            rng = np.random.default_rng(123)
            max_err = 0.0
            for _ in range(15):
                obs = rng.uniform(-1.0, 1.0, size=11).astype(np.float32)
                torch_q = agent.q_values(obs)
                np_q = _numpy_forward(exported, obs)
                max_err = max(max_err, float(np.max(np.abs(torch_q - np_q))))

            self.assertLess(max_err, 1e-4)

    def test_write_models_js_and_bundle_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_path = tmp_dir / "tiny.pt"
            agent = DQNAgent(DQNConfig(hidden_dims=(16, 16)), seed=3)
            agent.save(ckpt_path, step=10)

            models_js = write_models_js([("tiny", ckpt_path)], out_dir=tmp_dir, precision=5)
            text = models_js.read_text(encoding="utf-8")
            self.assertIn("globalThis.__DINO_RL_MODELS__ = ", text)

            json_part = text.split("globalThis.__DINO_RL_MODELS__ = ", 1)[1].strip().rstrip(";")
            parsed = json.loads(json_part)
            self.assertEqual(parsed["actions"], ["RUN", "JUMP", "DUCK"])
            self.assertEqual(parsed["defaultModel"], "tiny")
            self.assertEqual(len(parsed["observationScales"]), 11)
            self.assertIn("tiny", parsed["models"])

            (tmp_dir / "adapter.js").write_text("// adapter stub\n", encoding="utf-8")
            (tmp_dir / "agent.js").write_text("// agent stub\n", encoding="utf-8")
            bundle = build_console_bundle(tmp_dir)
            self.assertIsNotNone(bundle)
            bundle_text = bundle.read_text(encoding="utf-8")
            self.assertIn("adapter stub", bundle_text)
            self.assertIn("agent stub", bundle_text)
            self.assertIn("globalThis.__DINO_RL_MODELS__", bundle_text)

    def test_extension_manifest_and_assets_are_mv3_valid(self) -> None:
        reserved = [p.name for p in EXT_DIR.rglob("*") if p.name.startswith("_")]
        self.assertEqual(reserved, [], f"Chrome rejects '_' prefixed paths in unpacked extensions: {reserved}")

        manifest_path = EXT_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(manifest["manifest_version"], 3)
        popup_rel = manifest.get("action", {}).get("default_popup")
        self.assertTrue(popup_rel)
        popup_path = EXT_DIR / popup_rel
        self.assertTrue(popup_path.is_file())

        if "icons" in manifest:
            for icon_rel in manifest["icons"].values():
                self.assertTrue((EXT_DIR / icon_rel).is_file(), f"Missing icon: {icon_rel}")

        scripts = manifest.get("content_scripts", [])
        self.assertGreaterEqual(len(scripts), 2)
        worlds = {entry.get("world") for entry in scripts}
        self.assertIn("MAIN", worlds)
        self.assertIn("ISOLATED", worlds)
        for entry in scripts:
            for js_rel in entry.get("js", []):
                self.assertTrue((EXT_DIR / js_rel).is_file(), f"Missing script: {js_rel}")

        popup_html = popup_path.read_text(encoding="utf-8")
        # No inline script bodies or inline event handler attributes (MV3 CSP).
        self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)[^>]*>", popup_html, re.IGNORECASE))
        inline_scripts = re.findall(r"<script[^>]*>(.*?)</script>", popup_html, re.IGNORECASE | re.DOTALL)
        self.assertTrue(all(body.strip() == "" for body in inline_scripts))
        self.assertIsNone(re.search(r"\son[a-z]+\s*=", popup_html, re.IGNORECASE))

    def test_generated_models_and_console_bundle_present(self) -> None:
        models_js = EXT_DIR / "models.js"
        bundle_js = EXT_DIR / "console_bundle.js"
        self.assertTrue(models_js.is_file())
        self.assertTrue(bundle_js.is_file())

        text = models_js.read_text(encoding="utf-8")
        json_part = text.split("globalThis.__DINO_RL_MODELS__ = ", 1)[1].strip().rstrip(";")
        parsed = json.loads(json_part)
        self.assertIn("dqn_varied_seed0", parsed["models"])
        self.assertIn("dqn_nominal_seed0", parsed["models"])

        bundle_text = bundle_js.read_text(encoding="utf-8")
        self.assertIn("__DINO_RL_MODELS__", bundle_text)
        self.assertIn("__DINO_RL_ADAPTER__", bundle_text)
        self.assertIn("__DINO_RL_AGENT_LOADED__", bundle_text)
        self.assertIn("selectAction", bundle_text)
        self.assertIn("runMargin", bundle_text)

        adapter_text = (EXT_DIR / "adapter.js").read_text(encoding="utf-8")
        self.assertIn("selectAction", adapter_text)
        self.assertIn("runMargin", adapter_text)


if __name__ == "__main__":
    unittest.main()
