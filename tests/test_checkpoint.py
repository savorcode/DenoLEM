"""Fail closed when local checkpoint metadata or weight bytes are inconsistent."""

import json
import tempfile
import unittest
from pathlib import Path

from denolem import DenoLEM


class CheckpointTests(unittest.TestCase):
    def test_metadata_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "config.json"
            (root / "model.safetensors").write_bytes(b"bad data")
            config.write_text(json.dumps({"hidden_size": 512}))
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                DenoLEM.from_pretrained(root)
            config.write_text("{}")
            with self.assertRaisesRegex(ValueError, "weights do not match"):
                DenoLEM.from_pretrained(root)
            config.write_text(json.dumps({"weight_sha256": "invalid"}))
            with self.assertRaisesRegex(ValueError, "weight_sha256"):
                DenoLEM.from_pretrained(root)
