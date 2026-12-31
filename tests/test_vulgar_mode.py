"""Tests for optional 18+ Vulgar Mode (SK / Ostrava / Praha) — off by default."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from offlinetranslator.config import (
    LANGUAGES,
    VULGAR_LANGUAGES,
    get_language,
    is_vulgar_code,
    tts_lang_code,
    vulgar_style_label,
)
from offlinetranslator.ollama_client import ModelInfo, OllamaClient, detect_model_profile
from offlinetranslator.prompts import TranslationContext, build_translation_messages
from offlinetranslator.server import create_app
from offlinetranslator.storage import LocalStorage


class _DummyOllama(OllamaClient):
    def __init__(self) -> None:
        super().__init__(base_url="http://127.0.0.1:11434")

    def health(self):
        return {"online": True, "version": "0.18.0", "host": self.base_url}

    def list_models(self):
        return [
            ModelInfo(
                name="perfect-vulgar-multi:latest",
                size_bytes=2_106_671_104,
                parameter_size="4B",
                quantization="Q3_K_M",
                family="gemma3",
                capabilities=("completion",),
                is_cloud=False,
                is_embedding_only=False,
                is_translation_specialized=False,
                supports_thinking=False,
            ),
            ModelInfo(
                name="translategemma:4b",
                size_bytes=3_300_000_000,
                parameter_size="4B",
                quantization="Q4_K_M",
                family="gemma3",
                capabilities=("completion",),
                is_cloud=False,
                is_embedding_only=False,
                is_translation_specialized=True,
                supports_thinking=False,
            ),
        ]


class TestVulgarMode(unittest.TestCase):
    def test_vulgar_catalog_and_prompt_contract(self) -> None:
        self.assertEqual(len(LANGUAGES), 55)
        self.assertEqual(len(VULGAR_LANGUAGES), 9)
        for code in (
            "vulgar-sk",
            "vulgar-sk-zahorie",
            "vulgar-sk-vychod",
            "vulgar-cz-ostrava",
            "vulgar-cz-praha",
            "vulgar-en-us",
            "vulgar-en-uk",
            "vulgar-es-es",
            "vulgar-es-latam",
        ):
            self.assertTrue(is_vulgar_code(code))
        self.assertFalse(is_vulgar_code("sk"))

        self.assertEqual(tts_lang_code("vulgar-sk"), "sk")
        self.assertEqual(tts_lang_code("vulgar-sk-zahorie"), "sk")
        self.assertEqual(tts_lang_code("vulgar-sk-vychod"), "sk")
        self.assertEqual(tts_lang_code("vulgar-cz-ostrava"), "cs")
        self.assertEqual(tts_lang_code("vulgar-cz-praha"), "cs")
        self.assertEqual(tts_lang_code("vulgar-en-us"), "en")
        self.assertEqual(tts_lang_code("vulgar-en-uk"), "en")
        self.assertEqual(tts_lang_code("vulgar-es-es"), "es")
        self.assertEqual(tts_lang_code("vulgar-es-latam"), "es")
        self.assertEqual(detect_model_profile("perfect-vulgar-multi:latest"), "vulgar_sk_cz")

        # Vulgar model must never hijack default general translation model selection
        ollama = _DummyOllama()
        self.assertEqual(ollama.pick_default_model(), "translategemma:4b")

        ctx = TranslationContext(
            source_lang=get_language("sk"),
            target_lang=get_language("vulgar-sk"),
        )
        msgs = build_translation_messages("Idem do práce.", ctx, model_profile="vulgar_sk_cz")
        self.assertEqual(len(msgs), 3)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertIn(vulgar_style_label("vulgar-sk"), msgs[-1]["content"])
        self.assertTrue(msgs[-1]["content"].endswith("Idem do práce."))

    def test_vulgar_setting_off_by_default_and_lockdown_blocks_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = LocalStorage(Path(td) / "test.db")
            app = create_app(storage=store, ollama=_DummyOllama())
            client = app.test_client()

            boot = client.get("/api/bootstrap").get_json()
            self.assertFalse(boot["vulgar_mode"])
            self.assertTrue(boot["vulgar_model_installed"])
            self.assertEqual(len(boot["vulgar_languages"]), 9)

            r = client.post("/api/settings", json={"vulgar_mode": True})
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.get_json()["vulgar_mode"])

            # Offline Network Lockdown must block /api/vulgar/install
            client.post("/api/settings", json={"network_lockdown": True})
            blocked = client.post("/api/vulgar/install")
            self.assertEqual(blocked.status_code, 403)


if __name__ == "__main__":
    unittest.main()
