"""Unit tests for offline Sherpa-ONNX ASR catalog, WAV decoding, Zip-Slip defense, and Hy-MT3 prompts."""

from __future__ import annotations

import io
import struct
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

from offlinetranslator.config import get_language
from offlinetranslator.ollama_client import detect_model_profile
from offlinetranslator.prompts import TranslationContext, build_translation_messages
from offlinetranslator.stt import (
    STT_MODEL_CATALOG,
    OfflineSttManager,
    decode_wav_to_16k_mono_floats,
)


def _make_pcm16_wav(sr: int = 16000, nframes: int = 3200, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [int(10000 * ((i % 40) / 40.0 - 0.5)) for i in range(nframes * channels)]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class TestOfflineSttAndHyMt3(unittest.TestCase):
    def test_stt_catalog_urls_and_selection(self):
        self.assertGreaterEqual(len(STT_MODEL_CATALOG), 10)
        allowed_prefixes = (
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/",
            "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/",
        )
        for m in STT_MODEL_CATALOG:
            self.assertTrue(m.download_url.startswith(allowed_prefixes), f"Unexpected URL: {m.download_url}")
        self.assertTrue(any(m.id == "tinyasr-pl-cs-sk" and m.kind == "tinyasr" for m in STT_MODEL_CATALOG))

        with tempfile.TemporaryDirectory() as tmp:
            mgr = OfflineSttManager(Path(tmp))
            for mid in ("parakeet-tdt-0.6b-v3", "whisper-turbo"):
                d = Path(tmp) / mid
                d.mkdir()
                (d / "encoder.int8.onnx").write_bytes(b"0")
                (d / "tokens.txt").write_text("a 0\n", encoding="utf-8")
                (d / ".ready").write_text("ok\n", encoding="utf-8")

            self.assertEqual(mgr.pick_installed_model("sk").id, "parakeet-tdt-0.6b-v3")
            self.assertEqual(mgr.pick_installed_model("cs").id, "parakeet-tdt-0.6b-v3")
            self.assertEqual(mgr.pick_installed_model("ja").id, "whisper-turbo")
            self.assertEqual(mgr.pick_installed_model("sk", preferred_id="whisper-turbo").id, "whisper-turbo")

    def test_wav_decoding_and_resampling(self):
        wav16 = _make_pcm16_wav(sr=16000, nframes=1600)
        samples, sr = decode_wav_to_16k_mono_floats(wav16)
        self.assertEqual(sr, 16000)
        self.assertEqual(len(samples), 1600)

        wav48 = _make_pcm16_wav(sr=48000, nframes=4800, channels=2)
        samples2, sr2 = decode_wav_to_16k_mono_floats(wav48)
        self.assertEqual(sr2, 16000)
        self.assertEqual(len(samples2), 1600)

    def test_stt_tar_bz2_zip_slip_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            arc = Path(tmp) / "evil.tar.bz2"
            with tarfile.open(arc, "w:bz2") as tf:
                ti = tarfile.TarInfo(name="../../pwned.txt")
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"bad"))
            with self.assertRaises(ValueError):
                OfflineSttManager._extract_tar_bz2_safely(arc, Path(tmp) / "out")

    def test_hymt3_profile_and_prompt(self):
        self.assertEqual(detect_model_profile("Hy-MT3-1.8B-Q4_K_M"), "hymt")
        ctx = TranslationContext(
            source_lang=get_language("sk"),
            target_lang=get_language("de"),
            tone_id="formal",
            glossary={"deployment": "Bereitstellung"},
        )
        msgs = build_translation_messages("Ahoj svet", ctx, model_profile="hymt")
        self.assertEqual(len(msgs), 1)
        self.assertIn("Reference the following translations:", msgs[0]["content"])
        self.assertIn("German", msgs[0]["content"])
        self.assertIn("Ahoj svet", msgs[0]["content"])

    def test_flask_stt_endpoints(self):
        from offlinetranslator.server import create_app
        from offlinetranslator.storage import LocalStorage

        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage=LocalStorage(Path(tmp) / "db.sqlite"))
            client = app.test_client()

            r = client.get("/api/stt/models")
            self.assertEqual(r.status_code, 200)
            data = r.get_json()
            self.assertIn("models", data)
            self.assertGreaterEqual(len(data["models"]), 3)

            r_empty = client.post("/api/stt/transcribe", data=b"")
            self.assertEqual(r_empty.status_code, 400)

            r_bad_del = client.delete("/api/stt/models/does-not-exist")
            self.assertEqual(r_bad_del.status_code, 400)

    def test_first_run_language_selection_and_desktop_lifecycle(self):
        import threading
        import time
        from offlinetranslator.desktop_launcher import DesktopLifecycle
        from offlinetranslator.server import create_app
        from offlinetranslator.storage import LocalStorage
        from offlinetranslator.stt import recommended_stt_model_id
        from offlinetranslator.tts import first_run_voice_ids

        # Environment language + English always covered on first launch
        self.assertEqual(first_run_voice_ids("sk"), ["piper-sk", "kokoro-multi-v1"])
        self.assertEqual(first_run_voice_ids("cs"), ["piper-cs", "kokoro-multi-v1"])
        self.assertEqual(first_run_voice_ids("en"), ["kokoro-multi-v1"])
        self.assertEqual(first_run_voice_ids("ja"), ["kokoro-multi-v1"])
        self.assertEqual(first_run_voice_ids("es-MX"), ["piper-es-mx", "kokoro-multi-v1"])
        self.assertEqual(recommended_stt_model_id("sk"), "parakeet-tdt-0.6b-v3")
        self.assertEqual(recommended_stt_model_id("en"), "parakeet-tdt-0.6b-v3")
        self.assertEqual(recommended_stt_model_id("ja"), "whisper-turbo")

        # Verify source textbox default placeholder in static/index.html is English & i18n-wired
        html = (Path(__file__).resolve().parent.parent / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('data-i18n-placeholder="source_placeholder"', html)
        self.assertIn('placeholder="Type or paste text to translate...', html)

        # Verify DesktopLifecycle survives page refresh and shuts down cleanly on final window close
        closed = threading.Event()
        lc = DesktopLifecycle(closed.set, bye_grace_seconds=0.15, heartbeat_timeout_seconds=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage=LocalStorage(Path(tmp) / "db.sqlite"), desktop_lifecycle=lc)
            client = app.test_client()
            self.assertTrue(client.get("/api/bootstrap").get_json()["desktop_managed"])
            client.post("/api/lifecycle/ping", json={"client_id": "tab-1"})
            client.post("/api/lifecycle/bye", json={"client_id": "tab-1"})
            # Reconnect within grace window (simulates F5 refresh) -> must NOT shut down
            time.sleep(0.05)
            client.post("/api/lifecycle/ping", json={"client_id": "tab-2"})
            time.sleep(0.2)
            self.assertFalse(closed.is_set())
            # Close final tab -> MUST trigger shutdown automatically
            client.post("/api/lifecycle/bye", json={"client_id": "tab-2"})
            self.assertTrue(closed.wait(timeout=1.0))
        lc.stop()

    def test_v14_network_lockdown_ocr_and_double_copy(self):
        from offlinetranslator.hotkey_watcher import DoubleCopyDetector
        from offlinetranslator.ocr import IMAGE_EXTENSIONS, to_tess_code
        from offlinetranslator.server import create_app
        from offlinetranslator.storage import LocalStorage

        # 1) OCR language mappings & supported image extensions
        self.assertEqual(to_tess_code("sk"), "slk")
        self.assertEqual(to_tess_code("cs"), "ces")
        self.assertEqual(to_tess_code("zh-TW"), "chi_tra")
        self.assertEqual(to_tess_code("auto"), "eng")
        self.assertIn(".png", IMAGE_EXTENSIONS)
        self.assertIn(".jpg", IMAGE_EXTENSIONS)

        # 2) DeepL-style Ctrl+C+C double-copy detector
        det = DoubleCopyDetector(window_seconds=0.75, cooldown_seconds=1.2)
        self.assertIsNone(det.observe("Hello world", now=10.0))
        self.assertEqual(det.observe("Hello world", now=10.3), "Hello world")
        # Cooldown blocks immediate re-fire
        self.assertIsNone(det.observe("Hello world", now=10.5))
        # Slow copies (> 0.75s) do NOT trigger
        self.assertIsNone(det.observe("Another text", now=20.0))
        self.assertIsNone(det.observe("Another text", now=21.2))

        # 3) Offline Network Lockdown blocks all download endpoints with HTTP 403
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage=LocalStorage(Path(tmp) / "db.sqlite"))
            client = app.test_client()
            self.assertFalse(client.get("/api/settings").get_json()["network_lockdown"])
            r_on = client.post("/api/settings", json={"network_lockdown": True})
            self.assertEqual(r_on.status_code, 200)
            self.assertTrue(r_on.get_json()["network_lockdown"])
            self.assertEqual(client.post("/api/models/pull", json={"name": "translategemma:4b"}).status_code, 403)
            self.assertEqual(client.post("/api/tts/voices/download", json={"voice_id": "piper-sk"}).status_code, 403)
            self.assertEqual(client.post("/api/stt/models/download", json={"model_id": "parakeet-tdt-0.6b-v3"}).status_code, 403)
            r_off = client.post("/api/settings", json={"network_lockdown": False})
            self.assertFalse(r_off.get_json()["network_lockdown"])

    def test_v172_tinyasr_multipack_routing_restricted_lid_and_readiness(self):
        import gzip as _gzip
        from offlinetranslator.server import create_app
        from offlinetranslator.storage import LocalStorage
        from offlinetranslator.stt import (
            TINYLID_EXACT_BYTES,
            TINYLID_SHA256,
            TINYLID_URL,
            CompanionPack,
            RestrictedLidDetector,
            TinyLidUnavailableError,
            evaluate_tinyasr_readiness,
            gunzip_bounded,
            parse_pack_filename_langs,
            plan_pack_routes,
        )

        # Verify pinned tinylid.bin.gz metadata
        self.assertIn("0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239", TINYLID_URL)
        self.assertEqual(TINYLID_EXACT_BYTES, 3_877_996)
        self.assertEqual(TINYLID_SHA256, "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876")

        # 1) Pack filename language parsing
        self.assertEqual(parse_pack_filename_langs("pl-cs-sk.tzf.gz"), ["pl", "cs", "sk"])
        self.assertEqual(parse_pack_filename_langs("EN-ES-IT-PT.TZF.GZ"), ["en", "es", "it", "pt"])
        self.assertEqual(parse_pack_filename_langs("iw-en.tzf.gz"), ["he", "en"])
        self.assertIsNone(parse_pack_filename_langs("tinylid.bin.gz"))
        self.assertIsNone(parse_pack_filename_langs("silero_vad.onnx.gz"))
        self.assertIsNone(parse_pack_filename_langs("pl-cs-sk.tzf"))
        self.assertIsNone(parse_pack_filename_langs("en--de.tzf.gz"))
        self.assertIsNone(parse_pack_filename_langs("123.tzf.gz"))
        self.assertIsNone(parse_pack_filename_langs("model.tzf.gz"))

        # 2) 2-pack and 3-pack routing in user order (including companion language first)
        comp_en = CompanionPack("tinyasr-en-es-it-pt", "en-es-it-pt.tzf.gz", ("en", "es", "it", "pt"))
        comp_de = CompanionPack("tinyasr-fr-de", "fr-de.tzf.gz", ("fr", "de"))

        p2 = plan_pack_routes(["pl", "cs", "sk"], [comp_de, comp_en], ["en", "sk"], active_id="tinyasr-pl-cs-sk")
        self.assertEqual(p2.covered_languages, ["en", "sk"])
        self.assertEqual(p2.routes[0].pack_id, "tinyasr-en-es-it-pt")
        self.assertEqual(p2.routes[0].owner_pack, 1)
        self.assertEqual(p2.routes[1].pack_id, "tinyasr-pl-cs-sk")
        self.assertEqual(p2.routes[1].owner_pack, 0)

        p3 = plan_pack_routes(["pl", "cs", "sk"], [comp_de, comp_en], ["de", "en", "sk"], active_id="tinyasr-pl-cs-sk")
        self.assertEqual(p3.covered_languages, ["de", "en", "sk"])
        self.assertEqual([r.pack_id for r in p3.routes], ["tinyasr-fr-de", "tinyasr-en-es-it-pt", "tinyasr-pl-cs-sk"])

        # 3) Greedy cover preference & max_packs cap
        c_one = CompanionPack("a-en", "a-en.tzf.gz", ("en",))
        c_two = CompanionPack("z-en-es", "z-en-es.tzf.gz", ("en", "es"))
        pg = plan_pack_routes(["pl", "cs", "sk"], [c_one, c_two], ["sk", "en", "es"], max_packs=2, active_id="tinyasr-pl-cs-sk")
        self.assertEqual(pg.covered_languages, ["sk", "en", "es"])
        self.assertEqual([c.id for c in pg.selected_companions], ["z-en-es"])

        pc = plan_pack_routes(["pl", "cs", "sk"], [comp_en, comp_de], ["sk", "en", "de"], max_packs=2, active_id="tinyasr-pl-cs-sk")
        self.assertEqual(pc.covered_languages, ["sk", "en"])
        self.assertEqual(len(pc.selected_companions), 1)

        # 4) Single-language hint never loads companions
        ps = plan_pack_routes(["pl", "cs", "sk"], [comp_en, comp_de], [], hint="sk", active_id="tinyasr-pl-cs-sk")
        self.assertEqual(ps.selected_companions, ())
        self.assertEqual(ps.covered_languages, ["sk"])

        # 5) RestrictedLidDetector policy + bounded gunzip
        class _FakeLid:
            def __init__(self) -> None:
                self.calls = 0
                self.ret: str | None = "en"

            def languages(self) -> list[str]:
                return ["sk", "en", "cs", "he"]

            def detect(self, samples, candidates, min_speech_samples):
                self.calls += 1
                return self.ret

            def close(self) -> None:
                pass

        fb = _FakeLid()
        det = RestrictedLidDetector(fb, ["sk", "iw"])
        self.assertEqual(det.candidates, ["sk", "he"])
        self.assertEqual(det.previous, "sk")
        self.assertEqual(det.detect([0.4] * 3000), "sk")
        self.assertEqual(fb.calls, 0)
        fb.ret = "cs"  # unlisted language rejected
        self.assertEqual(det.detect([0.4] * 6000), "sk")
        self.assertEqual(fb.calls, 1)
        fb.ret = "iw"  # normalized to "he"
        self.assertEqual(det.detect([0.4] * 6000), "he")
        self.assertEqual(det.previous, "he")
        self.assertEqual(det.detect([0.4] * 2000), "he")
        self.assertEqual(fb.calls, 2)
        with self.assertRaises(TinyLidUnavailableError):
            RestrictedLidDetector(fb, ["sk", "zz"])

        with tempfile.TemporaryDirectory() as tmp:
            gz_ok = Path(tmp) / "small.gz"
            with _gzip.open(gz_ok, "wb") as f:
                f.write(b"hello" * 100)
            self.assertEqual(len(gunzip_bounded(gz_ok, max_bytes=1024)), 500)
            with self.assertRaises(ValueError):
                gunzip_bounded(gz_ok, max_bytes=100)

        # 6) Readiness checks with 2 & 3 packs before/after tinylid.bin.gz
        r2_no = evaluate_tinyasr_readiness("tinyasr-pl-cs-sk", ["pl", "cs", "sk"], [comp_en], ["sk", "en"], lid_installed=False)
        self.assertTrue(r2_no.requires_lid and not r2_no.is_ready)
        self.assertEqual(r2_no.status_display, "TinyASR · Slovak, English")
        r2_yes = evaluate_tinyasr_readiness("tinyasr-pl-cs-sk", ["pl", "cs", "sk"], [comp_en], ["sk", "en"], lid_installed=True)
        self.assertTrue(r2_yes.is_ready)

        r3_no = evaluate_tinyasr_readiness("tinyasr-pl-cs-sk", ["pl", "cs", "sk"], [comp_en, comp_de], ["sk", "en", "de"], lid_installed=False)
        self.assertTrue(r3_no.requires_lid and not r3_no.is_ready)
        self.assertEqual(r3_no.status_display, "TinyASR · Slovak, English, German")
        r3_yes = evaluate_tinyasr_readiness("tinyasr-pl-cs-sk", ["pl", "cs", "sk"], [comp_en, comp_de], ["sk", "en", "de"], lid_installed=True)
        self.assertTrue(r3_yes.is_ready)

        # 7) Flask endpoints for spoken languages & tinylid lockdown
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(storage=LocalStorage(Path(tmp) / "db.sqlite"))
            client = app.test_client()
            r_set = client.post("/api/stt/spoken-languages", json={"languages": ["sk", "en", "de"]})
            self.assertEqual(r_set.status_code, 200)
            self.assertEqual(r_set.get_json()["spoken_languages"], ["sk", "en", "de"])
            client.post("/api/settings", json={"network_lockdown": True})
            self.assertEqual(client.post("/api/stt/tinylid/download").status_code, 403)


if __name__ == "__main__":
    unittest.main()
