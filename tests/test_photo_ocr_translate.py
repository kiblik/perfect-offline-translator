"""Unit & integration tests for direct Photo Scan / Upload -> 100% Offline OCR -> Auto Language Detection -> Translate."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from offlinetranslator.ocr import (
    MAX_OCR_IMAGE_BYTES,
    OcrImageResult,
    _resolve_installed_tess_langs,
    is_valid_image_bytes,
    ocr_and_detect_image,
)
from offlinetranslator.server import create_app
from offlinetranslator.storage import LocalStorage

ROOT = Path(__file__).resolve().parent.parent

# Minimal valid 1x1 PNG header bytes for validation & mocked OCR tests
_SAMPLE_PNG = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\xe2&\x05"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


class TestPhotoOcrTranslate(unittest.TestCase):
    def test_valid_image_magic_bytes_and_size_guard(self) -> None:
        self.assertTrue(is_valid_image_bytes(_SAMPLE_PNG))
        self.assertTrue(is_valid_image_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF"))
        self.assertTrue(is_valid_image_bytes(b"RIFF\x12\x00\x00\x00WEBP"))
        self.assertTrue(is_valid_image_bytes(b"BM\x00\x00\x00\x00"))
        self.assertFalse(is_valid_image_bytes(b""))
        self.assertFalse(is_valid_image_bytes(b"<html>not an image</html>"))
        self.assertFalse(is_valid_image_bytes(b"MZ\x90\x00executable"))

        with self.assertRaises(ValueError):
            ocr_and_detect_image(b"not an image")
        with self.assertRaises(ValueError):
            ocr_and_detect_image(b"")
        with self.assertRaises(ValueError):
            ocr_and_detect_image(_SAMPLE_PNG + b"\x00" * MAX_OCR_IMAGE_BYTES)

    def test_auto_tess_lang_selection_uses_installed_packs_and_caps_at_4(self) -> None:
        installed = ["osd", "snum", "eng", "slk", "ces", "deu", "fra", "spa", "rus"]
        auto_langs = _resolve_installed_tess_langs("auto", installed_langs=installed)
        parts = auto_langs.split("+")
        self.assertEqual(len(parts), 4)
        self.assertNotIn("osd", parts)
        self.assertNotIn("snum", parts)
        self.assertEqual(parts[0], "eng")
        self.assertIn("slk", parts)

        explicit_de = _resolve_installed_tess_langs("de", installed_langs=installed)
        self.assertEqual(explicit_de, "deu+eng")

        explicit_ru = _resolve_installed_tess_langs("ru", installed_langs=installed)
        self.assertEqual(explicit_ru, "rus+eng")

    def test_ocr_and_detect_image_two_pass_refinement(self) -> None:
        # Installed packs include 'deu', but Pass 1 (capped at 4) picks eng+slk+ces+fra -> misses deu
        installed = ["eng", "slk", "ces", "fra", "deu"]
        calls: list[str] = []

        def _fake_run(tb: str, raw: bytes, langs: str) -> str:
            calls.append(langs)
            if len(calls) == 1:
                return "Guten Tag, bitte nicht rauchen in diesem Gebaude."
            return "Guten Tag, bitte nicht rauchen in diesem Gebäude. Straße!"

        with (
            patch("offlinetranslator.ocr.find_tesseract", return_value="/usr/bin/tesseract"),
            patch("offlinetranslator.ocr.list_system_tesseract_langs", return_value=installed),
            patch("offlinetranslator.ocr.list_tesseract_langs", return_value=installed),
            patch("offlinetranslator.ocr._run_tesseract_on_bytes", side_effect=_fake_run),
        ):
            # Force Pass 1 to omit deu by pretending Priority didn't include deu in top 4
            with patch("offlinetranslator.ocr._AUTO_TESS_PRIORITY", ("eng", "slk", "ces", "fra")):
                res = ocr_and_detect_image(_SAMPLE_PNG, lang_hint="auto", target_lang="sk", allow_download=False)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], "eng+slk+ces+fra")
        self.assertEqual(calls[1], "deu+eng")
        self.assertEqual(res.detected_lang, "de")
        self.assertEqual(res.tess_langs, "deu+eng")
        self.assertIn("Gebäude", res.text)
        self.assertGreaterEqual(res.confidence, 0.5)

    def test_flask_ocr_image_endpoint_end_to_end_and_csp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = LocalStorage(Path(td) / "test.db")
            app = create_app(storage=store)
            client = app.test_client()

            # Missing upload -> 400
            r_missing = client.post("/api/ocr/image")
            self.assertEqual(r_missing.status_code, 400)

            # Invalid image bytes -> 400
            r_bad = client.post(
                "/api/ocr/image",
                data={"file": (io.BytesIO(b"plain text not png"), "bad.png")},
                content_type="multipart/form-data",
            )
            self.assertEqual(r_bad.status_code, 400)

            # Missing local Tesseract -> 503 with helpful instructions
            with patch("offlinetranslator.ocr.find_tesseract", return_value=None):
                r_notess = client.post(
                    "/api/ocr/image",
                    data={"file": (io.BytesIO(_SAMPLE_PNG), "photo.png")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(r_notess.status_code, 503)
                self.assertIn("Tesseract", r_notess.get_json()["error"])

            # Valid photo -> 200 with recognized text & auto-detected Slovak language + blob CSP allowed
            fake_res = OcrImageResult(
                text="Dobrý deň, toto je naskenovaná fotografia v slovenčine.",
                detected_lang="sk",
                confidence=0.97,
                tess_langs="eng+slk",
                duration_ms=145,
            )
            with patch("offlinetranslator.server.ocr_and_detect_image", return_value=fake_res):
                r_ok = client.post(
                    "/api/ocr/image",
                    data={
                        "file": (io.BytesIO(_SAMPLE_PNG), "scan.png"),
                        "source_lang": "auto",
                        "target_lang": "en",
                    },
                    content_type="multipart/form-data",
                )
            self.assertEqual(r_ok.status_code, 200)
            self.assertIn("img-src 'self' data: blob:", r_ok.headers.get("Content-Security-Policy", ""))
            payload = r_ok.get_json()
            self.assertEqual(payload["detected_lang"], "sk")
            self.assertEqual(payload["detected_name_en"], "Slovak")
            self.assertEqual(payload["tess_langs"], "eng+slk")
            self.assertIn("naskenovaná fotografia", payload["text"])

            # Empty OCR result -> 400
            empty_res = OcrImageResult(text="", detected_lang="en", confidence=0.0, tess_langs="eng", duration_ms=50)
            with patch("offlinetranslator.server.ocr_and_detect_image", return_value=empty_res):
                r_empty = client.post(
                    "/api/ocr/image",
                    data={"file": (io.BytesIO(_SAMPLE_PNG), "blank.png")},
                    content_type="multipart/form-data",
                )
                self.assertEqual(r_empty.status_code, 400)

    def test_desktop_and_android_photo_scan_wiring_and_privacy(self) -> None:
        html = (ROOT / "static/index.html").read_text(encoding="utf-8")
        js = (ROOT / "static/app.js").read_text(encoding="utf-8")
        for needle in ("photo-camera-btn", "photo-upload-btn", "source-photo-bar", "camera-modal"):
            self.assertIn(needle, html)
        self.assertIn("/api/ocr/image", js)
        self.assertIn("processPhotoInput", js)

        manifest = (ROOT / "android/app/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
        self.assertIn("androidx.core.content.FileProvider", manifest)
        self.assertIn("android.media.action.IMAGE_CAPTURE", manifest)
        self.assertIn('android:mimeType="image/*"', manifest)
        # Zero CAMERA permission creep: system camera intent handles capture privately
        self.assertNotIn("android.permission.CAMERA", manifest)

        file_paths = (ROOT / "android/app/src/main/res/xml/file_paths.xml").read_text(encoding="utf-8")
        self.assertIn('path="camera_scans/"', file_paths)

        ocr_kt = (
            ROOT / "android/app/src/main/java/app/offlinetranslator/engine/OfflineOcrEngine.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("ExifInterface", ocr_kt)
        self.assertIn("ocrAndDetectImageUri", ocr_kt)
        self.assertIn("ensureBundledTessData", ocr_kt)
        self.assertIn("tessDataMirrorUrls", ocr_kt)

        vm_kt = (
            ROOT / "android/app/src/main/java/app/offlinetranslator/TranslatorViewModel.kt"
        ).read_text(encoding="utf-8")
        self.assertIn("ensureOcrPacksInBackground", vm_kt)

        gradle = (ROOT / "android/app/build.gradle.kts").read_text(encoding="utf-8")
        self.assertIn("ensureBundledOcrTessdata", gradle)
        self.assertIn("eng.traineddata", gradle)
        self.assertIn("slk.traineddata", gradle)

        net_cfg = (ROOT / "android/app/src/main/res/xml/network_security_config.xml").read_text(encoding="utf-8")
        self.assertIn("githubusercontent.com", net_cfg)

    def test_desktop_local_tessdata_respects_lockdown_and_uses_cache(self) -> None:
        from offlinetranslator.ocr import ensure_local_tessdata, list_local_tesseract_langs

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Lockdown (allow_download=False) must never attempt network download
            with patch("urllib.request.urlopen", side_effect=AssertionError("Must not hit network in lockdown")):
                self.assertIsNone(ensure_local_tessdata("slk", allow_download=False, tessdata_dir=tdir))

            # Pre-populated local cache is reused offline without touching network
            cached = tdir / "slk.traineddata"
            cached.write_bytes(b"\x00" * 120_000)
            with patch("urllib.request.urlopen", side_effect=AssertionError("Must use cached file")):
                self.assertEqual(ensure_local_tessdata("slk", allow_download=False, tessdata_dir=tdir), cached)
            self.assertEqual(list_local_tesseract_langs(tdir), ["slk"])


if __name__ == "__main__":
    unittest.main()
