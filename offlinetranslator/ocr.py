"""100% offline OCR for scanned image-only PDFs and image files using local Tesseract."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .lang_detect import detect_language
from .offline_dict import get_offline_dictionary

LANG_TO_TESS: dict[str, str] = {
    "en": "eng",
    "sk": "slk",
    "cs": "ces",
    "de": "deu",
    "fr": "fra",
    "fr-CA": "fra",
    "es": "spa",
    "es-MX": "spa",
    "it": "ita",
    "pl": "pol",
    "hu": "hun",
    "uk": "ukr",
    "ru": "rus",
    "pt": "por",
    "pt-BR": "por",
    "nl": "nld",
    "sv": "swe",
    "no": "nor",
    "da": "dan",
    "fi": "fin",
    "ro": "ron",
    "bg": "bul",
    "hr": "hrv",
    "sr": "srp_latn",
    "sl": "slv",
    "el": "ell",
    "tr": "tur",
    "lt": "lit",
    "lv": "lav",
    "et": "est",
    "ca": "cat",
    "is": "isl",
    "ar": "ara",
    "ar-EG": "ara",
    "he": "heb",
    "fa": "fas",
    "zh": "chi_sim",
    "zh-TW": "chi_tra",
    "ja": "jpn",
    "ko": "kor",
    "vi": "vie",
    "th": "tha",
    "id": "ind",
    "fil": "tgl",
    "hi": "hin",
    "bn": "ben",
    "ur": "urd",
    "ta": "tam",
    "te": "tel",
    "mr": "mar",
    "gu": "guj",
    "kn": "kan",
    "ml": "mal",
    "pa": "pan",
    "sw": "swa",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
MAX_OCR_IMAGE_BYTES = 25 * 1024 * 1024  # 25 MB limit for instant photo OCR input

_NON_LANG_TESS_PACKS = {"osd", "snum", "equ"}
_AUTO_TESS_PRIORITY = (
    "eng", "slk", "ces", "deu", "fra", "spa", "ita", "pol", "por", "nld",
    "hun", "ukr", "rus", "hrv", "slv", "ron", "bul", "ell", "tur",
)


@dataclass(frozen=True)
class OcrImageResult:
    text: str
    detected_lang: str
    confidence: float
    tess_langs: str
    duration_ms: int


def is_valid_image_bytes(raw: bytes) -> bool:
    """Validate common raster image magic headers before invoking local Tesseract."""
    if not raw or len(raw) < 4:
        return False
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return True
    if raw.startswith(b"\xff\xd8\xff"):
        return True
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return True
    if raw.startswith(b"BM"):
        return True
    if raw.startswith((b"II*\x00", b"MM\x00*", b"GIF87a", b"GIF89a")):
        return True
    return False


def _normalize_ocr_text(raw: str) -> str:
    lines = [ln.rstrip() for ln in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    out: list[str] = []
    blank_run = 0
    for ln in lines:
        if ln.strip():
            blank_run = 0
            out.append(ln)
        else:
            blank_run += 1
            if blank_run <= 1 and out:
                out.append("")
    return "\n".join(out).strip()


def to_tess_code(lang_code: str) -> str:
    clean = (lang_code or "").strip()
    if not clean or clean.lower() == "auto":
        return "eng"
    if clean in LANG_TO_TESS:
        return LANG_TO_TESS[clean]
    base = clean.split("-")[0].split("_")[0].lower()
    return LANG_TO_TESS.get(base, "eng")


def find_tesseract() -> str | None:
    return shutil.which("tesseract")


def list_tesseract_langs() -> list[str]:
    tb = find_tesseract()
    if not tb:
        return []
    try:
        proc = subprocess.run([tb, "--list-langs"], capture_output=True, text=True, timeout=5)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return [ln for ln in lines if not ln.lower().startswith("list of available")]
    except Exception:
        return []


def ocr_status() -> dict[str, Any]:
    tb = find_tesseract()
    langs = list_tesseract_langs() if tb else []
    return {
        "available": tb is not None,
        "engine": "Tesseract OCR (100% offline)" if tb else None,
        "pdftoppm_available": shutil.which("pdftoppm") is not None,
        "languages": langs,
    }


def _resolve_installed_tess_langs(lang_hint: str, installed_langs: list[str] | None = None) -> str:
    raw_installed = installed_langs if installed_langs is not None else list_tesseract_langs()
    installed = {code for code in raw_installed if code not in _NON_LANG_TESS_PACKS}
    wanted: list[str] = []
    if lang_hint and lang_hint != "auto":
        code = to_tess_code(lang_hint)
        if code in installed:
            wanted.append(code)
        if "eng" in installed and "eng" not in wanted:
            wanted.append("eng")
    else:
        # In auto mode combine English + up to 3 installed language packs so diacritics survive Pass 1
        for candidate in _AUTO_TESS_PRIORITY:
            if candidate in installed and candidate not in wanted:
                wanted.append(candidate)
                if len(wanted) >= 4:
                    break
        if len(wanted) < 4:
            for candidate in sorted(installed):
                if candidate not in wanted:
                    wanted.append(candidate)
                    if len(wanted) >= 4:
                        break
    if not wanted and installed:
        wanted.append(sorted(installed)[0])
    return "+".join(wanted) if wanted else "eng"


def _run_tesseract_on_bytes(tb: str, image_bytes: bytes, langs: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=".img", delete=False) as tf:
        tf.write(image_bytes)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [tb, str(tmp_path), "stdout", "-l", langs, "--psm", "3"],
            capture_output=True,
            timeout=90,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Offline Tesseract OCR failed: {err or proc.returncode}")
        return _normalize_ocr_text(proc.stdout.decode("utf-8", errors="replace"))
    finally:
        tmp_path.unlink(missing_ok=True)


def ocr_image_bytes(image_bytes: bytes, lang_hint: str = "auto") -> str:
    """Run 100% offline Tesseract OCR on raw image bytes (PNG, JPEG, TIFF, WebP, BMP)."""
    tb = find_tesseract()
    if not tb:
        raise RuntimeError(
            "Scanned PDF/image requires local offline Tesseract OCR. "
            "Install it once: Linux `sudo apt install tesseract-ocr tesseract-ocr-slk`, "
            "macOS `brew install tesseract`, Windows `winget install UB-Mannheim.TesseractOCR`."
        )
    langs = _resolve_installed_tess_langs(lang_hint)
    return _run_tesseract_on_bytes(tb, image_bytes, langs)


def _detect_ocr_language(text: str, target_lang: str) -> tuple[str, float]:
    det = detect_language(text)
    if det.confidence < 0.45:
        od = get_offline_dictionary()
        if od is not None:
            short_lang = od.detect_language_for_short_term(text, target_lang)
            if short_lang:
                return short_lang, 0.9
    return det.code, det.confidence


def ocr_and_detect_image(
    image_bytes: bytes,
    *,
    lang_hint: str = "auto",
    target_lang: str = "sk",
) -> OcrImageResult:
    """Run 100% offline OCR on a photo/image, auto-identify its language, and refine with a 2nd pass if needed."""
    if not image_bytes:
        raise ValueError("Uploaded photo is empty.")
    if len(image_bytes) > MAX_OCR_IMAGE_BYTES:
        raise ValueError("Photo exceeds maximum allowed size (25 MB).")
    if not is_valid_image_bytes(image_bytes):
        raise ValueError("Unsupported image format. Please use PNG, JPEG, WebP, BMP, or TIFF.")

    tb = find_tesseract()
    if not tb:
        raise RuntimeError(
            "Photo OCR requires local offline Tesseract OCR. "
            "Install it once: Linux `sudo apt install tesseract-ocr tesseract-ocr-slk`, "
            "macOS `brew install tesseract`, Windows `winget install UB-Mannheim.TesseractOCR`."
        )

    t0 = time.monotonic()
    installed = list_tesseract_langs()
    installed_set = {c for c in installed if c not in _NON_LANG_TESS_PACKS}
    langs = _resolve_installed_tess_langs(lang_hint, installed_langs=installed)
    text = _run_tesseract_on_bytes(tb, image_bytes, langs)

    if not text:
        duration_ms = max(1, int((time.monotonic() - t0) * 1000))
        return OcrImageResult(text="", detected_lang="en", confidence=0.0, tess_langs=langs, duration_ms=duration_ms)

    det_code, det_conf = _detect_ocr_language(text, target_lang)

    # Two-pass refinement in auto mode: if detected language has an installed tessdata pack
    # that wasn't included in Pass 1, run a focused Pass 2 to recover native diacritics/scripts.
    if (not lang_hint or lang_hint == "auto") and det_conf >= 0.45:
        det_tess = to_tess_code(det_code)
        used_parts = set(langs.split("+"))
        if det_tess in installed_set and det_tess not in used_parts:
            pass2_langs = f"{det_tess}+eng" if ("eng" in installed_set and det_tess != "eng") else det_tess
            try:
                refined = _run_tesseract_on_bytes(tb, image_bytes, pass2_langs)
                if refined:
                    text = refined
                    langs = pass2_langs
                    det_code, det_conf = _detect_ocr_language(text, target_lang)
            except Exception:
                pass

    duration_ms = max(1, int((time.monotonic() - t0) * 1000))
    return OcrImageResult(
        text=text,
        detected_lang=det_code,
        confidence=det_conf,
        tess_langs=langs,
        duration_ms=duration_ms,
    )


def ocr_pdf_page(pdf_bytes: bytes, page_num_1based: int, pypdf_page: Any, lang_hint: str = "auto") -> str:
    """Extract text from a scanned/image-only PDF page 100% offline via pdftoppm or embedded pypdf images + Tesseract."""
    pdftoppm = shutil.which("pdftoppm")
    if pdftoppm and find_tesseract():
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "in.pdf"
            out_prefix = Path(tmpdir) / "page"
            pdf_path.write_bytes(pdf_bytes)
            proc = subprocess.run(
                [pdftoppm, "-png", "-r", "200", "-f", str(page_num_1based), "-l", str(page_num_1based), str(pdf_path), str(out_prefix)],
                capture_output=True,
                timeout=45,
            )
            if proc.returncode == 0:
                imgs = sorted(Path(tmpdir).glob("page*.png"))
                if imgs:
                    return ocr_image_bytes(imgs[0].read_bytes(), lang_hint=lang_hint)

    # Pure-Python fallback (zero poppler dependency): OCR embedded page images extracted directly by pypdf!
    texts: list[str] = []
    try:
        for img in getattr(pypdf_page, "images", []):
            raw = getattr(img, "data", b"")
            if raw and len(raw) > 256:
                txt = ocr_image_bytes(raw, lang_hint=lang_hint)
                if txt:
                    texts.append(txt)
    except RuntimeError:
        raise
    except Exception:
        pass
    return "\n\n".join(texts).strip()
