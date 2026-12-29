"""100% offline OCR for scanned image-only PDFs and image files using local Tesseract."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DATA_DIR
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
MAX_TESSDATA_BYTES = 40 * 1024 * 1024  # 40 MB safety cap per tessdata file
LOCAL_TESSDATA_DIR = DATA_DIR / "tessdata"
_TESSDATA_MIRRORS = (
    "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/{code}.traineddata",
    "https://github.com/tesseract-ocr/tessdata_fast/raw/main/{code}.traineddata",
)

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


def list_system_tesseract_langs() -> list[str]:
    tb = find_tesseract()
    if not tb:
        return []
    try:
        proc = subprocess.run([tb, "--list-langs"], capture_output=True, text=True, timeout=5)
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        return [ln for ln in lines if not ln.lower().startswith("list of available")]
    except Exception:
        return []


def list_local_tesseract_langs(tessdata_dir: Path | None = None) -> list[str]:
    d = tessdata_dir or LOCAL_TESSDATA_DIR
    if not d.is_dir():
        return []
    out: list[str] = []
    for p in sorted(d.glob("*.traineddata")):
        try:
            if p.is_file() and p.stat().st_size > 100_000:
                out.append(p.stem)
        except OSError:
            continue
    return out


def list_tesseract_langs() -> list[str]:
    combined = set(list_system_tesseract_langs()) | set(list_local_tesseract_langs())
    return sorted(combined)


def ensure_local_tessdata(
    tess_code: str,
    *,
    allow_download: bool = True,
    tessdata_dir: Path | None = None,
) -> Path | None:
    """Ensure a tessdata_fast language file exists locally (auto-downloading once when allowed)."""
    safe = re.sub(r"[^A-Za-z0-9_]", "", (tess_code or "").strip())
    if not safe:
        return None
    d = tessdata_dir or LOCAL_TESSDATA_DIR
    dest = d / f"{safe}.traineddata"
    if dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    if not allow_download:
        return None
    d.mkdir(parents=True, exist_ok=True)
    for tmpl in _TESSDATA_MIRRORS:
        url = tmpl.format(code=safe)
        if not url.startswith("https://"):
            continue
        tmp = d / f"{safe}.traineddata.part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PerfectOfflineTranslator/1.6"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                written = 0
                with tmp.open("wb") as fh:
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        written += len(chunk)
                        if written > MAX_TESSDATA_BYTES:
                            raise ValueError("OCR language pack exceeds safety size limit.")
                        fh.write(chunk)
            if written < 100_000:
                tmp.unlink(missing_ok=True)
                continue
            tmp.replace(dest)
            return dest
        except Exception:
            tmp.unlink(missing_ok=True)
            continue
    return None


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


def _run_tesseract_on_bytes(
    tb: str,
    image_bytes: bytes,
    langs: str,
    *,
    tessdata_dir: Path | None = None,
) -> str:
    with tempfile.NamedTemporaryFile(suffix=".img", delete=False) as tf:
        tf.write(image_bytes)
        tmp_path = Path(tf.name)
    try:
        cmd = [tb, str(tmp_path), "stdout", "-l", langs, "--psm", "3"]
        if tessdata_dir is not None:
            cmd.extend(["--tessdata-dir", str(tessdata_dir)])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=90,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Offline Tesseract OCR failed: {err or proc.returncode}")
        return _normalize_ocr_text(proc.stdout.decode("utf-8", errors="replace"))
    finally:
        tmp_path.unlink(missing_ok=True)


def _select_tessdata_dir_for_langs(
    langs: str,
    *,
    system_langs: set[str],
    allow_download: bool,
) -> tuple[str, Path | None]:
    """Use system tessdata when all requested packs are in system; otherwise run against LOCAL_TESSDATA_DIR."""
    parts = [p for p in langs.split("+") if p]
    if parts and all(p in system_langs for p in parts):
        return "+".join(parts), None
    ready_local: list[str] = []
    for p in parts:
        if ensure_local_tessdata(p, allow_download=allow_download) is not None:
            ready_local.append(p)
    if ready_local:
        return "+".join(ready_local), LOCAL_TESSDATA_DIR
    # Fallback to system packs if local download isn't possible (e.g., Network Lockdown / offline)
    sys_fallback = [p for p in parts if p in system_langs]
    if not sys_fallback and "eng" in system_langs:
        sys_fallback = ["eng"]
    if not sys_fallback and system_langs:
        sys_fallback = [sorted(system_langs)[0]]
    return "+".join(sys_fallback) if sys_fallback else langs, None


def ocr_image_bytes(image_bytes: bytes, lang_hint: str = "auto", *, allow_download: bool = True) -> str:
    """Run 100% offline Tesseract OCR on raw image bytes (PNG, JPEG, TIFF, WebP, BMP)."""
    tb = find_tesseract()
    if not tb:
        raise RuntimeError(
            "Scanned PDF/image requires local offline Tesseract OCR. "
            "Install it once: Linux `sudo apt install tesseract-ocr tesseract-ocr-slk`, "
            "macOS `brew install tesseract`, Windows `winget install UB-Mannheim.TesseractOCR`."
        )
    sys_langs = {c for c in list_system_tesseract_langs() if c not in _NON_LANG_TESS_PACKS}
    if lang_hint and lang_hint != "auto":
        code = to_tess_code(lang_hint)
        if code not in sys_langs:
            ensure_local_tessdata(code, allow_download=allow_download)
    langs = _resolve_installed_tess_langs(lang_hint)
    resolved_langs, tdir = _select_tessdata_dir_for_langs(langs, system_langs=sys_langs, allow_download=allow_download)
    return _run_tesseract_on_bytes(tb, image_bytes, resolved_langs, tessdata_dir=tdir)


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
    allow_download: bool = True,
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
    sys_langs = {c for c in list_system_tesseract_langs() if c not in _NON_LANG_TESS_PACKS}
    if lang_hint and lang_hint != "auto":
        code = to_tess_code(lang_hint)
        if code not in sys_langs:
            ensure_local_tessdata(code, allow_download=allow_download)

    installed = list_tesseract_langs()
    installed_set = {c for c in installed if c not in _NON_LANG_TESS_PACKS}
    langs = _resolve_installed_tess_langs(lang_hint, installed_langs=installed)
    langs, tdir = _select_tessdata_dir_for_langs(langs, system_langs=sys_langs, allow_download=allow_download)
    text = (
        _run_tesseract_on_bytes(tb, image_bytes, langs, tessdata_dir=tdir)
        if tdir is not None
        else _run_tesseract_on_bytes(tb, image_bytes, langs)
    )

    if not text:
        duration_ms = max(1, int((time.monotonic() - t0) * 1000))
        return OcrImageResult(text="", detected_lang="en", confidence=0.0, tess_langs=langs, duration_ms=duration_ms)

    det_code, det_conf = _detect_ocr_language(text, target_lang)

    # Two-pass refinement in auto mode: if detected language needs a pack not included in Pass 1,
    # auto-download it into LOCAL_TESSDATA_DIR (when allowed) or use installed pack to recover native diacritics.
    if (not lang_hint or lang_hint == "auto") and det_conf >= 0.45:
        det_tess = to_tess_code(det_code)
        used_parts = set(langs.split("+"))
        if det_tess not in used_parts:
            have_det = det_tess in installed_set
            if not have_det and allow_download:
                have_det = ensure_local_tessdata(det_tess, allow_download=True) is not None
                if have_det:
                    installed_set.add(det_tess)
            if have_det:
                pass2_raw = f"{det_tess}+eng" if ("eng" in installed_set and det_tess != "eng") else det_tess
                pass2_langs, pass2_dir = _select_tessdata_dir_for_langs(
                    pass2_raw, system_langs=sys_langs, allow_download=allow_download
                )
                try:
                    refined = (
                        _run_tesseract_on_bytes(tb, image_bytes, pass2_langs, tessdata_dir=pass2_dir)
                        if pass2_dir is not None
                        else _run_tesseract_on_bytes(tb, image_bytes, pass2_langs)
                    )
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
