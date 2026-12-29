"""100% offline OCR for scanned image-only PDFs and image files using local Tesseract."""

from __future__ import annotations

import hashlib
import io
import math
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
LOCAL_PPOCRV5_DIR = DATA_DIR / "ppocrv5"
_PPOCRV5_SPECS = (
    (
        "det.onnx",
        "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/ch_PP-OCRv5_mobile_det.onnx",
        "4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae",
    ),
    (
        "latin_rec.onnx",
        "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/latin_PP-OCRv5_rec_mobile_infer.onnx",
        "b20bd37c168a570f583afbc8cd7925603890efbcdc000a59e22c269d160b5f5a",
    ),
    (
        "latin_dict.txt",
        "https://huggingface.co/ogkalu/ppocr-v5-onnx/resolve/main/ppocrv5_latin_dict.txt",
        "3c0a8a79b612653c25f765271714f71281e4e955962c153e272b7b8c1d2b13ff",
    ),
)
_PPOCRV5_LATIN_LANGS = {
    "auto", "en", "sk", "cs", "de", "fr", "fr-CA", "es", "es-MX", "it",
    "pl", "hu", "pt", "pt-BR", "nl", "sv", "no", "da", "fi", "ro",
    "hr", "sr", "sl", "tr", "lt", "lv", "et", "ca", "is", "id",
    "fil", "sw", "vi",
}
_PPOCRV5_SESSIONS: dict[str, Any] = {}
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


def _resolve_installed_tess_langs(
    lang_hint: str,
    installed_langs: list[str] | None = None,
    target_lang: str = "",
) -> str:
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
        # When user's target language is a non-English installed pack (e.g. sk -> slk), put it FIRST
        # before ASCII-only "eng" so Tesseract 5 preserves native diacritics on stylized fonts.
        if target_lang and target_lang != "auto":
            t_code = to_tess_code(target_lang)
            if t_code != "eng" and t_code in installed:
                wanted.append(t_code)
        # In auto mode combine up to 4 installed language packs so diacritics survive Pass 1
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


def _count_alnum(text: str) -> int:
    return sum(1 for ch in text if ch.isalnum())


def _score_ocr_candidate(text: str, mean_conf: float) -> tuple[str, float, int, float, float]:
    cleaned = _normalize_ocr_text(text)
    if not cleaned:
        return "", 0.0, 0, 0.0, 0.0
    alnum = _count_alnum(cleaned)
    non_ws = sum(1 for ch in cleaned if not ch.isspace())
    ratio = (alnum / non_ws) if non_ws else 0.0
    clamped = max(0.0, min(100.0, mean_conf))
    score = (alnum * ((clamped / 100.0) ** 2.2) * (ratio ** 1.5)) if alnum >= 2 else 0.0
    return cleaned, clamped, alnum, ratio, score


def _parse_tsv_scored(tsv_output: str) -> tuple[str, float, int, float, float]:
    lines: dict[tuple[int, int, int], list[tuple[str, float]]] = {}
    for row in tsv_output.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12:
            continue
        word = parts[11].strip()
        if not word:
            continue
        try:
            conf = float(parts[10])
            key = (int(parts[2]), int(parts[3]), int(parts[4]))
        except ValueError:
            continue
        if conf < 0:
            continue
        lines.setdefault(key, []).append((word, conf))

    if not lines:
        return "", 0.0, 0, 0.0, 0.0

    has_real = any(
        any(_count_alnum(w) >= 3 and c >= 60.0 for w, c in ws)
        for ws in lines.values()
    )
    out_lines: list[str] = []
    confs: list[float] = []
    for key in sorted(lines.keys()):
        ws = lines[key]
        if has_real:
            kept = [(w, c) for w, c in ws if c >= 45.0 or (_count_alnum(w) >= 3 and c >= 30.0)]
            if not kept:
                continue
            line_alnum = sum(_count_alnum(w) for w, _ in kept)
            avg_c = sum(c for _, c in kept) / len(kept)
            if line_alnum <= 2 and avg_c < 78.0:
                continue
        else:
            kept = [(w, c) for w, c in ws if c >= 25.0]
            if not kept:
                continue
        out_lines.append(" ".join(w for w, _ in kept))
        confs.extend(c for _, c in kept)

    mean_c = (sum(confs) / len(confs)) if confs else 0.0
    return _score_ocr_candidate("\n".join(out_lines), mean_c)


def _run_single_tesseract_pass(
    tb: str,
    img_path: Path,
    langs: str,
    psm: int,
    *,
    tessdata_dir: Path | None = None,
) -> tuple[str, float, int, float, float]:
    cmd = [
        tb,
        str(img_path),
        "stdout",
        "-l",
        langs,
        "--psm",
        str(psm),
        "-c",
        "user_defined_dpi=300",
        "-c",
        "tessedit_create_tsv=1",
    ]
    if tessdata_dir is not None:
        cmd.extend(["--tessdata-dir", str(tessdata_dir)])
    proc = subprocess.run(cmd, capture_output=True, timeout=90)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Offline Tesseract OCR failed: {err or proc.returncode}")
    tsv_out = proc.stdout.decode("utf-8", errors="replace")
    return _parse_tsv_scored(tsv_out)


def _pillow_prepare_variants(image_bytes: bytes) -> dict[str, Any] | None:
    """Optional Pillow preprocessing: EXIF upright rotation, contrast normalization, & illumination flattening."""
    try:
        from PIL import Image, ImageFilter, ImageOps
    except ImportError:
        return None
    try:
        im = Image.open(io.BytesIO(image_bytes))
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg_white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg_white, rgba).convert("RGB")
        w, h = im.size
        max_dim = max(w, h)
        if 0 < max_dim < 900:
            scale = min(4.0, 1100.0 / max_dim)
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
        elif max_dim > 2048:
            scale = 2048.0 / max_dim
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

        raw_gray = im.convert("L")
        hist = raw_gray.histogram()
        total = max(1, sum(hist))
        mean_lum = sum(i * c for i, c in enumerate(hist)) / total

        # 1%..99% percentile contrast stretch
        lo, hi = 0, 255
        acc = 0
        for i, c in enumerate(hist):
            acc += c
            if acc >= total * 0.01:
                lo = i
                break
        acc = 0
        for i in range(255, -1, -1):
            acc += hist[i]
            if acc >= total * 0.01:
                hi = i
                break
        if hi - lo >= 20:
            scale_c = 255.0 / (hi - lo)
            lut = [0 if i <= lo else (255 if i >= hi else int((i - lo) * scale_c)) for i in range(256)]
            gray = raw_gray.point(lut)
        else:
            gray = raw_gray

        # CamScanner-style local illumination flattening
        gw, gh = gray.size
        ds_w = max(24, min(256, gw // 8))
        ds_h = max(24, min(256, gh // 8))
        small = gray.resize((ds_w, ds_h), Image.Resampling.BILINEAR)
        bg = small.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.BoxBlur(2)).resize((gw, gh), Image.Resampling.BILINEAR)
        gb, bb = gray.tobytes(), bg.tobytes()
        flat_buf = bytearray(gw * gh)
        for i in range(gw * gh):
            bv = bb[i]
            if bv < 24:
                flat_buf[i] = 255
            else:
                v = (gb[i] * 255) // bv
                if v >= 218:
                    flat_buf[i] = 255
                elif v <= 65:
                    flat_buf[i] = 0
                else:
                    flat_buf[i] = ((v - 65) * 255) // (218 - 65)
        flat = Image.frombytes("L", (gw, gh), bytes(flat_buf))
        return {
            "gray": gray,
            "flat": flat,
            "mean_lum": mean_lum,
            "ImageOps": ImageOps,
            "Resampling": Image.Resampling,
        }
    except Exception:
        return None


def _run_tesseract_on_bytes(
    tb: str,
    image_bytes: bytes,
    langs: str,
    *,
    tessdata_dir: Path | None = None,
) -> str:
    variants = _pillow_prepare_variants(image_bytes)
    with tempfile.TemporaryDirectory(prefix="pot_ocr_") as td:
        tmp_dir = Path(td)
        best = ("", 0.0, 0, 0.0, 0.0)

        def _try_path(p: Path, psm: int) -> tuple[str, float, int, float, float]:
            nonlocal best
            cand = _run_single_tesseract_pass(tb, p, langs, psm, tessdata_dir=tessdata_dir)
            if cand[4] > best[4] or (not best[0] and cand[0]):
                best = cand
            return cand

        if variants is not None:
            flat_path = tmp_dir / "flat.png"
            gray_path = tmp_dir / "gray.png"
            variants["flat"].save(flat_path, format="PNG")
            variants["gray"].save(gray_path, format="PNG")

            p1 = _try_path(flat_path, 3)
            strong_doc = p1[2] >= 15 and p1[1] >= 72.0 and p1[3] >= 0.72
            if not strong_doc:
                p2 = _try_path(flat_path, 6)
                strong_card = p2[2] >= 8 and p2[1] >= 74.0 and p2[3] >= 0.78
                if not strong_card:
                    _try_path(flat_path, 11)
                    if best[4] < 12.0 or best[1] < 72.0:
                        _try_path(gray_path, 3)
                        _try_path(gray_path, 6)

            already_strong = best[2] >= 8 and best[1] >= 75.0 and best[3] >= 0.78
            if not already_strong and (variants["mean_lum"] < 125.0 or best[4] < 6.0 or best[2] < 4):
                inv_flat_path = tmp_dir / "inv_flat.png"
                variants["ImageOps"].invert(variants["flat"]).save(inv_flat_path, format="PNG")
                _try_path(inv_flat_path, 6)
                if best[4] < 8.0 or best[2] < 6:
                    inv_gray_path = tmp_dir / "inv_gray.png"
                    variants["ImageOps"].invert(variants["gray"]).save(inv_gray_path, format="PNG")
                    _try_path(inv_gray_path, 6)
                    _try_path(inv_gray_path, 11)

            gw, gh = variants["flat"].size
            if max(gw, gh) > 1300 and best[2] < 4:
                ds_scale = 900.0 / max(gw, gh)
                ds_path = tmp_dir / "down.png"
                variants["flat"].resize(
                    (max(2, int(gw * ds_scale)), max(2, int(gh * ds_scale))),
                    variants["Resampling"].LANCZOS,
                ).save(ds_path, format="PNG")
                _try_path(ds_path, 6)
                if best[2] < 4:
                    _try_path(ds_path, 11)
        else:
            raw_path = tmp_dir / "raw.img"
            raw_path.write_bytes(image_bytes)
            p1 = _try_path(raw_path, 3)
            if not (p1[2] >= 15 and p1[1] >= 72.0 and p1[3] >= 0.72):
                p2 = _try_path(raw_path, 6)
                if not (p2[2] >= 8 and p2[1] >= 74.0 and p2[3] >= 0.78):
                    _try_path(raw_path, 11)

        return best[0]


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


def _supports_ppocrv5_lang(lang_hint: str) -> bool:
    clean = (lang_hint or "").strip()
    if not clean or clean.lower() == "auto":
        return True
    return clean in _PPOCRV5_LATIN_LANGS or clean.split("-")[0].lower() in _PPOCRV5_LATIN_LANGS


def ensure_local_ppocrv5(*, allow_download: bool = True, model_dir: Path | None = None) -> Path | None:
    """Ensure SHA-256 verified Apache-2.0 PP-OCRv5 mobile ONNX models exist locally when optional onnxruntime is present."""
    d = model_dir or LOCAL_PPOCRV5_DIR
    all_present = all((d / fname).is_file() and (d / fname).stat().st_size > 500 for fname, _, _ in _PPOCRV5_SPECS)
    if all_present:
        return d
    if not allow_download:
        return None
    d.mkdir(parents=True, exist_ok=True)
    for fname, url, expected_sha in _PPOCRV5_SPECS:
        dest = d / fname
        if dest.is_file() and dest.stat().st_size > 500:
            continue
        tmp = d / f"{fname}.part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PerfectOfflineTranslator/1.6"})
            h = hashlib.sha256()
            written = 0
            with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as fh:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > MAX_TESSDATA_BYTES:
                        raise ValueError("PP-OCRv5 file exceeds safety size cap.")
                    h.write(chunk)
                    fh.write(chunk)
            if h.hexdigest() != expected_sha:
                tmp.unlink(missing_ok=True)
                return None
            tmp.replace(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            return None
    return d


def _run_ppocrv5_on_bytes(
    image_bytes: bytes,
    *,
    allow_download: bool = True,
    model_dir: Path | None = None,
) -> tuple[str, float] | None:
    """Optional Apache-2.0 PP-OCRv5 neural scene-text OCR when onnxruntime + numpy + Pillow are installed."""
    try:
        import numpy as np
        import onnxruntime as ort
        from PIL import Image, ImageOps
    except ImportError:
        return None

    mdir = ensure_local_ppocrv5(allow_download=allow_download, model_dir=model_dir)
    if mdir is None:
        return None

    cache_key = str(mdir)
    cached = _PPOCRV5_SESSIONS.get(cache_key)
    try:
        if cached is None:
            det_sess = ort.InferenceSession(str(mdir / "det.onnx"), providers=["CPUExecutionProvider"])
            rec_sess = ort.InferenceSession(str(mdir / "latin_rec.onnx"), providers=["CPUExecutionProvider"])
            raw_chars = (
                rec_sess.get_modelmeta().custom_metadata_map.get("character", "").splitlines()
                or (mdir / "latin_dict.txt").read_text(encoding="utf-8").splitlines()
            )
            charset = [""] + [c for c in raw_chars if c] + [" "]
            cached = (det_sess, rec_sess, charset)
            _PPOCRV5_SESSIONS[cache_key] = cached
        det_sess, rec_sess, charset = cached

        im = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes)))
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba).convert("RGB")
        else:
            im = im.convert("RGB")

        orig_w, orig_h = im.size
        max_side = max(orig_w, orig_h)
        target = 640 if max_side < 320 else min(960, max_side)
        scale = target / max_side
        rw = max(32, int(round((orig_w * scale) / 32.0)) * 32)
        rh = max(32, int(round((orig_h * scale) / 32.0)) * 32)
        arr = np.asarray(im.resize((rw, rh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        bgr = arr[:, :, ::-1]
        norm = (bgr - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        prob = det_sess.run(None, {det_sess.get_inputs()[0].name: np.transpose(norm, (2, 0, 1))[None]})[0][0, 0]

        mask = prob > 0.30
        visited = np.zeros_like(mask, dtype=np.uint8)
        boxes: list[tuple[Any, ...]] = []
        H, W = mask.shape
        ys, xs = np.nonzero(mask)
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            stack = [(sy, sx)]
            visited[sy, sx] = 1
            pts_x: list[int] = []
            pts_y: list[int] = []
            psum = 0.0
            while stack:
                cy, cx = stack.pop()
                pts_x.append(cx)
                pts_y.append(cy)
                psum += float(prob[cy, cx])
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = 1
                        stack.append((ny, nx))
            area = len(pts_x)
            if area < 12 or psum / area < 0.50:
                continue
            px = np.array(pts_x, np.float32)
            py = np.array(pts_y, np.float32)
            mx, my = float(px.mean()), float(py.mean())
            dx_a = px - mx
            dy_a = py - my
            angle = 0.5 * math.atan2(2.0 * float((dx_a * dy_a).mean()), float((dx_a * dx_a).mean()) - float((dy_a * dy_a).mean()))
            ca, sa = math.cos(angle), math.sin(angle)
            u = dx_a * ca + dy_a * sa
            v = -dx_a * sa + dy_a * ca
            if (v.max() - v.min()) > (u.max() - u.min()) * 1.3:
                angle += math.pi / 2.0
            while angle > math.pi / 2.0:
                angle -= math.pi
            while angle <= -math.pi / 2.0:
                angle += math.pi
            ca, sa = math.cos(angle), math.sin(angle)
            u = dx_a * ca + dy_a * sa
            v = -dx_a * sa + dy_a * ca
            umin, umax, vmin, vmax = float(u.min()), float(u.max()), float(v.min()), float(v.max())
            bh = max(2.0, vmax - vmin + 1.0)
            u0, u1 = umin - bh * 0.65, umax + bh * 0.65
            v0, v1 = vmin - bh * 0.65, vmax + bh * 0.65
            sx_inv = orig_w / float(rw)
            sy_inv = orig_h / float(rh)
            boxes.append((my * sy_inv, mx * sx_inv, bh * sy_inv, mx, my, angle, u0, u1, v0, v1, sx_inv, sy_inv))
            if len(boxes) >= 300:
                break

        if not boxes:
            return "", 0.0

        boxes.sort(key=lambda b: b[0])
        rows: list[list[tuple[Any, ...]]] = []
        for b in boxes:
            placed = False
            for row in rows:
                avg_y = sum(x[0] for x in row) / len(row)
                avg_h = sum(x[2] for x in row) / len(row)
                if abs(b[0] - avg_y) < avg_h * 0.60:
                    row.append(b)
                    placed = True
                    break
            if not placed:
                rows.append([b])

        orig_arr = np.asarray(im, dtype=np.float32)
        rec_in_name = rec_sess.get_inputs()[0].name
        out_lines: list[str] = []
        confs_all: list[float] = []
        for row in rows:
            row.sort(key=lambda b: b[1])
            row_texts: list[str] = []
            for (_, _, _, mx, my, angle, u0, u1, v0, v1, sx_inv, sy_inv) in row:
                ca, sa = math.cos(angle), math.sin(angle)
                crop_w = max(8, int(round((u1 - u0) * sx_inv)))
                crop_h = max(8, int(round((v1 - v0) * sy_inv)))
                rec_h = 48
                rec_w = max(16, min(2048, int(round(crop_w * (rec_h / float(crop_h))))))
                us = np.linspace(u0, u1, rec_w, dtype=np.float32)[None, :]
                vs = np.linspace(v0, v1, rec_h, dtype=np.float32)[:, None]
                xs_o = np.clip((mx + us * ca - vs * sa) * sx_inv, 0, orig_w - 1.001)
                ys_o = np.clip((my + us * sa + vs * ca) * sy_inv, 0, orig_h - 1.001)
                x0 = xs_o.astype(np.int32)
                y0 = ys_o.astype(np.int32)
                wx = (xs_o - x0)[:, :, None]
                wy = (ys_o - y0)[:, :, None]
                crop = (
                    orig_arr[y0, x0] * (1 - wx) * (1 - wy)
                    + orig_arr[y0, x0 + 1] * wx * (1 - wy)
                    + orig_arr[y0 + 1, x0] * (1 - wx) * wy
                    + orig_arr[y0 + 1, x0 + 1] * wx * wy
                )
                crop_bgr = (crop[:, :, ::-1] / 255.0 - 0.5) / 0.5
                probs = rec_sess.run(None, {rec_in_name: np.transpose(crop_bgr, (2, 0, 1))[None].astype(np.float32)})[0][0]
                idxs = np.argmax(probs, axis=1)
                confs = np.max(probs, axis=1)
                chars: list[str] = []
                cl: list[float] = []
                prev = -1
                for idx, cf in zip(idxs.tolist(), confs.tolist()):
                    if idx != 0 and idx != prev and idx < len(charset):
                        chars.append(charset[idx])
                        cl.append(cf)
                    prev = idx
                txt = "".join(chars).strip()
                mc = float(np.mean(cl)) if cl else 0.0
                if txt and mc >= 0.45:
                    row_texts.append(txt)
                    confs_all.append(mc)
            if row_texts:
                out_lines.append(" ".join(row_texts))

        mean_conf = (sum(confs_all) / len(confs_all)) if confs_all else 0.0
        return "\n".join(out_lines).strip(), mean_conf
    except Exception:
        return None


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

    t0 = time.monotonic()

    # Prefer optional Apache-2.0 PP-OCRv5 neural scene-text OCR when onnxruntime is installed
    neural_hit: tuple[str, float] | None = None
    if _supports_ppocrv5_lang(lang_hint):
        neural_hit = _run_ppocrv5_on_bytes(image_bytes, allow_download=allow_download)
        if neural_hit is not None and neural_hit[0] and _count_alnum(neural_hit[0]) >= 3 and neural_hit[1] >= 0.65:
            det_code, det_conf = _detect_ocr_language(neural_hit[0], target_lang)
            duration_ms = max(1, int((time.monotonic() - t0) * 1000))
            return OcrImageResult(
                text=neural_hit[0],
                detected_lang=det_code if (not lang_hint or lang_hint == "auto") else lang_hint,
                confidence=det_conf if (not lang_hint or lang_hint == "auto") else 1.0,
                tess_langs="PP-OCRv5",
                duration_ms=duration_ms,
            )

    tb = find_tesseract()
    if not tb:
        if neural_hit is not None and neural_hit[0]:
            det_code, det_conf = _detect_ocr_language(neural_hit[0], target_lang)
            duration_ms = max(1, int((time.monotonic() - t0) * 1000))
            return OcrImageResult(
                text=neural_hit[0],
                detected_lang=det_code if (not lang_hint or lang_hint == "auto") else lang_hint,
                confidence=det_conf if (not lang_hint or lang_hint == "auto") else 1.0,
                tess_langs="PP-OCRv5",
                duration_ms=duration_ms,
            )
        raise RuntimeError(
            "Photo OCR requires local offline Tesseract OCR. "
            "Install it once: Linux `sudo apt install tesseract-ocr tesseract-ocr-slk`, "
            "macOS `brew install tesseract`, Windows `winget install UB-Mannheim.TesseractOCR`."
        )

    sys_langs = {c for c in list_system_tesseract_langs() if c not in _NON_LANG_TESS_PACKS}
    if lang_hint and lang_hint != "auto":
        code = to_tess_code(lang_hint)
        if code not in sys_langs:
            ensure_local_tessdata(code, allow_download=allow_download)

    installed = list_tesseract_langs()
    installed_set = {c for c in installed if c not in _NON_LANG_TESS_PACKS}
    langs = _resolve_installed_tess_langs(lang_hint, installed_langs=installed, target_lang=target_lang)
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
