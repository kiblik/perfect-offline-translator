"""100% offline Speech-to-Text (ASR) manager for Desktop using Sherpa-ONNX (Parakeet-TDT-0.6B-v3 & Whisper)."""

from __future__ import annotations

import ctypes
import gzip
import io
import json
import math
import platform
import shutil
import struct
import tarfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator
from urllib.parse import urlparse

import httpx

from .config import DATA_DIR
from .lang_detect import detect_language

try:
    import sherpa_onnx  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    sherpa_onnx = None  # type: ignore

ASR_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
TINYASR_RELEASE_BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
TINYLID_URL = f"{TINYASR_RELEASE_BASE}/tinylid.bin.gz"
TINYASR_VAD_URL = f"{TINYASR_RELEASE_BASE}/silero_vad.onnx.gz"
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB WAV cap (~13 min @ 16kHz PCM16)

EU_PARAKEET_LANGS = frozenset({
    "sk", "cs", "de", "en", "pl", "es", "es-MX", "fr", "fr-CA", "it",
    "hu", "uk", "ru", "hr", "sl", "nl", "pt", "pt-BR", "ro", "sv",
    "da", "fi", "el", "bg", "lt", "lv", "et",
})


@dataclass(frozen=True)
class SttModelSpec:
    id: str
    title: str
    engine_badge: str
    kind: str  # "nemo_transducer" | "whisper" | "tinyasr"
    archive_name: str
    size_label: str
    size_bytes_estimate: int
    description: str
    covered_languages: tuple[str, ...] | None = None  # None = all 99 Whisper languages
    featured: bool = False
    custom_download_url: str | None = None

    @property
    def download_url(self) -> str:
        return self.custom_download_url or f"{ASR_RELEASE_BASE}/{self.archive_name}"

    def supports(self, lang_code: str) -> bool:
        if self.covered_languages is None:
            return True
        if not lang_code or lang_code == "auto":
            return True
        base = lang_code.split("-")[0].lower()
        return any(c.lower() in (lang_code.lower(), base) for c in self.covered_languages)

    def to_dict(self, installed: bool = False) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "engine_badge": self.engine_badge,
            "kind": self.kind,
            "size_label": self.size_label,
            "description": self.description,
            "featured": self.featured,
            "installed": installed,
            "download_url": self.download_url,
        }


def _tinyasr_spec(
    model_id: str,
    file_name: str,
    title: str,
    size_label: str,
    size_bytes: int,
    langs: tuple[str, ...],
    desc: str,
    featured: bool = False,
) -> SttModelSpec:
    return SttModelSpec(
        id=model_id,
        title=title,
        engine_badge="Telegram TinyASR",
        kind="tinyasr",
        archive_name=file_name,
        size_label=size_label,
        size_bytes_estimate=size_bytes,
        description=desc,
        covered_languages=langs,
        featured=featured,
        custom_download_url=f"{TINYASR_RELEASE_BASE}/{file_name}",
    )


STT_MODEL_CATALOG: tuple[SttModelSpec, ...] = (
    _tinyasr_spec(
        "tinyasr-pl-cs-sk",
        "pl-cs-sk.tzf.gz",
        "⚡ Telegram TinyASR • SK / CZ / PL (30 MB)",
        "30 MB",
        31_800_000,
        ("sk", "cs", "pl"),
        "Ultra-compact 30 MB Apache-2.0 INT4 Zipformer by Telegram (5.6% Slovak / 5.3% Czech WER, automatic punctuation, ~120 MB RAM).",
        featured=True,
    ),
    _tinyasr_spec(
        "tinyasr-en-es-it-pt",
        "en-es-it-pt.tzf.gz",
        "⚡ Telegram TinyASR • EN / ES / IT / PT (31 MB)",
        "31 MB",
        32_200_000,
        ("en", "es", "es-MX", "it", "pt", "pt-BR"),
        "31 MB offline Apache-2.0 ASR pack for English, Spanish, Italian & Portuguese.",
        featured=True,
    ),
    _tinyasr_spec(
        "tinyasr-fr-de",
        "fr-de.tzf.gz",
        "⚡ Telegram TinyASR • DE / FR (31 MB)",
        "31 MB",
        32_300_000,
        ("de", "fr", "fr-CA"),
        "31 MB offline Apache-2.0 ASR pack for German & French.",
        featured=True,
    ),
    _tinyasr_spec(
        "tinyasr-en-ru-uk",
        "en-ru-uk.tzf.gz",
        "⚡ Telegram TinyASR • EN / RU / UK (32 MB)",
        "32 MB",
        33_500_000,
        ("en", "ru", "uk"),
        "32 MB offline Apache-2.0 ASR pack for English, Russian & Ukrainian.",
    ),
    _tinyasr_spec(
        "tinyasr-vi",
        "vi.tzf.gz",
        "⚡ Telegram TinyASR • Vietnamese (35 MB)",
        "35 MB",
        36_800_000,
        ("vi",),
        "35 MB offline Apache-2.0 Vietnamese ASR (6.8% WER).",
    ),
    _tinyasr_spec(
        "tinyasr-hu-fi-et",
        "hu-fi-et.tzf.gz",
        "⚡ Telegram TinyASR • HU / FI / ET (36 MB)",
        "36 MB",
        37_800_000,
        ("hu", "fi", "et"),
        "36 MB offline Apache-2.0 ASR pack for Hungarian, Finnish & Estonian.",
    ),
    _tinyasr_spec(
        "tinyasr-bg-sr-hr-sl",
        "bg-sr-hr-bs-sl-mk.tzf.gz",
        "⚡ Telegram TinyASR • HR / SR / SL / BG (35 MB)",
        "35 MB",
        36_800_000,
        ("bg", "sr", "hr", "sl"),
        "35 MB offline Apache-2.0 ASR pack for Croatian, Serbian, Slovenian & Bulgarian.",
    ),
    _tinyasr_spec(
        "tinyasr-nl-sv-no-da-is",
        "nl-sv-no-da-is-af.tzf.gz",
        "⚡ Telegram TinyASR • NL / SV / NO / DA / IS (37 MB)",
        "37 MB",
        38_300_000,
        ("nl", "sv", "no", "da", "is"),
        "37 MB offline Apache-2.0 ASR pack for Dutch & Nordic languages.",
    ),
    _tinyasr_spec(
        "tinyasr-ar",
        "ar.tzf.gz",
        "⚡ Telegram TinyASR • Arabic (30 MB)",
        "30 MB",
        31_200_000,
        ("ar", "ar-EG"),
        "30 MB offline Arabic ASR (5.0% WER vs Whisper 9.3%).",
    ),
    _tinyasr_spec(
        "tinyasr-zh",
        "zh.tzf.gz",
        "⚡ Telegram TinyASR • Chinese (36 MB)",
        "36 MB",
        37_200_000,
        ("zh", "zh-TW"),
        "36 MB offline Mandarin Chinese ASR.",
    ),
    _tinyasr_spec(
        "tinyasr-ja",
        "ja.tzf.gz",
        "⚡ Telegram TinyASR • Japanese (37 MB)",
        "37 MB",
        38_800_000,
        ("ja",),
        "37 MB offline Japanese ASR.",
    ),
    _tinyasr_spec(
        "tinyasr-ko",
        "ko.tzf.gz",
        "⚡ Telegram TinyASR • Korean (36 MB)",
        "36 MB",
        37_800_000,
        ("ko",),
        "36 MB offline Korean ASR.",
    ),
    SttModelSpec(
        id="parakeet-tdt-0.6b-v3",
        title="NVIDIA Parakeet-TDT 0.6B v3 (Best EU • SK/CZ/DE/EN • 25 langs)",
        engine_badge="Parakeet-TDT 0.6B",
        kind="nemo_transducer",
        archive_name="sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
        size_label="487 MB",
        size_bytes_estimate=487_200_000,
        description="Beats Whisper Large-v3 on European languages (SK, CZ, DE, EN, PL, ES, FR, IT, HU, UK, RU…) with automatic punctuation & 5-10x real-time speed.",
        covered_languages=tuple(sorted(EU_PARAKEET_LANGS)),
        featured=True,
    ),
    SttModelSpec(
        id="whisper-turbo",
        title="OpenAI Whisper Large-v3-Turbo (Global • 99 languages)",
        engine_badge="Whisper Large-v3-Turbo",
        kind="whisper",
        archive_name="sherpa-onnx-whisper-turbo.tar.bz2",
        size_label="564 MB",
        size_bytes_estimate=563_800_000,
        description="Flagship 99-language offline voice recognition covering Japanese, Chinese, Korean, Arabic, Hindi, Turkish, Thai, Vietnamese & all European languages.",
        covered_languages=None,
        featured=True,
    ),
    SttModelSpec(
        id="whisper-base",
        title="OpenAI Whisper Base (Compact • 99 languages)",
        engine_badge="Whisper Base",
        kind="whisper",
        archive_name="sherpa-onnx-whisper-base.tar.bz2",
        size_label="208 MB",
        size_bytes_estimate=207_600_000,
        description="Lightweight 208 MB 99-language voice recognition for lower-spec machines.",
        covered_languages=None,
        featured=False,
    ),
)

STT_MODELS_BY_ID: dict[str, SttModelSpec] = {m.id: m for m in STT_MODEL_CATALOG}


def recommended_stt_model_id(locale_code: str) -> str:
    """Return best offline ASR model ID for the user's environment language (Parakeet EU vs Whisper Turbo 99-lang)."""
    norm = (locale_code or "en").strip().replace("_", "-")
    parakeet = STT_MODELS_BY_ID["parakeet-tdt-0.6b-v3"]
    if not norm or norm.lower() in {"auto", "c", "posix"} or parakeet.supports(norm):
        return "parakeet-tdt-0.6b-v3"
    return "whisper-turbo"


def _find_onnx(directory: Path, keyword: str) -> Path | None:
    matches = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() == ".onnx" and keyword.lower() in p.name.lower()
    )
    for m in matches:
        if "int8" in m.name.lower():
            return m
    return matches[0] if matches else None


def _find_tokens(directory: Path) -> Path | None:
    files = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.name.lower().endswith("tokens.txt")
    )
    for f in files:
        if f.name.lower() == "tokens.txt":
            return f
    return files[0] if files else None


def decode_wav_to_16k_mono_floats(wav_bytes: bytes) -> tuple[list[float], int]:
    """Decode PCM WAV bytes into normalized float32 [-1, 1] mono samples at 16 kHz."""
    if len(wav_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio upload exceeds 25 MB safety limit.")
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

    if sr <= 0 or nframes <= 0:
        return [], 16000
    if sampwidth != 2:
        raise ValueError("Audio must be 16-bit PCM WAV.")

    total_samples = len(raw) // 2
    ints = struct.unpack(f"<{total_samples}h", raw)
    if channels == 1:
        mono = [s / 32768.0 for s in ints]
    else:
        mono = []
        for i in range(0, len(ints) - channels + 1, channels):
            mono.append(sum(ints[i : i + channels]) / (channels * 32768.0))

    if sr == 16000:
        return mono, 16000

    # Lightweight linear resampling to 16 kHz
    target_len = max(1, int(round(len(mono) * 16000.0 / sr)))
    ratio = (len(mono) - 1) / max(1, target_len - 1)
    out: list[float] = []
    for i in range(target_len):
        pos = i * ratio
        idx = int(math.floor(pos))
        frac = pos - idx
        if idx + 1 < len(mono):
            out.append(mono[idx] * (1.0 - frac) + mono[idx + 1] * frac)
        else:
            out.append(mono[-1])
    return out, 16000


def _find_tinyasr_lib() -> Path | None:
    if platform.system().lower() == "linux" and platform.machine().lower() in {"x86_64", "amd64"}:
        cand = Path(__file__).resolve().parent / "lib" / "libtinyasr-linux-x64.so"
        if cand.is_file():
            return cand
    return None


class _TinyAsrNative:
    """Thin ctypes wrapper over compiled Apache-2.0 libtinyasr shared library."""

    def __init__(self, lib_path: Path) -> None:
        lib = ctypes.CDLL(str(lib_path))
        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None
        lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang_count.restype = ctypes.c_uint32
        lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_lang.restype = ctypes.c_char_p
        lib.tinyasr_file_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None
        self.lib = lib

    def load_model(self, model_path: Path, vad_path: Path, threads: int = 4) -> tuple[int, list[str]]:
        err = ctypes.create_string_buffer(512)
        h = self.lib.tinyasr_load_file(str(model_path).encode(), str(vad_path).encode(), err, 512)
        if not h:
            raise RuntimeError(f"TinyASR load failed: {err.value.decode('utf-8', errors='replace')}")
        self.lib.tinyasr_set_threads(h, threads)
        cnt = self.lib.tinyasr_lang_count(h)
        langs = [self.lib.tinyasr_lang(h, i).decode("utf-8", errors="replace") for i in range(cnt)]
        return int(h), langs

    def free_model(self, handle: int) -> None:
        if handle:
            self.lib.tinyasr_free(handle)

    def transcribe(self, handle: int, lang: str, samples: list[float], beam: int = 4) -> str:
        err = ctypes.create_string_buffer(512)
        f = self.lib.tinyasr_file_new(handle, lang.encode(), beam, err, 512)
        if not f:
            raise RuntimeError(f"TinyASR session failed: {err.value.decode('utf-8', errors='replace')}")
        pieces: list[str] = []
        try:
            arr_type = ctypes.c_float * len(samples)
            arr = arr_type(*samples)
            step = 16000
            for off in range(0, len(samples), step):
                chunk_len = min(step, len(samples) - off)
                ptr = ctypes.cast(ctypes.byref(arr, off * ctypes.sizeof(ctypes.c_float)), ctypes.POINTER(ctypes.c_float))
                self.lib.tinyasr_file_push(f, ptr, chunk_len)
                while True:
                    raw = self.lib.tinyasr_file_next(f)
                    if not raw:
                        break
                    pieces.append(raw.decode("utf-8", errors="replace"))
            self.lib.tinyasr_file_finish(f)
            while True:
                raw = self.lib.tinyasr_file_next(f)
                if not raw:
                    break
                pieces.append(raw.decode("utf-8", errors="replace"))
        finally:
            self.lib.tinyasr_file_free(f)

        out: list[str] = []
        for p in pieces:
            try:
                words = json.loads(p)
                for w in words:
                    txt = str(w.get("text", ""))
                    if not txt:
                        continue
                    join = bool(w.get("join", False))
                    if out and not join and not txt.startswith("\n") and not out[-1].endswith("\n"):
                        out.append(" ")
                    out.append(txt)
            except Exception:
                continue
        return "".join(out).strip()


class OfflineSttManager:
    """Manages on-demand offline neural ASR models (Telegram TinyASR + Sherpa-ONNX Parakeet/Whisper)."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = (models_dir or (DATA_DIR / "stt_models")).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._loaded_key: str | None = None
        self._loaded_rec: Any = None
        self._tiny_native: _TinyAsrNative | None = None
        self._tiny_handle: int = 0
        self._tiny_key: str | None = None
        self._tiny_langs: list[str] = []

    @property
    def tinyasr_available(self) -> bool:
        return _find_tinyasr_lib() is not None

    @property
    def sherpa_available(self) -> bool:
        return sherpa_onnx is not None or self.tinyasr_available

    def list_installed_ids(self) -> set[str]:
        installed: set[str] = set()
        if not self.models_dir.is_dir():
            return installed
        for child in self.models_dir.iterdir():
            if not (child.is_dir() and (child / ".ready").is_file()):
                continue
            is_sherpa = _find_tokens(child) is not None and _find_onnx(child, "encoder") is not None
            is_tiny = (child / "model.tzf").is_file() and (child / "model.tzf").stat().st_size > 1_000_000
            if is_sherpa or is_tiny:
                installed.add(child.name)
        return installed

    def list_models_payload(self) -> dict[str, Any]:
        installed = self.list_installed_ids()
        return {
            "sherpa_available": self.sherpa_available,
            "tinyasr_available": self.tinyasr_available,
            "installed_count": len(installed),
            "models": [m.to_dict(installed=(m.id in installed)) for m in STT_MODEL_CATALOG],
        }

    def pick_installed_model(
        self, lang_code: str = "auto", preferred_id: str | None = None
    ) -> SttModelSpec | None:
        installed = self.list_installed_ids()
        avail = [m for m in STT_MODEL_CATALOG if m.id in installed]
        if not avail:
            return None
        if preferred_id:
            for m in avail:
                if m.id == preferred_id and m.supports(lang_code):
                    return m
        if lang_code == "auto" or STT_MODELS_BY_ID["parakeet-tdt-0.6b-v3"].supports(lang_code):
            for m in avail:
                if m.id == "parakeet-tdt-0.6b-v3":
                    return m
        if lang_code and lang_code != "auto":
            for m in avail:
                if m.kind == "tinyasr" and m.supports(lang_code) and self.tinyasr_available:
                    return m
        for target_id in ("whisper-turbo", "whisper-base"):
            for m in avail:
                if m.id == target_id:
                    return m
        return avail[0]

    def delete_model(self, model_id: str) -> bool:
        if model_id not in STT_MODELS_BY_ID:
            raise ValueError(f"Unknown ASR model id: {model_id}")
        with self._lock:
            if self._loaded_key and self._loaded_key.startswith(model_id):
                self._loaded_rec = None
                self._loaded_key = None
        target = (self.models_dir / model_id).resolve()
        if target.parent != self.models_dir.resolve():
            raise ValueError("Invalid ASR model path")
        if target.exists():
            shutil.rmtree(target)
            return True
        return False

    def download_model_stream(self, model_id: str) -> Generator[dict[str, Any], None, None]:
        spec = STT_MODELS_BY_ID.get(model_id)
        if not spec:
            raise ValueError(f"Unknown ASR model id: {model_id}")
        parsed = urlparse(spec.download_url)
        if parsed.scheme != "https":
            raise ValueError("ASR download URL must use HTTPS.")

        if spec.kind == "tinyasr":
            yield from self._download_tinyasr_stream(spec)
            return

        archive_path = self.models_dir / f"{spec.id}.tar.bz2.part"
        staging_dir = self.models_dir / f"{spec.id}.staging"
        target_dir = self.models_dir / spec.id
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

        try:
            yield {"status": f"Downloading {spec.engine_badge} ({spec.size_label})...", "percent": 2}
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                with client.stream("GET", spec.download_url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or spec.size_bytes_estimate)
                    downloaded = 0
                    last_pct = 2
                    with archive_path.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            f.write(chunk)
                            downloaded += len(chunk)
                            pct = min(82, int((downloaded / max(total, 1)) * 80) + 2)
                            if pct >= last_pct + 2:
                                last_pct = pct
                                yield {
                                    "status": f"{spec.engine_badge}: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB",
                                    "percent": pct,
                                }

            yield {"status": f"Extracting {spec.engine_badge}...", "percent": 86}
            staging_dir.mkdir(parents=True, exist_ok=True)
            self._extract_tar_bz2_safely(archive_path, staging_dir)
            archive_path.unlink(missing_ok=True)

            children = list(staging_dir.iterdir())
            content_root = children[0] if len(children) == 1 and children[0].is_dir() else staging_dir
            if _find_tokens(content_root) is None or _find_onnx(content_root, "encoder") is None:
                raise ValueError("Invalid ASR archive: missing encoder .onnx or tokens.txt")

            if target_dir.exists():
                shutil.rmtree(target_dir)
            shutil.move(str(content_root), str(target_dir))
            if staging_dir.exists():
                shutil.rmtree(staging_dir)
            (target_dir / ".ready").write_text("ok\n", encoding="utf-8")
            yield {"status": "completed", "percent": 100, "done": True}
        except Exception:
            archive_path.unlink(missing_ok=True)
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise

    def _download_tinyasr_stream(self, spec: SttModelSpec) -> Generator[dict[str, Any], None, None]:
        vad_path = self.models_dir / "tinyasr_silero_vad.onnx"
        gz_path = self.models_dir / f"{spec.id}.tzf.gz.part"
        target_dir = self.models_dir / spec.id
        try:
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                if not (vad_path.is_file() and vad_path.stat().st_size > 100_000):
                    yield {"status": "Downloading Silero VAD (1.8 MB)...", "percent": 2}
                    vad_gz = self.models_dir / "tinyasr_vad.onnx.gz.part"
                    try:
                        with client.stream("GET", TINYASR_VAD_URL) as r:
                            r.raise_for_status()
                            with vad_gz.open("wb") as f:
                                for chunk in r.iter_bytes(65536):
                                    f.write(chunk)
                        with gzip.open(vad_gz, "rb") as src, vad_path.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                    finally:
                        vad_gz.unlink(missing_ok=True)

                yield {"status": f"Downloading {spec.title}...", "percent": 8}
                with client.stream("GET", spec.download_url) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or spec.size_bytes_estimate)
                    downloaded = 0
                    last_pct = 8
                    with gz_path.open("wb") as f:
                        for chunk in resp.iter_bytes(65536):
                            f.write(chunk)
                            downloaded += len(chunk)
                            pct = min(84, int((downloaded / max(total, 1)) * 76) + 8)
                            if pct >= last_pct + 2:
                                last_pct = pct
                                yield {
                                    "status": f"TinyASR: {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB",
                                    "percent": pct,
                                }

            yield {"status": "Decompressing TinyASR model...", "percent": 88}
            target_dir.mkdir(parents=True, exist_ok=True)
            out_model = target_dir / "model.tzf"
            tmp_model = target_dir / "model.tzf.part"
            try:
                with gzip.open(gz_path, "rb") as src, tmp_model.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                tmp_model.replace(out_model)
            finally:
                tmp_model.unlink(missing_ok=True)
                gz_path.unlink(missing_ok=True)
            (target_dir / ".ready").write_text("tinyasr\n", encoding="utf-8")
            yield {"status": "completed", "percent": 100, "done": True}
        except Exception:
            gz_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _extract_tar_bz2_safely(archive_path: Path, dest_root: Path) -> None:
        canonical_root = dest_root.resolve()
        max_bytes = 1600 * 1024 * 1024
        max_entries = 5_000
        total_written = 0
        count = 0
        with tarfile.open(archive_path, "r:bz2") as tf:
            for member in tf.getmembers():
                count += 1
                if count > max_entries:
                    raise ValueError("ASR archive exceeded entry count limit.")
                if member.issym() or member.islnk():
                    continue
                if ".." in member.name or member.name.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe archive entry path: {member.name}")
                out_path = (dest_root / member.name).resolve()
                if canonical_root not in out_path.parents and out_path != canonical_root:
                    raise ValueError(f"Zip-Slip blocked path: {member.name}")
                if member.isdir():
                    out_path.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, out_path.open("wb") as dst:
                        while True:
                            buf = src.read(65536)
                            if not buf:
                                break
                            total_written += len(buf)
                            if total_written > max_bytes:
                                raise ValueError("ASR archive exceeded safety size limit.")
                            dst.write(buf)

    def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        lang_hint: str = "auto",
        preferred_model_id: str | None = None,
    ) -> dict[str, Any]:
        if not self.sherpa_available:
            raise RuntimeError("NO_LOCAL_STT")
        pack = self.pick_installed_model(lang_hint, preferred_model_id)
        if pack is None:
            raise RuntimeError("NO_STT_MODEL_INSTALLED")

        samples, sr = decode_wav_to_16k_mono_floats(wav_bytes)
        if len(samples) < 1600:
            return {"text": "", "detected_lang": "", "engine": pack.engine_badge, "duration_ms": 0}

        t0 = time.perf_counter()
        if pack.kind == "tinyasr":
            lib_path = _find_tinyasr_lib()
            if lib_path is None:
                raise RuntimeError("TinyASR native library is not built for this OS/arch yet; use Parakeet or Whisper.")
            with self._lock:
                if self._tiny_native is None:
                    self._tiny_native = _TinyAsrNative(lib_path)
                if self._tiny_key != pack.id or not self._tiny_handle:
                    if self._tiny_handle:
                        self._tiny_native.free_model(self._tiny_handle)
                    mdir = self.models_dir / pack.id
                    vad_path = self.models_dir / "tinyasr_silero_vad.onnx"
                    self._tiny_handle, self._tiny_langs = self._tiny_native.load_model(mdir / "model.tzf", vad_path, threads=4)
                    self._tiny_key = pack.id
                base = (lang_hint or "").split("-")[0].lower()
                chosen = next((l for l in self._tiny_langs if l.lower() in {(lang_hint or "").lower(), base}), self._tiny_langs[0] if self._tiny_langs else "en")
                text = self._tiny_native.transcribe(self._tiny_handle, chosen, samples, beam=4)
            det = lang_hint if (lang_hint and lang_hint != "auto") else (detect_language(text).code if len(text) >= 3 else chosen)
            dur_ms = int((time.perf_counter() - t0) * 1000)
            return {"text": text, "detected_lang": det, "engine": pack.engine_badge, "duration_ms": dur_ms}

        if sherpa_onnx is None:
            raise RuntimeError("NO_LOCAL_STT")

        whisper_lang = (
            lang_hint.split("-")[0].lower()
            if pack.kind == "whisper" and lang_hint and lang_hint != "auto"
            else ""
        )
        cache_key = f"{pack.id}:{whisper_lang}" if whisper_lang else pack.id

        with self._lock:
            if self._loaded_key != cache_key or self._loaded_rec is None:
                mdir = self.models_dir / pack.id
                tokens = _find_tokens(mdir)
                if tokens is None:
                    raise RuntimeError(f"Missing tokens.txt in {mdir}")
                if pack.kind == "nemo_transducer":
                    enc = _find_onnx(mdir, "encoder")
                    dec = _find_onnx(mdir, "decoder")
                    join = _find_onnx(mdir, "joiner")
                    if not (enc and dec and join):
                        raise RuntimeError(f"Missing transducer ONNX files in {mdir}")
                    self._loaded_rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                        encoder=str(enc),
                        decoder=str(dec),
                        joiner=str(join),
                        tokens=str(tokens),
                        num_threads=4,
                        sample_rate=16000,
                        feature_dim=80,
                        decoding_method="greedy_search",
                        model_type="nemo_transducer",
                    )
                else:
                    enc = _find_onnx(mdir, "encoder")
                    dec = _find_onnx(mdir, "decoder")
                    if not (enc and dec):
                        raise RuntimeError(f"Missing Whisper ONNX files in {mdir}")
                    self._loaded_rec = sherpa_onnx.OfflineRecognizer.from_whisper(
                        encoder=str(enc),
                        decoder=str(dec),
                        tokens=str(tokens),
                        language=whisper_lang,
                        task="transcribe",
                        num_threads=4,
                    )
                self._loaded_key = cache_key

            stream = self._loaded_rec.create_stream()
            stream.accept_waveform(sr, samples)
            self._loaded_rec.decode_stream(stream)
            text = (stream.result.text or "").strip()
            det = (getattr(stream.result, "lang", "") or "").strip().lower()
            if not det and len(text) >= 3:
                det = detect_language(text).code

        dur_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": text,
            "detected_lang": det,
            "engine": pack.engine_badge,
            "duration_ms": dur_ms,
        }
