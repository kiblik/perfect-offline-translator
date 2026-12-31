"""100% offline Speech-to-Text (ASR) manager for Desktop using Telegram TinyASR (+ multi-pack routing & TinyLID) and Sherpa-ONNX."""

from __future__ import annotations

import ctypes
import gzip
import hashlib
import io
import json
import logging
import math
import platform
import re
import shutil
import struct
import tarfile
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generator, Protocol
from urllib.parse import urlparse

import httpx

from .config import DATA_DIR, get_language
from .lang_detect import detect_language

logger = logging.getLogger(__name__)

try:
    import sherpa_onnx  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    sherpa_onnx = None  # type: ignore

ASR_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
TINYASR_RELEASE_BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
TINYLID_PINNED_COMMIT = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
TINYLID_FILENAME = "tinylid.bin.gz"
TINYLID_URL = f"https://huggingface.co/TelegramMessenger/TinyASR/resolve/{TINYLID_PINNED_COMMIT}/models/{TINYLID_FILENAME}"
TINYLID_EXACT_BYTES = 3_877_996
TINYLID_SHA256 = "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876"
TINYLID_MAX_DECOMPRESSED_BYTES = 16 * 1024 * 1024  # 16 MB safety cap

TINYASR_VAD_URL = f"{TINYASR_RELEASE_BASE}/silero_vad.onnx.gz"
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB WAV cap (~13 min @ 16kHz PCM16)
MAX_LOADED_PACKS = 4
MIN_LID_SPEECH_SAMPLES = 4_800  # 300 ms @ 16 kHz

_ISO_TOKEN_RE = re.compile(r"^[a-z]{2,3}$")
_NON_LANGUAGE_STEMS = frozenset({"asr", "lid", "vad", "tzf", "bin", "tmp", "bak", "old", "new", "foo", "bar"})

EU_PARAKEET_LANGS = frozenset({
    "sk", "cs", "de", "en", "pl", "es", "es-MX", "fr", "fr-CA", "it",
    "hu", "uk", "ru", "hr", "sl", "nl", "pt", "pt-BR", "ro", "sv",
    "da", "fi", "el", "bg", "lt", "lv", "et",
})


class TinyLidUnavailableError(RuntimeError):
    """Raised (fail-closed) when 2+ TinyASR languages are active and tinylid.bin.gz is missing or corrupt."""

    def __init__(self, message: str, missing_file: bool = False) -> None:
        super().__init__(message)
        self.missing_file = missing_file


def normalize_lang_code(raw: str) -> str:
    """Normalize ISO language codes (lowercase, `_` -> `-`, legacy aliases `iw` -> `he`, `in` -> `id`, etc.)."""
    clean = (raw or "").strip().replace("_", "-").lower()
    if not clean:
        return ""
    parts = clean.split("-")
    base_map = {"iw": "he", "in": "id", "ji": "yi", "fil": "tl"}
    parts[0] = base_map.get(parts[0], parts[0])
    return "-".join(parts)


def base_lang_code(raw: str) -> str:
    return normalize_lang_code(raw).split("-")[0]


def supports_language_code(supported: list[str] | tuple[str, ...] | set[str], candidate: str) -> bool:
    norm_cand = normalize_lang_code(candidate)
    if not norm_cand or norm_cand == "auto":
        return False
    base_cand = base_lang_code(norm_cand)
    for raw in supported:
        norm_sup = normalize_lang_code(raw)
        base_sup = base_lang_code(norm_sup)
        if norm_sup == norm_cand or base_sup == norm_cand or norm_sup == base_cand:
            return True
        if base_cand == base_sup and "-" not in norm_cand:
            return True
    return False


def match_model_language_code(model_langs: list[str], requested: str) -> str | None:
    norm_req = normalize_lang_code(requested)
    if not norm_req or norm_req == "auto":
        return None
    base_req = base_lang_code(norm_req)
    for code in model_langs:
        if normalize_lang_code(code) == norm_req:
            return code
    for code in model_langs:
        if normalize_lang_code(code) == base_req:
            return code
    for code in model_langs:
        if base_lang_code(code) == base_req:
            return code
    if base_req == "no":
        for code in model_langs:
            if base_lang_code(code) == "nb":
                return code
    return None


def parse_pack_filename_langs(filename: str) -> list[str] | None:
    """Parse catalog TinyASR filenames `<lang1>-<lang2>-....tzf.gz` (case-insensitive) without decompressing."""
    base = (filename or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if not base:
        return None
    low = base.lower()
    if not low.endswith(".tzf.gz"):
        return None
    stem = low[: -len(".tzf.gz")]
    if not stem or stem.startswith("-") or stem.endswith("-"):
        return None
    tokens = stem.split("-")
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if not _ISO_TOKEN_RE.match(tok) or tok in _NON_LANGUAGE_STEMS:
            return None
        norm = normalize_lang_code(tok)
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out or None


@dataclass(frozen=True)
class CompanionPack:
    id: str
    filename: str
    langs: tuple[str, ...]


@dataclass(frozen=True)
class PackRoute:
    lang: str
    owner_pack: int  # 0 = active pack, 1.. = selected companions
    pack_id: str


@dataclass(frozen=True)
class PlannedPackRoutes:
    routes: tuple[PackRoute, ...]
    selected_companions: tuple[CompanionPack, ...]

    @property
    def covered_languages(self) -> list[str]:
        return [r.lang for r in self.routes]


def plan_pack_routes(
    active_langs: list[str] | tuple[str, ...],
    companions: list[CompanionPack] | tuple[CompanionPack, ...],
    allowed: list[str] | tuple[str, ...],
    hint: str | None = None,
    max_packs: int = MAX_LOADED_PACKS,
    active_id: str = "active",
) -> PlannedPackRoutes:
    """Pure, deterministic multi-pack routing planner (bounded by `max_packs = 4`)."""
    norm_active = list(dict.fromkeys(normalize_lang_code(l) for l in active_langs if normalize_lang_code(l)))
    norm_allowed = list(
        dict.fromkeys(
            normalize_lang_code(l)
            for l in allowed
            if normalize_lang_code(l) and normalize_lang_code(l) != "auto"
        )
    )
    norm_hint = normalize_lang_code(hint or "")
    if norm_hint == "auto":
        norm_hint = ""

    # Single-language hint or single-language allowed list: NEVER load companion packs.
    if len(norm_allowed) < 2:
        single = norm_allowed[0] if norm_allowed else norm_hint
        if single:
            if supports_language_code(norm_active, single):
                return PlannedPackRoutes(routes=(PackRoute(single, 0, active_id),), selected_companions=())
            return PlannedPackRoutes(routes=(), selected_companions=())
        return PlannedPackRoutes(
            routes=tuple(PackRoute(l, 0, active_id) for l in norm_active),
            selected_companions=(),
        )

    capped_max = max(1, max_packs)
    owner_by_lang: dict[str, tuple[int, str]] = {}

    # 1) Active pack ALWAYS owns every language in `allowed` that it supports
    for lang in norm_allowed:
        if supports_language_code(norm_active, lang):
            owner_by_lang[lang] = (0, active_id)

    remaining = sorted(
        [c for c in companions if c.langs],
        key=lambda c: (c.filename.lower(), c.filename, c.id),
    )
    selected: list[CompanionPack] = []
    allowed_pos = {lang: idx for idx, lang in enumerate(norm_allowed)}

    # 2) Greedily select companion covering the most currently uncovered languages
    while 1 + len(selected) < capped_max:
        uncovered = [l for l in norm_allowed if l not in owner_by_lang]
        if not uncovered or not remaining:
            break

        best_idx = -1
        best_count = 0
        best_earliest = 10**9
        for i, comp in enumerate(remaining):
            cov = [u for u in uncovered if supports_language_code(comp.langs, u)]
            if not cov:
                continue
            count = len(cov)
            earliest = min(allowed_pos[u] for u in cov)
            if count > best_count or (count == best_count and earliest < best_earliest):
                best_idx = i
                best_count = count
                best_earliest = earliest

        if best_idx < 0:
            break
        chosen = remaining.pop(best_idx)
        selected.append(chosen)
        pack_idx = len(selected)
        for u in uncovered:
            if supports_language_code(chosen.langs, u):
                owner_by_lang[u] = (pack_idx, chosen.id)

    # 3) Return routes strictly in user's `allowed` order so routes[0] is primary short-clip fallback
    routes = tuple(
        PackRoute(lang=lang, owner_pack=owner_by_lang[lang][0], pack_id=owner_by_lang[lang][1])
        for lang in norm_allowed
        if lang in owner_by_lang
    )
    return PlannedPackRoutes(routes=routes, selected_companions=tuple(selected))


@dataclass(frozen=True)
class TinyAsrReadiness:
    active_pack_id: str
    routes: tuple[PackRoute, ...]
    selected_companions: tuple[CompanionPack, ...]
    covered_languages: tuple[str, ...]
    uncovered_languages: tuple[str, ...]
    requires_lid: bool
    lid_installed: bool
    is_ready: bool
    status_display: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_pack_id": self.active_pack_id,
            "covered_languages": list(self.covered_languages),
            "uncovered_languages": list(self.uncovered_languages),
            "companion_ids": [c.id for c in self.selected_companions],
            "requires_lid": self.requires_lid,
            "lid_installed": self.lid_installed,
            "is_ready": self.is_ready,
            "status_display": self.status_display,
        }


def evaluate_tinyasr_readiness(
    active_pack_id: str,
    active_langs: list[str] | tuple[str, ...],
    installed_companions: list[CompanionPack] | tuple[CompanionPack, ...],
    allowed_languages: list[str] | tuple[str, ...],
    hint: str | None = None,
    lid_installed: bool = False,
    max_packs: int = MAX_LOADED_PACKS,
) -> TinyAsrReadiness:
    planned = plan_pack_routes(
        active_langs=active_langs,
        companions=installed_companions,
        allowed=allowed_languages,
        hint=hint,
        max_packs=max_packs,
        active_id=active_pack_id,
    )
    covered = tuple(planned.covered_languages)
    norm_allowed = list(
        dict.fromkeys(
            normalize_lang_code(l)
            for l in allowed_languages
            if normalize_lang_code(l) and normalize_lang_code(l) != "auto"
        )
    )
    uncovered = tuple(l for l in norm_allowed if l not in covered) if len(norm_allowed) >= 2 else ()
    requires_lid = len(covered) >= 2
    is_ready = bool(covered) and (not requires_lid or lid_installed)
    names = [get_language(c).name_en for c in covered]
    display = f"TinyASR · {', '.join(names)}" if names else "TinyASR"
    return TinyAsrReadiness(
        active_pack_id=active_pack_id,
        routes=planned.routes,
        selected_companions=planned.selected_companions,
        covered_languages=covered,
        uncovered_languages=uncovered,
        requires_lid=requires_lid,
        lid_installed=lid_installed,
        is_ready=is_ready,
        status_display=display,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_tinylid_file(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.stat().st_size != TINYLID_EXACT_BYTES:
        return False
    return sha256_file(path).lower() == TINYLID_SHA256


def gunzip_bounded(path: Path, max_bytes: int = TINYLID_MAX_DECOMPRESSED_BYTES) -> bytes:
    """Decompress a `.gz` file with a strict upper bound on output bytes (e.g. 16 MB)."""
    chunks: list[bytes] = []
    total = 0
    with gzip.open(path, "rb") as gz:
        while True:
            block = gz.read(32768)
            if not block:
                break
            total += len(block)
            if total > max_bytes:
                raise ValueError(f"Decompressed file exceeded safety limit ({max_bytes} bytes).")
            chunks.append(block)
    out = b"".join(chunks)
    if not out:
        raise ValueError("Decompressed file is empty.")
    return out


def trim_silence(samples: list[float], threshold: float = 0.008) -> list[float]:
    if not samples:
        return []
    start = 0
    n = len(samples)
    while start < n and abs(samples[start]) < threshold:
        start += 1
    if start >= n:
        return []
    end = n - 1
    while end > start and abs(samples[end]) < threshold:
        end -= 1
    return samples[start : end + 1]


class LidBackendProtocol(Protocol):
    def languages(self) -> list[str]: ...
    def detect(self, samples: list[float], candidates: list[str], min_speech_samples: int) -> str | None: ...
    def close(self) -> None: ...


class RestrictedLidDetector:
    """Wraps a `tinylid` backend with candidate verification, short-clip fallback (`previous`), and fail-closed checks."""

    def __init__(
        self,
        backend: LidBackendProtocol,
        candidates: list[str],
        min_speech_samples: int = MIN_LID_SPEECH_SAMPLES,
    ) -> None:
        clean = list(
            dict.fromkeys(
                normalize_lang_code(c)
                for c in candidates
                if normalize_lang_code(c) and normalize_lang_code(c) != "auto"
            )
        )
        if len(clean) < 2:
            raise ValueError("RestrictedLidDetector requires at least 2 candidate languages.")
        supported = [normalize_lang_code(l) for l in backend.languages()]
        if not supported:
            raise TinyLidUnavailableError("TinyLID returned no supported languages (corrupt detector).")
        unsupported = [c for c in clean if not supports_language_code(supported, c)]
        if unsupported:
            raise TinyLidUnavailableError(
                f"TinyLID detector does not support candidate language(s): {', '.join(unsupported)}"
            )
        self._backend = backend
        self.candidates = clean
        self.previous = clean[0]
        self.min_speech_samples = min_speech_samples

    def detect(self, samples: list[float]) -> str:
        trimmed = trim_silence(samples)
        if len(trimmed) < self.min_speech_samples:
            return self.previous
        raw = self._backend.detect(trimmed, self.candidates, self.min_speech_samples)
        if not raw:
            return self.previous
        norm = normalize_lang_code(raw)
        for cand in self.candidates:
            if cand == norm or base_lang_code(cand) == base_lang_code(norm):
                self.previous = cand
                return cand
        return self.previous

    def close(self) -> None:
        self._backend.close()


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
        return supports_language_code(self.covered_languages, lang_code)

    def to_dict(self, installed: bool = False) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "engine_badge": self.engine_badge,
            "kind": self.kind,
            "archive_name": self.archive_name,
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
    """Thin ctypes wrapper over compiled Apache-2.0 libtinyasr (+ tinylid) shared library."""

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
        lib.tinyasr_file_set_context.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float,
        ]
        lib.tinyasr_file_set_context.restype = None
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None

        # TinyLID C API
        lib.tinylid_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.tinylid_load.restype = ctypes.c_void_p
        lib.tinylid_free.argtypes = [ctypes.c_void_p]
        lib.tinylid_free.restype = None
        lib.tinylid_num_languages.argtypes = [ctypes.c_void_p]
        lib.tinylid_num_languages.restype = ctypes.c_uint32
        lib.tinylid_language.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinylid_language.restype = ctypes.c_char_p
        lib.tinylid_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinylid_set_threads.restype = None
        lib.tinylid_set_vad.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinylid_set_vad.restype = ctypes.c_int32
        lib.tinylid_speech.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t, ctypes.POINTER(ctypes.c_float),
        ]
        lib.tinylid_speech.restype = ctypes.c_int64
        lib.tinylid_detect.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.tinylid_detect.restype = ctypes.c_int32
        self.lib = lib

    def load_model(self, model_path: Path, vad_path: Path, threads: int = 4) -> tuple[int, list[str]]:
        err = ctypes.create_string_buffer(512)
        h = self.lib.tinyasr_load_file(str(model_path).encode(), str(vad_path).encode(), err, 512)
        if not h:
            raise RuntimeError(f"TinyASR load failed: {err.value.decode('utf-8', errors='replace')}")
        self.lib.tinyasr_set_threads(h, max(1, threads))
        cnt = self.lib.tinyasr_lang_count(h)
        langs = [self.lib.tinyasr_lang(h, i).decode("utf-8", errors="replace") for i in range(cnt)]
        return int(h), langs

    def free_model(self, handle: int) -> None:
        if handle:
            self.lib.tinyasr_free(handle)

    def transcribe(
        self, handle: int, lang: str, samples: list[float], beam: int = 4, vocabulary: str = ""
    ) -> str:
        err = ctypes.create_string_buffer(512)
        f = self.lib.tinyasr_file_new(handle, lang.encode(), beam, err, 512)
        if not f:
            raise RuntimeError(f"TinyASR session failed: {err.value.decode('utf-8', errors='replace')}")
        pieces: list[str] = []
        try:
            if vocabulary and vocabulary.strip():
                self.lib.tinyasr_file_set_context(f, vocabulary.strip().encode(), None, None, 0.0)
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

    def load_lid_backend(self, lid_gz_path: Path, vad_path: Path | None, threads: int = 2) -> "_NativeLidBackend":
        raw_bytes = gunzip_bounded(lid_gz_path, max_bytes=TINYLID_MAX_DECOMPRESSED_BYTES)
        h = self.lib.tinylid_load(raw_bytes, len(raw_bytes))
        if not h:
            raise TinyLidUnavailableError("tinylid_load failed (corrupt tinylid.bin.gz).")
        if vad_path is not None and vad_path.is_file():
            vad_bytes = vad_path.read_bytes()
            self.lib.tinylid_set_vad(h, vad_bytes, len(vad_bytes))
        self.lib.tinylid_set_threads(h, max(1, threads))
        return _NativeLidBackend(self.lib, int(h))


class _NativeLidBackend:
    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = handle
        cnt = lib.tinylid_num_languages(handle)
        self._langs = [
            lib.tinylid_language(handle, i).decode("utf-8", errors="replace")
            for i in range(cnt)
        ]

    def languages(self) -> list[str]:
        return list(self._langs)

    def detect(self, samples: list[float], candidates: list[str], min_speech_samples: int) -> str | None:
        if not self._handle or not samples or not candidates:
            return None
        if len(samples) < min_speech_samples:
            return None
        arr_type = ctypes.c_float * len(samples)
        arr = arr_type(*samples)
        # Check VAD-trimmed speech duration when VAD is loaded
        out_speech = arr_type()
        speech_n = self._lib.tinylid_speech(self._handle, arr, len(samples), out_speech)
        if speech_n >= 0 and speech_n < min_speech_samples:
            return None
        lang_buf = ctypes.create_string_buffer(64)
        prob = ctypes.c_float(0.0)
        cands_bytes = ",".join(candidates).encode("utf-8")
        rc = self._lib.tinylid_detect(self._handle, arr, len(samples), cands_bytes, lang_buf, 64, ctypes.byref(prob))
        if rc != 1:
            return None
        val = lang_buf.value.decode("utf-8", errors="replace").strip()
        return val or None

    def close(self) -> None:
        if self._handle:
            self._lib.tinylid_free(self._handle)
            self._handle = 0


@dataclass
class _LoadedTinyPack:
    id: str
    handle: int
    langs: list[str]


class OfflineSttManager:
    """Manages on-demand offline neural ASR models (Telegram TinyASR multi-pack + TinyLID + Sherpa-ONNX)."""

    def __init__(self, models_dir: Path | None = None, aux_dir: Path | None = None) -> None:
        self.models_dir = (models_dir or (DATA_DIR / "stt_models")).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        # Separate auxiliary directory so tinylid.bin.gz is never selectable as a speech model
        self.aux_dir = (aux_dir or (self.models_dir.parent / "stt_aux")).resolve()
        self.aux_dir.mkdir(parents=True, exist_ok=True)
        self.tinylid_path = self.aux_dir / TINYLID_FILENAME
        self._spoken_langs_file = self.aux_dir / "spoken_languages.json"

        self._lock = threading.Lock()
        self._loaded_key: str | None = None
        self._loaded_rec: Any = None
        self._tiny_native: _TinyAsrNative | None = None
        self._tiny_sig: str | None = None
        self._tiny_packs: list[_LoadedTinyPack] = []
        self._tiny_routes: list[PackRoute] = []
        self._tiny_lid: RestrictedLidDetector | None = None

    @property
    def tinyasr_available(self) -> bool:
        return _find_tinyasr_lib() is not None

    @property
    def sherpa_available(self) -> bool:
        return sherpa_onnx is not None or self.tinyasr_available

    def is_tinylid_installed(self) -> bool:
        return self.tinylid_path.is_file() and self.tinylid_path.stat().st_size == TINYLID_EXACT_BYTES

    def get_spoken_languages(self) -> list[str]:
        if self._spoken_langs_file.is_file():
            try:
                data = json.loads(self._spoken_langs_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    cleaned = list(
                        dict.fromkeys(
                            normalize_lang_code(str(x))
                            for x in data
                            if normalize_lang_code(str(x)) and normalize_lang_code(str(x)) != "auto"
                        )
                    )[:8]
                    if len(cleaned) >= 2:
                        return cleaned
            except Exception:
                pass
        return ["sk", "en"]

    def set_spoken_languages(self, languages: list[str]) -> list[str]:
        cleaned = list(
            dict.fromkeys(
                normalize_lang_code(str(x))
                for x in languages
                if normalize_lang_code(str(x)) and normalize_lang_code(str(x)) != "auto"
            )
        )[:8]
        if len(cleaned) < 2:
            raise ValueError("Please select between 2 and 8 spoken languages.")
        self._spoken_langs_file.write_text(json.dumps(cleaned), encoding="utf-8")
        with self._lock:
            self._unload_tiny_locked()
        return cleaned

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

    def discover_tinyasr_companions(self, active_pack_id: str | None = None) -> list[CompanionPack]:
        installed = self.list_installed_ids()
        seen_names: set[str] = set()
        out: list[CompanionPack] = []
        for spec in STT_MODEL_CATALOG:
            if spec.kind != "tinyasr" or spec.id == active_pack_id or spec.id not in installed:
                continue
            langs = parse_pack_filename_langs(spec.archive_name) or list(spec.covered_languages or ())
            if langs:
                out.append(CompanionPack(id=spec.id, filename=spec.archive_name, langs=tuple(langs)))
                seen_names.add(spec.archive_name.lower())
        if self.models_dir.is_dir():
            for p in self.models_dir.iterdir():
                if not p.is_file() or p.name.lower() in seen_names or p.name == active_pack_id:
                    continue
                parsed = parse_pack_filename_langs(p.name)
                if parsed:
                    out.append(CompanionPack(id=p.name, filename=p.name, langs=tuple(parsed)))
                    seen_names.add(p.name.lower())
        out.sort(key=lambda c: (c.filename.lower(), c.filename, c.id))
        return out

    def evaluate_readiness(
        self,
        active_pack_id: str | None = None,
        allowed_languages: list[str] | None = None,
        hint: str | None = None,
    ) -> TinyAsrReadiness | None:
        installed = self.list_installed_ids()
        spec = STT_MODELS_BY_ID.get(active_pack_id or "")
        if spec is None or spec.kind != "tinyasr" or spec.id not in installed:
            spec = next((m for m in STT_MODEL_CATALOG if m.kind == "tinyasr" and m.id in installed), None)
        if spec is None:
            return None
        active_langs = parse_pack_filename_langs(spec.archive_name) or list(spec.covered_languages or ())
        comps = self.discover_tinyasr_companions(active_pack_id=spec.id)
        allowed = allowed_languages if allowed_languages is not None else self.get_spoken_languages()
        return evaluate_tinyasr_readiness(
            active_pack_id=spec.id,
            active_langs=active_langs,
            installed_companions=comps,
            allowed_languages=allowed,
            hint=hint,
            lid_installed=self.is_tinylid_installed(),
        )

    def list_models_payload(self) -> dict[str, Any]:
        installed = self.list_installed_ids()
        readiness = self.evaluate_readiness()
        return {
            "sherpa_available": self.sherpa_available,
            "tinyasr_available": self.tinyasr_available,
            "installed_count": len(installed),
            "tinylid_installed": self.is_tinylid_installed(),
            "spoken_languages": self.get_spoken_languages(),
            "tinyasr_readiness": readiness.to_dict() if readiness else None,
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
                if m.id == preferred_id and (m.kind == "tinyasr" or m.supports(lang_code)):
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
            if any(p.id == model_id for p in self._tiny_packs):
                self._unload_tiny_locked()
        target = (self.models_dir / model_id).resolve()
        if target.parent != self.models_dir.resolve():
            raise ValueError("Invalid ASR model path")
        if target.exists():
            shutil.rmtree(target)
            return True
        return False

    def download_tinylid_stream(self) -> Generator[dict[str, Any], None, None]:
        """Download pinned Apache-2.0 `tinylid.bin.gz` (~3.9 MB) into auxiliary `stt_aux/` with exact size & SHA-256 verification."""
        self.aux_dir.mkdir(parents=True, exist_ok=True)
        if verify_tinylid_file(self.tinylid_path):
            yield {"status": "TinyLID already installed and verified.", "percent": 100, "done": True}
            return
        part = self.aux_dir / f"{TINYLID_FILENAME}.part"
        try:
            yield {"status": "Downloading TinyLID language detector (3.9 MB)...", "percent": 5}
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                with client.stream("GET", TINYLID_URL) as resp:
                    resp.raise_for_status()
                    total = int(resp.headers.get("content-length") or TINYLID_EXACT_BYTES)
                    done = 0
                    last_pct = 5
                    with part.open("wb") as f:
                        for chunk in resp.iter_bytes(65536):
                            f.write(chunk)
                            done += len(chunk)
                            pct = min(90, int((done / max(total, 1)) * 85) + 5)
                            if pct >= last_pct + 5:
                                last_pct = pct
                                yield {"status": f"TinyLID: {done / 1e6:.1f} / {total / 1e6:.1f} MB", "percent": pct}
            yield {"status": "Verifying TinyLID SHA-256...", "percent": 94}
            if part.stat().st_size != TINYLID_EXACT_BYTES:
                raise ValueError(f"TinyLID size mismatch: expected {TINYLID_EXACT_BYTES}, got {part.stat().st_size}")
            if sha256_file(part).lower() != TINYLID_SHA256:
                raise ValueError("TinyLID SHA-256 verification failed.")
            part.replace(self.tinylid_path)
            with self._lock:
                self._unload_tiny_locked()
            yield {"status": "TinyLID ready (100% offline)", "percent": 100, "done": True}
        except Exception:
            part.unlink(missing_ok=True)
            raise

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
            with self._lock:
                self._unload_tiny_locked()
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

    def _unload_tiny_locked(self) -> None:
        if self._tiny_native is not None:
            for p in self._tiny_packs:
                if p.handle:
                    self._tiny_native.free_model(p.handle)
        self._tiny_packs.clear()
        self._tiny_routes.clear()
        self._tiny_sig = None
        if self._tiny_lid is not None:
            try:
                self._tiny_lid.close()
            except Exception:
                pass
            self._tiny_lid = None

    def _resolve_tinyasr_model_path(self, pack_id: str) -> Path | None:
        cat_file = self.models_dir / pack_id / "model.tzf"
        if cat_file.is_file() and cat_file.stat().st_size > 1_000_000:
            return cat_file
        gz_file = self.models_dir / pack_id
        if gz_file.is_file() and gz_file.name.lower().endswith(".tzf.gz"):
            cache_dir = self.aux_dir / "unpacked_packs"
            cache_dir.mkdir(parents=True, exist_ok=True)
            out_tzf = cache_dir / f"{gz_file.name[:-3]}"
            if not (out_tzf.is_file() and out_tzf.stat().st_size > 1_000_000 and out_tzf.stat().st_mtime >= gz_file.stat().st_mtime):
                raw = gunzip_bounded(gz_file, max_bytes=120 * 1024 * 1024)
                out_tzf.write_bytes(raw)
            return out_tzf
        return None

    def _ensure_tinyasr_multipack_locked(
        self,
        pack: SttModelSpec,
        allowed_languages: list[str],
        lang_hint: str,
        threads: int = 4,
    ) -> None:
        lib_path = _find_tinyasr_lib()
        if lib_path is None:
            raise RuntimeError("TinyASR native library is not built for this OS/arch yet; use Parakeet or Whisper.")
        if self._tiny_native is None:
            self._tiny_native = _TinyAsrNative(lib_path)

        norm_allowed = list(
            dict.fromkeys(
                normalize_lang_code(l)
                for l in allowed_languages
                if normalize_lang_code(l) and normalize_lang_code(l) != "auto"
            )
        )
        norm_hint = normalize_lang_code(lang_hint)
        if norm_hint == "auto":
            norm_hint = ""
        companions = self.discover_tinyasr_companions(active_pack_id=pack.id)
        sig = f"{pack.id}|{','.join(norm_allowed)}|{norm_hint}|{','.join(c.id for c in companions)}|{self.is_tinylid_installed()}"
        if self._tiny_sig == sig and self._tiny_packs:
            return
        self._unload_tiny_locked()

        vad_path = self.models_dir / "tinyasr_silero_vad.onnx"
        active_path = self._resolve_tinyasr_model_path(pack.id)
        if active_path is None:
            raise RuntimeError(f"Missing model.tzf for {pack.id}.")
        active_handle, active_langs = self._tiny_native.load_model(active_path, vad_path, threads=threads)
        self._tiny_packs.append(_LoadedTinyPack(id=pack.id, handle=active_handle, langs=active_langs))

        planned = plan_pack_routes(
            active_langs=active_langs,
            companions=companions,
            allowed=norm_allowed,
            hint=norm_hint or None,
            max_packs=MAX_LOADED_PACKS,
            active_id=pack.id,
        )

        pack_idx_by_id: dict[str, int] = {pack.id: 0}
        for comp in planned.selected_companions:
            try:
                comp_path = self._resolve_tinyasr_model_path(comp.id)
                if comp_path is None:
                    logger.warning("Skipping companion TinyASR %s: model file missing", comp.id)
                    continue
                ch, clangs = self._tiny_native.load_model(comp_path, vad_path, threads=threads)
                if not clangs:
                    self._tiny_native.free_model(ch)
                    logger.warning("Skipping companion TinyASR %s: empty recognizer.langs()", comp.id)
                    continue
                idx = len(self._tiny_packs)
                self._tiny_packs.append(_LoadedTinyPack(id=comp.id, handle=ch, langs=clangs))
                pack_idx_by_id[comp.id] = idx
            except Exception as exc:
                logger.warning("Skipping damaged companion TinyASR %s: %s", comp.id, exc)

        verified: list[PackRoute] = []
        for route in planned.routes:
            idx = pack_idx_by_id.get(route.pack_id)
            if idx is None:
                continue
            loaded = self._tiny_packs[idx]
            if match_model_language_code(loaded.langs, route.lang) is not None:
                verified.append(PackRoute(lang=route.lang, owner_pack=idx, pack_id=route.pack_id))
            else:
                logger.warning("Companion %s authoritative langs %s missing routed lang %s", route.pack_id, loaded.langs, route.lang)
        if not verified and active_langs:
            fb = norm_hint if (norm_hint and match_model_language_code(active_langs, norm_hint)) else normalize_lang_code(active_langs[0])
            verified.append(PackRoute(lang=fb, owner_pack=0, pack_id=pack.id))

        self._tiny_routes = verified
        chosen = [r.lang for r in verified]

        # Fail closed when 2+ languages are active and tinylid.bin.gz is missing or corrupt
        if len(chosen) >= 2:
            if not self.tinylid_path.is_file():
                self._unload_tiny_locked()
                raise TinyLidUnavailableError(
                    f"Multi-language TinyASR ({', '.join(chosen)}) requires tinylid.bin.gz (3.9 MB).",
                    missing_file=True,
                )
            if not verify_tinylid_file(self.tinylid_path):
                self._unload_tiny_locked()
                raise TinyLidUnavailableError(
                    "tinylid.bin.gz failed exact size/SHA-256 verification (corrupt detector).",
                    missing_file=True,
                )
            try:
                backend = self._tiny_native.load_lid_backend(self.tinylid_path, vad_path, threads=min(threads, 2))
                self._tiny_lid = RestrictedLidDetector(backend, chosen, min_speech_samples=MIN_LID_SPEECH_SAMPLES)
            except Exception as exc:
                self._unload_tiny_locked()
                if isinstance(exc, TinyLidUnavailableError):
                    raise
                raise TinyLidUnavailableError(f"Failed to load TinyLID detector: {exc}") from exc
        else:
            self._tiny_lid = None
        self._tiny_sig = sig

    def transcribe_wav_bytes(
        self,
        wav_bytes: bytes,
        lang_hint: str = "auto",
        preferred_model_id: str | None = None,
        allowed_languages: list[str] | None = None,
        vocabulary: str = "",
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
            explicit_override = normalize_lang_code(lang_hint)
            if explicit_override == "auto":
                explicit_override = ""
            eff_allowed = allowed_languages if allowed_languages is not None else (
                [] if explicit_override else self.get_spoken_languages()
            )
            with self._lock:
                self._ensure_tinyasr_multipack_locked(pack, eff_allowed, lang_hint)
                if explicit_override:
                    selected = explicit_override
                elif len(self._tiny_routes) >= 2:
                    if self._tiny_lid is None:
                        raise TinyLidUnavailableError("TinyLID detector is required for multi-language TinyASR.", missing_file=True)
                    selected = self._tiny_lid.detect(samples)
                else:
                    selected = self._tiny_routes[0].lang if self._tiny_routes else normalize_lang_code(self._tiny_packs[0].langs[0])

                norm_sel = normalize_lang_code(selected)
                target_pack: _LoadedTinyPack | None = None
                for r in self._tiny_routes:
                    if r.lang == norm_sel or base_lang_code(r.lang) == base_lang_code(norm_sel):
                        target_pack = self._tiny_packs[r.owner_pack]
                        break
                if target_pack is None:
                    for p in self._tiny_packs:
                        if match_model_language_code(p.langs, norm_sel) is not None:
                            target_pack = p
                            break
                if target_pack is None:
                    target_pack = self._tiny_packs[0]

                model_lang = match_model_language_code(target_pack.langs, norm_sel) or target_pack.langs[0]
                text = self._tiny_native.transcribe(target_pack.handle, model_lang, samples, beam=4, vocabulary=vocabulary)  # type: ignore[union-attr]
                engine_label = (
                    f"TinyASR · {', '.join(get_language(r.lang).name_en for r in self._tiny_routes)}"
                    if len(self._tiny_routes) >= 2
                    else pack.engine_badge
                )
            det = explicit_override or norm_sel or model_lang
            dur_ms = int((time.perf_counter() - t0) * 1000)
            return {"text": text, "detected_lang": det, "engine": engine_label, "duration_ms": dur_ms}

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
