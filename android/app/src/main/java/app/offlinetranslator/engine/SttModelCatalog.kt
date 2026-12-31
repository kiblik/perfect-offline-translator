package app.offlinetranslator.engine

enum class SttModelType {
    NEMO_TRANSDUCER,
    WHISPER,
    TINY_ASR,
}

data class SttModelPack(
    val id: String,
    val title: String,
    val engineBadge: String,
    val type: SttModelType,
    val archiveName: String,
    val sizeLabel: String,
    val sizeBytesEstimate: Long,
    val descriptionEn: String,
    val descriptionSk: String,
    val coveredLanguages: Set<String>?, // null = all 99 Whisper languages
    val featured: Boolean = false,
    val customDownloadUrl: String? = null,
) {
    val downloadUrl: String
        get() = customDownloadUrl
            ?: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$archiveName"
}

/**
 * Curated catalog of verified 100% offline Speech-to-Text (ASR) models:
 * - Telegram TinyASR (Apache-2.0, ultra-compact 30–38 MB INT4 Zipformer packs, 75 languages, ~48x real-time on mobile)
 * - Sherpa-ONNX (NVIDIA Parakeet-TDT 0.6B v3 & OpenAI Whisper Large-v3-Turbo / Base + Silero VAD v5)
 */
object SttModelCatalog {
    const val SILERO_VAD_FILENAME = "silero_vad_v5.onnx"
    const val SILERO_VAD_URL =
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx"

    const val TINYASR_BASE_URL = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
    const val TINYLID_FILENAME = TinyAsrRoutePlanner.TINYLID_FILENAME
    const val TINYLID_URL = TinyAsrRoutePlanner.TINYLID_URL
    const val TINYLID_EXACT_BYTES = TinyAsrRoutePlanner.TINYLID_EXACT_BYTES
    const val TINYLID_SHA256 = TinyAsrRoutePlanner.TINYLID_SHA256
    const val TINYASR_VAD_FILENAME = "tinyasr_silero_vad.onnx"
    const val TINYASR_VAD_URL = "$TINYASR_BASE_URL/silero_vad.onnx.gz"

    val euParakeetLanguages: Set<String> = setOf(
        "sk", "cs", "de", "en", "pl", "es", "es-MX", "fr", "fr-CA", "it",
        "hu", "uk", "ru", "hr", "sl", "nl", "pt", "pt-BR", "ro", "sv",
        "da", "fi", "el", "bg", "lt", "lv", "et",
    )

    private fun tinyAsr(
        id: String,
        file: String,
        title: String,
        sizeMb: String,
        bytes: Long,
        langs: Set<String>,
        descEn: String,
        descSk: String,
        featured: Boolean = false,
    ): SttModelPack = SttModelPack(
        id = id,
        title = title,
        engineBadge = "Telegram TinyASR",
        type = SttModelType.TINY_ASR,
        archiveName = file,
        sizeLabel = sizeMb,
        sizeBytesEstimate = bytes,
        descriptionEn = descEn,
        descriptionSk = descSk,
        coveredLanguages = langs,
        featured = featured,
        customDownloadUrl = "$TINYASR_BASE_URL/$file",
    )

    val models: List<SttModelPack> = listOf(
        // --- Telegram TinyASR (Apache-2.0, ~30–38 MB INT4 Zipformer packs) ---
        tinyAsr(
            id = "tinyasr-pl-cs-sk",
            file = "pl-cs-sk.tzf.gz",
            title = "⚡ Telegram TinyASR • SK / CZ / PL (30 MB)",
            sizeMb = "30 MB",
            bytes = 31_800_000L,
            langs = setOf("sk", "cs", "pl"),
            descEn = "⚡ Ultra-compact 30 MB Apache-2.0 INT4 Zipformer by Telegram. 5.6% Slovak / 5.3% Czech WER (2× better than Apple Dictation), ~48× real-time, only ~120 MB RAM.",
            descSk = "⚡ Ultra-kompaktný 30 MB model od Telegramu (Apache-2.0). Špičková presnosť pre slovenčinu (5,6 % WER), češtinu a poľštinu, bleskový chod aj na starších mobiloch (~120 MB RAM).",
            featured = true,
        ),
        tinyAsr(
            id = "tinyasr-en-es-it-pt",
            file = "en-es-it-pt.tzf.gz",
            title = "⚡ Telegram TinyASR • EN / ES / IT / PT (31 MB)",
            sizeMb = "31 MB",
            bytes = 32_200_000L,
            langs = setOf("en", "es", "es-MX", "it", "pt", "pt-BR"),
            descEn = "⚡ 31 MB offline ASR pack for English, Spanish, Italian & Portuguese with automatic punctuation and ~48× real-time mobile speed.",
            descSk = "⚡ 31 MB offline rozpoznávanie reči pre angličtinu, španielčinu, taliančinu a portugalčinu s interpunkciou a bleskovou rýchlosťou.",
            featured = true,
        ),
        tinyAsr(
            id = "tinyasr-fr-de",
            file = "fr-de.tzf.gz",
            title = "⚡ Telegram TinyASR • DE / FR (31 MB)",
            sizeMb = "31 MB",
            bytes = 32_300_000L,
            langs = setOf("de", "fr", "fr-CA"),
            descEn = "⚡ 31 MB offline ASR pack for German & French with automatic punctuation and ultra-low RAM footprint.",
            descSk = "⚡ 31 MB offline rozpoznávanie reči pre nemčinu a francúzštinu s nízkou spotrebou RAM.",
            featured = true,
        ),
        tinyAsr(
            id = "tinyasr-en-ru-uk",
            file = "en-ru-uk.tzf.gz",
            title = "⚡ Telegram TinyASR • EN / RU / UK (32 MB)",
            sizeMb = "32 MB",
            bytes = 33_500_000L,
            langs = setOf("en", "ru", "uk"),
            descEn = "⚡ 32 MB offline ASR pack for English, Russian (5.1% WER) & Ukrainian (6.5% WER) — beats Whisper Large-v3 in 90× smaller size.",
            descSk = "⚡ 32 MB offline model pre angličtinu, ruštinu a ukrajinčinu — prekonáva Whisper Large-v3 pri 90× menšej veľkosti.",
            featured = false,
        ),
        tinyAsr(
            id = "tinyasr-vi",
            file = "vi.tzf.gz",
            title = "⚡ Telegram TinyASR • Vietnamese (35 MB)",
            sizeMb = "35 MB",
            bytes = 36_800_000L,
            langs = setOf("vi"),
            descEn = "⚡ 35 MB high-accuracy offline Vietnamese ASR (6.8% WER) — ideal for live offline Bluetooth conversations.",
            descSk = "⚡ 35 MB vysoko presné offline rozpoznávanie vietnamčiny (6,8 % WER) ideálne na živé Bluetooth konverzácie.",
            featured = false,
        ),
        tinyAsr(
            id = "tinyasr-hu-fi-et",
            file = "hu-fi-et.tzf.gz",
            title = "⚡ Telegram TinyASR • HU / FI / ET (36 MB)",
            sizeMb = "36 MB",
            bytes = 37_800_000L,
            langs = setOf("hu", "fi", "et"),
            descEn = "⚡ 36 MB offline ASR pack for Hungarian, Finnish & Estonian.",
            descSk = "⚡ 36 MB offline model pre maďarčinu, fínčinu a estónčinu.",
        ),
        tinyAsr(
            id = "tinyasr-bg-sr-hr-sl",
            file = "bg-sr-hr-bs-sl-mk.tzf.gz",
            title = "⚡ Telegram TinyASR • HR / SR / SL / BG (35 MB)",
            sizeMb = "35 MB",
            bytes = 36_800_000L,
            langs = setOf("bg", "sr", "hr", "sl"),
            descEn = "⚡ 35 MB offline ASR pack for Croatian, Serbian, Slovenian & Bulgarian.",
            descSk = "⚡ 35 MB offline model pre chorvátčinu, srbčinu, slovinčinu a bulharčinu.",
        ),
        tinyAsr(
            id = "tinyasr-nl-sv-no-da-is",
            file = "nl-sv-no-da-is-af.tzf.gz",
            title = "⚡ Telegram TinyASR • NL / SV / NO / DA / IS (37 MB)",
            sizeMb = "37 MB",
            bytes = 38_300_000L,
            langs = setOf("nl", "sv", "no", "da", "is"),
            descEn = "⚡ 37 MB offline ASR pack for Dutch, Swedish, Norwegian, Danish & Icelandic.",
            descSk = "⚡ 37 MB offline model pre holandčinu, švédčinu, nórčinu, dánčinu a islandčinu.",
        ),
        tinyAsr(
            id = "tinyasr-ar",
            file = "ar.tzf.gz",
            title = "⚡ Telegram TinyASR • Arabic (30 MB)",
            sizeMb = "30 MB",
            bytes = 31_200_000L,
            langs = setOf("ar", "ar-EG"),
            descEn = "⚡ 30 MB Arabic ASR (5.0% WER vs Whisper 9.3%).",
            descSk = "⚡ 30 MB arabský ASR model (5,0 % WER vs Whisper 9,3 %).",
        ),
        tinyAsr(
            id = "tinyasr-zh",
            file = "zh.tzf.gz",
            title = "⚡ Telegram TinyASR • Chinese (36 MB)",
            sizeMb = "36 MB",
            bytes = 37_200_000L,
            langs = setOf("zh", "zh-TW"),
            descEn = "⚡ 36 MB Mandarin Chinese offline ASR (Simplified & Traditional).",
            descSk = "⚡ 36 MB offline model pre čínštinu.",
        ),
        tinyAsr(
            id = "tinyasr-ja",
            file = "ja.tzf.gz",
            title = "⚡ Telegram TinyASR • Japanese (37 MB)",
            sizeMb = "37 MB",
            bytes = 38_800_000L,
            langs = setOf("ja"),
            descEn = "⚡ 37 MB offline Japanese ASR.",
            descSk = "⚡ 37 MB offline model pre japončinu.",
        ),
        tinyAsr(
            id = "tinyasr-ko",
            file = "ko.tzf.gz",
            title = "⚡ Telegram TinyASR • Korean (36 MB)",
            sizeMb = "36 MB",
            bytes = 37_800_000L,
            langs = setOf("ko"),
            descEn = "⚡ 36 MB offline Korean ASR.",
            descSk = "⚡ 36 MB offline model pre kórejčinu.",
        ),
        tinyAsr(
            id = "tinyasr-tr",
            file = "tr-az.tzf.gz",
            title = "⚡ Telegram TinyASR • Turkish (30 MB)",
            sizeMb = "30 MB",
            bytes = 31_400_000L,
            langs = setOf("tr"),
            descEn = "⚡ 30 MB offline Turkish ASR.",
            descSk = "⚡ 30 MB offline model pre turečtinu.",
        ),
        tinyAsr(
            id = "tinyasr-hi-mr-ur",
            file = "hi-mr-ur.tzf.gz",
            title = "⚡ Telegram TinyASR • HI / MR / UR (30 MB)",
            sizeMb = "30 MB",
            bytes = 31_900_000L,
            langs = setOf("hi", "mr", "ur"),
            descEn = "⚡ 30 MB offline Hindi (10.4% WER vs Whisper 27.5%), Marathi & Urdu ASR.",
            descSk = "⚡ 30 MB offline model pre hindčinu, maráthčinu a urdčinu.",
        ),
        tinyAsr(
            id = "tinyasr-ro",
            file = "ro-sq.tzf.gz",
            title = "⚡ Telegram TinyASR • Romanian (35 MB)",
            sizeMb = "35 MB",
            bytes = 36_800_000L,
            langs = setOf("ro"),
            descEn = "⚡ 35 MB offline Romanian ASR.",
            descSk = "⚡ 35 MB offline model pre rumunčinu.",
        ),
        tinyAsr(
            id = "tinyasr-el",
            file = "el.tzf.gz",
            title = "⚡ Telegram TinyASR • Greek (34 MB)",
            sizeMb = "34 MB",
            bytes = 35_900_000L,
            langs = setOf("el"),
            descEn = "⚡ 34 MB offline Greek ASR.",
            descSk = "⚡ 34 MB offline model pre gréčtinu.",
        ),
        tinyAsr(
            id = "tinyasr-th",
            file = "th-lo.tzf.gz",
            title = "⚡ Telegram TinyASR • Thai (35 MB)",
            sizeMb = "35 MB",
            bytes = 36_800_000L,
            langs = setOf("th"),
            descEn = "⚡ 35 MB offline Thai ASR.",
            descSk = "⚡ 35 MB offline model pre thajčinu.",
        ),
        tinyAsr(
            id = "tinyasr-id",
            file = "id-ms.tzf.gz",
            title = "⚡ Telegram TinyASR • Indonesian (30 MB)",
            sizeMb = "30 MB",
            bytes = 31_400_000L,
            langs = setOf("id"),
            descEn = "⚡ 30 MB offline Indonesian ASR.",
            descSk = "⚡ 30 MB offline model pre indonézštinu.",
        ),
        tinyAsr(
            id = "tinyasr-he",
            file = "he.tzf.gz",
            title = "⚡ Telegram TinyASR • Hebrew (36 MB)",
            sizeMb = "36 MB",
            bytes = 37_800_000L,
            langs = setOf("he"),
            descEn = "⚡ 36 MB offline Hebrew ASR.",
            descSk = "⚡ 36 MB offline model pre hebrejčinu.",
        ),
        tinyAsr(
            id = "tinyasr-fa",
            file = "fa.tzf.gz",
            title = "⚡ Telegram TinyASR • Persian (34 MB)",
            sizeMb = "34 MB",
            bytes = 35_900_000L,
            langs = setOf("fa"),
            descEn = "⚡ 34 MB offline Persian ASR (5.5% WER vs Whisper 17.3%).",
            descSk = "⚡ 34 MB offline model pre perzštinu.",
        ),
        tinyAsr(
            id = "tinyasr-lt-lv",
            file = "lt-lv.tzf.gz",
            title = "⚡ Telegram TinyASR • LT / LV (35 MB)",
            sizeMb = "35 MB",
            bytes = 36_800_000L,
            langs = setOf("lt", "lv"),
            descEn = "⚡ 35 MB offline Lithuanian & Latvian ASR.",
            descSk = "⚡ 35 MB offline model pre litovčinu a lotyštinu.",
        ),
        // --- Full Multi-Language Sherpa-ONNX Models ---
        SttModelPack(
            id = "parakeet-tdt-0.6b-v3",
            title = "NVIDIA Parakeet-TDT 0.6B v3 (All-in-One EU • 25 langs)",
            engineBadge = "Parakeet-TDT 0.6B",
            type = SttModelType.NEMO_TRANSDUCER,
            archiveName = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2",
            sizeLabel = "487 MB",
            sizeBytesEstimate = 487_200_000L,
            descriptionEn = "🏆 All-in-one European model: SK, CZ, DE, EN, PL, ES, FR, IT, HU, UK, RU… in a single 487 MB pack with automatic punctuation & language ID.",
            descriptionSk = "🏆 All-in-one európsky model (25 jazykov naraz v jednom 487 MB balíku) s automatickou interpunkciou a rozpoznávaním jazyka.",
            coveredLanguages = euParakeetLanguages,
            featured = true,
        ),
        SttModelPack(
            id = "whisper-turbo",
            title = "OpenAI Whisper Large-v3-Turbo (Global • 99 languages)",
            engineBadge = "Whisper Large-v3-Turbo",
            type = SttModelType.WHISPER,
            archiveName = "sherpa-onnx-whisper-turbo.tar.bz2",
            sizeLabel = "564 MB",
            sizeBytesEstimate = 563_800_000L,
            descriptionEn = "🌍 Flagship 99-language ASR covering all Asian, Middle Eastern, African & European languages in one model.",
            descriptionSk = "🌍 Vlajkový globálny model pre 99 jazykov vrátane japončiny, čínštiny, kórejčiny, arabčiny aj európskych jazykov.",
            coveredLanguages = true.let { null },
            featured = true,
        ),
        SttModelPack(
            id = "whisper-base",
            title = "OpenAI Whisper Base (Compact • 99 languages)",
            engineBadge = "Whisper Base",
            type = SttModelType.WHISPER,
            archiveName = "sherpa-onnx-whisper-base.tar.bz2",
            sizeLabel = "208 MB",
            sizeBytesEstimate = 207_600_000L,
            descriptionEn = "⚡ Lightweight 208 MB 99-language voice recognition for older or low-storage phones.",
            descriptionSk = "⚡ Kompaktné 208 MB rozpoznávanie reči pre 99 jazykov vhodné pre staršie telefóny.",
            coveredLanguages = null,
            featured = false,
        ),
    )

    fun findById(id: String): SttModelPack? = models.firstOrNull { it.id == id }

    fun supportsLanguage(pack: SttModelPack, langCode: String): Boolean {
        val set = pack.coveredLanguages ?: return true
        if (langCode == "auto" || langCode.isBlank()) return true
        val base = langCode.substringBefore('-').lowercase()
        return set.any { it.equals(langCode, ignoreCase = true) || it.equals(base, ignoreCase = true) }
    }

    fun recommendedForLanguage(langCode: String): SttModelPack {
        val parakeet = models.first { it.id == "parakeet-tdt-0.6b-v3" }
        val turbo = models.first { it.id == "whisper-turbo" }
        return if (supportsLanguage(parakeet, langCode)) parakeet else turbo
    }

    fun recommendedTinyAsrForLanguage(langCode: String): SttModelPack? {
        if (langCode.isBlank() || langCode == "auto") return models.firstOrNull { it.id == "tinyasr-pl-cs-sk" }
        return models.firstOrNull { it.type == SttModelType.TINY_ASR && supportsLanguage(it, langCode) }
    }

    fun pickInstalled(
        installedIds: Set<String>,
        preferredId: String? = null,
        langCode: String = "auto",
    ): SttModelPack? {
        val installed = models.filter { it.id in installedIds }
        if (installed.isEmpty()) return null

        if (!preferredId.isNullOrBlank()) {
            installed.firstOrNull { it.id == preferredId && supportsLanguage(it, langCode) }?.let { return it }
        }
        // If explicit language matches an installed TinyASR pack and user didn't install Parakeet (or preferred TinyASR),
        // prefer matching Parakeet for EU/auto, then matching TinyASR, then Whisper.
        if (langCode == "auto" || supportsLanguage(models.first { it.id == "parakeet-tdt-0.6b-v3" }, langCode)) {
            installed.firstOrNull { it.id == "parakeet-tdt-0.6b-v3" }?.let { return it }
        }
        if (langCode != "auto" && langCode.isNotBlank()) {
            installed.firstOrNull { it.type == SttModelType.TINY_ASR && supportsLanguage(it, langCode) }?.let { return it }
        }
        installed.firstOrNull { it.id == "whisper-turbo" }?.let { return it }
        installed.firstOrNull { it.id == "whisper-base" }?.let { return it }
        installed.firstOrNull { it.type == SttModelType.TINY_ASR }?.let { return it }
        return installed.firstOrNull()
    }
}
