package app.offlinetranslator.engine

data class LanguageInfo(
    val code: String,
    val bcp47: String,
    val nameSk: String,
    val nameEn: String,
)

data class ToneProfile(
    val id: String,
    val labelSk: String,
    val promptInstruction: String,
)

data class ContextPreset(
    val nameEn: String,
    val nameSk: String,
    val toneId: String,
    val noteEn: String,
    val noteSk: String,
) {
    fun displayName(uiLangCode: String): String = if (uiLangCode == "sk") nameSk else nameEn
    fun displayNote(uiLangCode: String): String = if (uiLangCode == "sk") noteSk else noteEn
}

data class RecommendedGguf(
    val id: String,
    val tier: DeviceTier,
    val title: String,
    val filename: String,
    val sizeLabel: String,
    val sizeBytesEstimate: Long,
    val ramHint: String,
    val profile: String, // "litert_translategemma" | "litert_hymt3" | "litert_npu" | "litert_gpu" | "translategemma" | "hymt3" | "qwen_nothink" | "vulgar_lora" | "vulgar_sk_cz" | "llm"
    val descriptionSk: String,
    val downloadUrl: String,
    val descriptionEn: String = "",
    val requiredSocSubstring: String? = null,
    val expectedSha256: String = "",
) {
    val isLiteRt: Boolean
        get() = filename.endsWith(".litertlm", ignoreCase = true) || filename.endsWith(".task", ignoreCase = true)

    val isLoraAdapter: Boolean
        get() = profile == "vulgar_lora"
}

object LanguageCatalog {
    // All 55 official production-tier TranslateGemma languages & locales
    val languages: List<LanguageInfo> = listOf(
        LanguageInfo("sk", "sk-SK", "Slovenčina", "Slovak"),
        LanguageInfo("en", "en-US", "Angličtina", "English"),
        LanguageInfo("cs", "cs-CZ", "Čeština", "Czech"),
        LanguageInfo("de", "de-DE", "Nemčina", "German"),
        LanguageInfo("fr", "fr-FR", "Francúzština", "French"),
        LanguageInfo("fr-CA", "fr-CA", "Francúzština (Kanada)", "French (Canada)"),
        LanguageInfo("es", "es-ES", "Španielčina", "Spanish"),
        LanguageInfo("es-MX", "es-MX", "Španielčina (Mexiko)", "Spanish (Mexico)"),
        LanguageInfo("it", "it-IT", "Taliančina", "Italian"),
        LanguageInfo("pl", "pl-PL", "Poľština", "Polish"),
        LanguageInfo("hu", "hu-HU", "Maďarčina", "Hungarian"),
        LanguageInfo("uk", "uk-UA", "Ukrajinčina", "Ukrainian"),
        LanguageInfo("ru", "ru-RU", "Ruština", "Russian"),
        LanguageInfo("pt", "pt-PT", "Portugalčina (Európa)", "Portuguese (Europe)"),
        LanguageInfo("pt-BR", "pt-BR", "Portugalčina (Brazília)", "Portuguese (Brazil)"),
        LanguageInfo("nl", "nl-NL", "Holandčina", "Dutch"),
        LanguageInfo("sv", "sv-SE", "Švédčina", "Swedish"),
        LanguageInfo("no", "no-NO", "Nórčina", "Norwegian"),
        LanguageInfo("da", "da-DK", "Dánčina", "Danish"),
        LanguageInfo("fi", "fi-FI", "Fínčina", "Finnish"),
        LanguageInfo("ro", "ro-RO", "Rumunčina", "Romanian"),
        LanguageInfo("bg", "bg-BG", "Bulharčina", "Bulgarian"),
        LanguageInfo("hr", "hr-HR", "Chorvátčina", "Croatian"),
        LanguageInfo("sr", "sr-RS", "Srbčina", "Serbian"),
        LanguageInfo("sl", "sl-SI", "Slovinčina", "Slovenian"),
        LanguageInfo("el", "el-GR", "Gréčtina", "Greek"),
        LanguageInfo("tr", "tr-TR", "Turečtina", "Turkish"),
        LanguageInfo("lt", "lt-LT", "Litovčina", "Lithuanian"),
        LanguageInfo("lv", "lv-LV", "Lotyština", "Latvian"),
        LanguageInfo("et", "et-EE", "Estónčina", "Estonian"),
        LanguageInfo("ca", "ca-ES", "Katalánčina", "Catalan"),
        LanguageInfo("is", "is-IS", "Islandčina", "Icelandic"),
        LanguageInfo("ar", "ar-SA", "Arabčina", "Arabic"),
        LanguageInfo("ar-EG", "ar-EG", "Arabčina (Egypt)", "Arabic (Egypt)"),
        LanguageInfo("he", "he-IL", "Hebrejčina", "Hebrew"),
        LanguageInfo("fa", "fa-IR", "Perzština", "Persian"),
        LanguageInfo("zh", "zh-CN", "Čínština (zjednodušená)", "Chinese (Simplified)"),
        LanguageInfo("zh-TW", "zh-TW", "Čínština (tradičná)", "Chinese (Traditional)"),
        LanguageInfo("ja", "ja-JP", "Japončina", "Japanese"),
        LanguageInfo("ko", "ko-KR", "Kórejčina", "Korean"),
        LanguageInfo("vi", "vi-VN", "Vietnamčina", "Vietnamese"),
        LanguageInfo("th", "th-TH", "Thajčina", "Thai"),
        LanguageInfo("id", "id-ID", "Indonézština", "Indonesian"),
        LanguageInfo("fil", "fil-PH", "Filipínčina", "Filipino"),
        LanguageInfo("hi", "hi-IN", "Hindčina", "Hindi"),
        LanguageInfo("bn", "bn-IN", "Bengálčina", "Bengali"),
        LanguageInfo("ur", "ur-PK", "Urdčina", "Urdu"),
        LanguageInfo("ta", "ta-IN", "Tamilčina", "Tamil"),
        LanguageInfo("te", "te-IN", "Telugčina", "Telugu"),
        LanguageInfo("mr", "mr-IN", "Maráthčina", "Marathi"),
        LanguageInfo("gu", "gu-IN", "Gudžarátčina", "Gujarati"),
        LanguageInfo("kn", "kn-IN", "Kannadčina", "Kannada"),
        LanguageInfo("ml", "ml-IN", "Malajálamčina", "Malayalam"),
        LanguageInfo("pa", "pa-IN", "Pandžábčina", "Punjabi"),
        LanguageInfo("sw", "sw-KE", "Svahilčina", "Swahili"),
    )

    /**
     * Optional 18+ Vulgar / Simplified Profanity target dialects (OFF by default — enabled explicitly in Settings or Models).
     * Powered by our custom fine-tuned 7-dialect offline GGUF (perfect-vulgar-multi-4b-q3_k_m.gguf).
     */
    val vulgarLanguages: List<LanguageInfo> = listOf(
        LanguageInfo("vulgar-sk", "sk-SK", "Slovenčina — Generická (Vulgárna 🔥)", "Slovak — Generic (Vulgar 🔥)"),
        LanguageInfo("vulgar-sk-zahorie", "sk-SK", "Slovenčina — Záhoráčtina (Vulgárna 🔥)", "Slovak — Záhorie (Vulgar 🔥)"),
        LanguageInfo("vulgar-sk-vychod", "sk-SK", "Slovenčina — Východniarčina (Vulgárna 🔥)", "Slovak — Eastern (Vulgar 🔥)"),
        LanguageInfo("vulgar-cz-ostrava", "cs-CZ", "Čeština — Ostrava (Vulgární 🔥)", "Czech — Ostrava (Vulgar 🔥)"),
        LanguageInfo("vulgar-cz-praha", "cs-CZ", "Čeština — Praha (Vulgární 🔥)", "Czech — Praha (Vulgar 🔥)"),
        LanguageInfo("vulgar-en-us", "en-US", "Angličtina — USA (Vulgárna 🔥)", "English — US (Vulgar 🔥)"),
        LanguageInfo("vulgar-en-uk", "en-GB", "Angličtina — UK (Vulgárna 🔥)", "English — UK (Vulgar 🔥)"),
        LanguageInfo("vulgar-es-es", "es-ES", "Španielčina — Španielsko (Vulgárna 🔥)", "Spanish — Spain (Vulgar 🔥)"),
        LanguageInfo("vulgar-es-latam", "es-MX", "Španielčina — Latino (Vulgárna 🔥)", "Spanish — LatAm (Vulgar 🔥)"),
    )

    private val byCode = (languages + vulgarLanguages).associateBy { it.code.lowercase() }

    fun isVulgarCode(code: String): Boolean =
        code.trim().lowercase().startsWith("vulgar-")

    fun vulgarStyleLabel(code: String): String = when (code.trim().lowercase()) {
        "vulgar-sk" -> "Slovenský vulgárny simplifikovaný jazyk (vulgar-sk)"
        "vulgar-sk-zahorie" -> "Záhorácka vulgárna slovenčina (vulgar-sk-zahorie)"
        "vulgar-sk-vychod" -> "Východniarska vulgárna slovenčina (vulgar-sk-vychod)"
        "vulgar-cz-ostrava" -> "Ostravská vulgární čeština (vulgar-cz-ostrava)"
        "vulgar-cz-praha" -> "Pražská vulgární čeština (vulgar-cz-praha)"
        "vulgar-en-us" -> "American English Vulgar Slang (vulgar-en-us)"
        "vulgar-en-uk" -> "British English Vulgar Slang (vulgar-en-uk)"
        "vulgar-es-es" -> "Español de España Vulgar (vulgar-es-es)"
        "vulgar-es-latam" -> "Español Latinoamericano Vulgar (vulgar-es-latam)"
        else -> "Slovenský vulgárny simplifikovaný jazyk (vulgar-sk)"
    }

    fun ttsLangCode(code: String): String = when (code.trim().lowercase()) {
        "vulgar-sk", "vulgar-sk-zahorie", "vulgar-sk-vychod" -> "sk"
        "vulgar-cz-ostrava", "vulgar-cz-praha" -> "cs"
        "vulgar-en-us", "vulgar-en-uk" -> "en"
        "vulgar-es-es", "vulgar-es-latam" -> "es"
        else -> code
    }

    fun targetLanguages(includeVulgar: Boolean): List<LanguageInfo> =
        if (includeVulgar) vulgarLanguages + languages else languages

    fun displayName(lang: LanguageInfo, uiLangCode: String): String =
        if (uiLangCode == "sk") lang.nameSk else lang.nameEn

    fun findOrNull(code: String): LanguageInfo? {
        val norm = code.trim().lowercase()
        byCode[norm]?.let { return it }
        val prefix = norm.substringBefore('-').substringBefore('_')
        return byCode[prefix]
    }

    fun find(code: String): LanguageInfo = findOrNull(code) ?: byCode["en"]!!

    val tones: List<ToneProfile> = listOf(
        ToneProfile(
            "neutral",
            "Neutrálny",
            "Preserve the exact register, tone, and intent of the original text. Produce natural, idiomatic phrasing."
        ),
        ToneProfile(
            "formal",
            "Formálny (vykanie)",
            "Use a polite, formal register (e.g., Slovak/Czech 'Vy', German 'Sie', French 'vous')."
        ),
        ToneProfile(
            "informal",
            "Neformálny (tykanie)",
            "Use a warm, conversational informal register (e.g., Slovak/Czech 'ty', German 'du', French 'tu')."
        ),
        ToneProfile(
            "business",
            "Biznis",
            "Use clear, polished, concise business communication style suitable for professional correspondence."
        ),
        ToneProfile(
            "technical",
            "Technický / IT",
            "Use precise technical and software engineering terminology. Preserve identifiers and commands accurately."
        ),
        ToneProfile(
            "legal",
            "Právny",
            "Use strict semantic fidelity and unambiguous legal phrasing without omitting obligations or conditions."
        ),
        ToneProfile(
            "literary",
            "Literárny",
            "Prioritize stylistic elegance, rhythm, emotional nuance, and natural cultural adaptation of idioms."
        ),
    )

    fun findTone(id: String): ToneProfile = tones.firstOrNull { it.id == id } ?: tones.first()

    val presets: List<ContextPreset> = listOf(
        ContextPreset(
            nameEn = "IT / Docs",
            nameSk = "IT / Tech",
            toneId = "technical",
            noteEn = "Technical software documentation and IT terminology.",
            noteSk = "Technická dokumentácia a IT terminológia.",
        ),
        ContextPreset(
            nameEn = "Business Email",
            nameSk = "E-mail (vykanie)",
            toneId = "business",
            noteEn = "Official business correspondence with formal register.",
            noteSk = "Oficiálna firemná komunikácia s vykaním.",
        ),
        ContextPreset(
            nameEn = "Legal Contract",
            nameSk = "Zmluva",
            toneId = "legal",
            noteEn = "Legal or contractual text requiring maximum semantic fidelity.",
            noteSk = "Právny/zmluvný text s maximálnou presnosťou.",
        ),
        ContextPreset(
            nameEn = "Casual Dialogue",
            nameSk = "Dialóg (tykanie)",
            toneId = "informal",
            noteEn = "Natural everyday conversation between friends.",
            noteSk = "Prirodzený hovorový dialóg medzi priateľmi.",
        ),
    )

    /**
     * Verified live HuggingFace offline translation models (Quality-First):
     * - Google TranslateGemma 4B (dedicated 55-language translation specialist)
     * - Ultra-lightweight Tencent Hy-MT3 1.8B GGUF (for low-RAM / small-storage phones)
     * - Optional uncensored Qwen3.5 4B GGUF (colloquial slang & idiom explanations)
     * Local .litertlm models (such as TranslateGemma 4B .litertlm) are also natively supported via Google LiteRT-LM!
     */
    val recommendedGgufs: List<RecommendedGguf> = listOf(
        RecommendedGguf(
            id = "translategemma-4b-q6",
            tier = DeviceTier.FLAGSHIP,
            title = "TranslateGemma 4B (GGUF imatrix i1-Q6_K • Max Accuracy)",
            filename = "translategemma-4b-it.i1-Q6_K.gguf",
            sizeLabel = "3.19 GB",
            sizeBytesEstimate = 3_190_756_128L,
            ramHint = "12–16 GB RAM (ARMv9 NEON • ~3.5 GB RSS • Best 55-lang translation quality)",
            profile = "translategemma",
            descriptionSk = "🏆 Vlajková kvalita prekladu: dedikovaný Google TranslateGemma 4B (6-bit imatrix GGUF, 55 jazykov vrátane slovenčiny a češtiny). Najlepšia presnosť idiómov, kontextu a skloňovania.",
            descriptionEn = "🏆 Flagship translation quality: dedicated Google TranslateGemma 4B specialist (6-bit imatrix GGUF, 55 languages). Best accuracy for idioms, context, and grammar.",
            downloadUrl = "https://huggingface.co/mradermacher/translategemma-4b-it-i1-GGUF/resolve/main/translategemma-4b-it.i1-Q6_K.gguf",
        ),
        RecommendedGguf(
            id = "translategemma-4b-i1",
            tier = DeviceTier.BALANCED,
            title = "TranslateGemma 4B (GGUF imatrix i1-Q4_K_M)",
            filename = "translategemma-4b-it.i1-Q4_K_M.gguf",
            sizeLabel = "2.49 GB",
            sizeBytesEstimate = 2_489_910_048L,
            ramHint = "8–12 GB RAM (ARMv9 NEON • ~2.8 GB RSS)",
            profile = "translategemma",
            descriptionSk = "⚡ Stredná trieda: dedikovaná Google TranslateGemma 4B (4-bit imatrix GGUF, 55 jazykov) s nižšou spotrebou RAM a výbornou kvalitou prekladu.",
            descriptionEn = "⚡ Balanced tier: dedicated Google TranslateGemma 4B (4-bit imatrix GGUF, 55 languages) with lower memory usage and high translation quality.",
            downloadUrl = "https://huggingface.co/mradermacher/translategemma-4b-it-i1-GGUF/resolve/main/translategemma-4b-it.i1-Q4_K_M.gguf",
        ),
        RecommendedGguf(
            id = "hy-mt3-1.8b-q4",
            tier = DeviceTier.LITE,
            title = "Tencent Hy-MT3 1.8B (GGUF Q4_K_M • Low-RAM • 102 Languages)",
            filename = "Hy-MT3-1.8B-Q4_K_M.gguf",
            sizeLabel = "1.35 GB",
            sizeBytesEstimate = 1_348_432_160L,
            ramHint = "4–6 GB RAM (~1.6 GB RSS • Lightweight fallback for older phones)",
            profile = "hymt3",
            descriptionSk = "🪶 Úsporný režim pre staršie telefóny so 4–6 GB RAM (102 jazykov). Pre najlepšiu kvalitu prekladu odporúčame TranslateGemma 4B.",
            descriptionEn = "🪶 Low-RAM fallback for older 4–6 GB phones (102 languages). For best translation quality, choose TranslateGemma 4B.",
            downloadUrl = "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
        ),
        RecommendedGguf(
            id = "hy-mt3-1.8b-iq2",
            tier = DeviceTier.LITE,
            title = "Tencent Hy-MT3 1.8B Ultra-Light (GGUF IQ2_XXS • 588 MB)",
            filename = "Hy-MT3-1.8B-IQ2_XXS.gguf",
            sizeLabel = "588 MB",
            sizeBytesEstimate = 587_500_000L,
            ramHint = "3–4 GB RAM (~800 MB RSS • Extreme low-RAM mode)",
            profile = "hymt3",
            descriptionSk = "🪶 Extrémne úsporná 2-bit verzia (588 MB) len pre telefóny s minimom RAM/úložiska.",
            descriptionEn = "🪶 Ultra-light 588 MB 2-bit build for extreme low-RAM / low-storage phones only.",
            downloadUrl = "https://huggingface.co/Xylolabs/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-IQ2_XXS.gguf",
        ),
        RecommendedGguf(
            id = "qwen35-4b-abliterated",
            tier = DeviceTier.BALANCED,
            title = "Qwen3.5 4B (GGUF Q4_K_M • Uncensored & Context)",
            filename = "Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf",
            sizeLabel = "2.71 GB",
            sizeBytesEstimate = 2_707_514_688L,
            ramHint = "8–16 GB RAM (~3.1 GB RSS)",
            profile = "qwen_nothink",
            descriptionSk = "Voliteľný necenzurovaný LLM na hovorový slang, zložité kontextové pokyny, vysvetľovanie idiómov a alternatívne formulácie.",
            descriptionEn = "Optional uncensored LLM for colloquial slang, complex context instructions, idiom explanations, and alternatives.",
            downloadUrl = "https://huggingface.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF/resolve/main/Huihui-Qwen3.5-4B-abliterated.Q4_K_M.gguf",
        ),
    )

    /**
     * Ultra-compact ~48 MB Q8_0 GGUF LoRA adapter trained directly on Google TranslateGemma 4B
     * for all 9 vulgar dialects (reuses the user's already-downloaded TranslateGemma 4B GGUF
     * with instant <1 ms toggle and zero 2 GB duplicate download!).
     */
    val vulgarLoraSpec: RecommendedGguf = RecommendedGguf(
        id = "vulgar-translategemma-4b-lora",
        tier = DeviceTier.BALANCED,
        title = "Vulgar 9-Dialect LoRA Adapter (TranslateGemma 4B • 18+)",
        filename = "perfect-vulgar-translategemma-4b-lora-q8_0.gguf",
        sizeLabel = "67 MB",
        sizeBytesEstimate = 70_248_320L,
        ramHint = "+67 MB over TranslateGemma 4B • Instant <1 ms toggle • 100% Offline",
        profile = "vulgar_lora",
        descriptionSk = "⚡ Ultra-ľahký 67 MB LoRA adaptér (30× menší než 2 GB model!) pre 9 vulgárnych dialektov (Generická SK, Záhoráčtina, Východniarčina, Ostrava, Praha, US & UK EN, Španielsko & Latino ES) nad existujúcim TranslateGemma 4B — okamžité prepnutie bez sťahovania celého modelu!",
        descriptionEn = "⚡ Ultra-light 67 MB LoRA adapter (30× smaller than the 2 GB model!) for all 9 vulgar dialects (Slovak Generic/Záhorie/Eastern, Ostrava & Prague Czech, US & UK English, Spain & LatAm Spanish) running directly on your existing TranslateGemma 4B GGUF!",
        downloadUrl = "https://github.com/wilderko/perfect-offline-translator/releases/download/v1.7.3/perfect-vulgar-translategemma-4b-lora-q8_0.gguf",
        expectedSha256 = "07a279e5a5e1eb01dc41633e639a63383d67ef63de28e079f1f67b800918c048",
    )

    /**
     * Optional 18+ downloadable standalone offline GGUF fallback for devices without TranslateGemma 4B GGUF
     * (e.g. Hy-MT3 1.8B, Qwen3.5, TranslateGemma 12B, or LiteRT-LM users).
     */
    val vulgarModelSpec: RecommendedGguf = RecommendedGguf(
        id = "vulgar-multi-4b",
        tier = DeviceTier.BALANCED,
        title = "Vulgar 9-Dialect 4B Standalone (SK / Záhorie / Východ / CZ / EN / ES • 18+)",
        filename = "perfect-vulgar-multi-4b-q3_k_m.gguf",
        sizeLabel = "1.95 GB",
        sizeBytesEstimate = 2_098_468_480L,
        ramHint = "6–16 GB RAM (~2.3 GB RSS • imatrix Q3_K_M Gemma-3 4B • 100% Offline)",
        profile = "vulgar_sk_cz",
        descriptionSk = "🔥 Samostatný 100 % offline model (imatrix Q3_K_M, 1,95 GB) pre 9 vulgárnych dialektov — záloha pre telefóny bez TranslateGemma 4B GGUF.",
        descriptionEn = "🔥 Standalone 100% offline GGUF (imatrix Q3_K_M, 1.95 GB) for all 9 vulgar dialects — fallback for devices without TranslateGemma 4B GGUF.",
        downloadUrl = "https://github.com/wilderko/perfect-offline-translator/releases/download/v1.7.1/perfect-vulgar-multi-4b-q3_k_m.gguf",
    )

    fun isTranslateGemma4bGguf(filename: String): Boolean {
        val low = filename.lowercase()
        return low.endsWith(".gguf") &&
            low.contains("translategemma") &&
            low.contains("4b") &&
            !low.contains("lora")
    }

    /**
     * Chooses the lightweight ~48 MB LoRA adapter whenever the user already has a compatible
     * TranslateGemma 4B GGUF installed, falling back to the 1.95 GB standalone GGUF otherwise.
     */
    fun preferredVulgarSpec(installedModels: List<LocalGgufFile>): RecommendedGguf {
        return if (installedModels.any { isTranslateGemma4bGguf(it.name) }) {
            vulgarLoraSpec
        } else {
            vulgarModelSpec
        }
    }

    fun findModelSpecById(id: String): RecommendedGguf? =
        (recommendedGgufs + vulgarLoraSpec + vulgarModelSpec).firstOrNull { it.id == id }

    fun recommendedModelsForDevice(socName: String, deviceModel: String = ""): List<RecommendedGguf> {
        val idLow = "$socName $deviceModel".lowercase()
        return recommendedGgufs.filter { spec ->
            val req = spec.requiredSocSubstring
            req == null || idLow.contains(req.lowercase())
        }
    }

    /**
     * Quality-first automatic model selection:
     * - FLAGSHIP (>=11 GB RAM) -> TranslateGemma 4B i1-Q6_K (highest accuracy)
     * - BALANCED (7-10 GB RAM) -> TranslateGemma 4B i1-Q4_K_M
     * - LITE (<6.8 GB RAM / older devices) -> Tencent Hy-MT3 1.8B Q4_K_M
     */
    fun modelForTier(
        tier: DeviceTier,
        socName: String = "",
        deviceModel: String = "",
        totalRamGb: Double = 0.0,
    ): RecommendedGguf {
        return when (tier) {
            DeviceTier.FLAGSHIP -> recommendedGgufs.first { it.id == "translategemma-4b-q6" }
            DeviceTier.BALANCED -> recommendedGgufs.first { it.id == "translategemma-4b-i1" }
            DeviceTier.LITE -> recommendedGgufs.first { it.id == "hy-mt3-1.8b-q4" }
        }
    }
}
