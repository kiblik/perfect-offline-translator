package app.offlinetranslator.engine

import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.util.zip.GZIPInputStream
import kotlin.math.abs

/**
 * Pure, deterministic multi-pack routing planner, restricted on-device LID policy wrapper,
 * and UI readiness evaluator for Telegram TinyASR + TinyLID (`tinylid.bin.gz`).
 *
 * Zero Android framework dependencies so every routing rule, filename parser, short-clip fallback,
 * fail-closed guard, and readiness check is 100% covered by fast JVM unit tests.
 */
object TinyAsrRoutePlanner {
    const val MAX_LOADED_PACKS = 4
    const val MIN_LID_SPEECH_SAMPLES = 4_800 // 300 ms @ 16 kHz
    const val TINYLID_PINNED_COMMIT = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
    const val TINYLID_FILENAME = "tinylid.bin.gz"
    const val TINYLID_URL =
        "https://huggingface.co/TelegramMessenger/TinyASR/resolve/$TINYLID_PINNED_COMMIT/models/$TINYLID_FILENAME"
    const val TINYLID_EXACT_BYTES = 3_877_996L
    const val TINYLID_SHA256 = "40237963d6012b31ac8a62a3efe887f0a1a1a07ed6dd99bf0b3e48b739029876"
    const val TINYLID_MAX_DECOMPRESSED_BYTES = 16 * 1024 * 1024 // 16 MB safety bound

    const val MIN_SPOKEN_LANGUAGES = 2
    const val MAX_SPOKEN_LANGUAGES = 8

    private val isoLangTokenRegex = Regex("^[a-z]{2,3}$")

    /**
     * Normalize language code (trim, lowercase, `_` -> `-`, map legacy ISO codes like `iw` -> `he`).
     */
    fun normalizeLangCode(raw: String): String {
        val clean = raw.trim().replace('_', '-').lowercase()
        if (clean.isEmpty()) return ""
        val parts = clean.split('-')
        val base = when (parts[0]) {
            "iw" -> "he"
            "in" -> "id"
            "ji" -> "yi"
            "fil" -> "tl"
            else -> parts[0]
        }
        return if (parts.size == 1) base else (listOf(base) + parts.drop(1)).joinToString("-")
    }

    /**
     * Base language subtag after normalization (e.g. `pt-BR` -> `pt`, `iw-IL` -> `he`).
     */
    fun baseLangCode(raw: String): String {
        val norm = normalizeLangCode(raw)
        return norm.substringBefore('-')
    }

    /**
     * Check whether a pack/detector language list supports `candidate` using normalized code or base subtag.
     */
    fun supportsLanguageCode(supportedLangs: Collection<String>, candidate: String): Boolean {
        val normCand = normalizeLangCode(candidate)
        if (normCand.isEmpty() || normCand == "auto") return false
        val baseCand = baseLangCode(normCand)
        return supportedLangs.any { raw ->
            val normSup = normalizeLangCode(raw)
            val baseSup = baseLangCode(normSup)
            normSup == normCand ||
                baseSup == normCand ||
                normSup == baseCand ||
                (baseCand == baseSup && !normCand.contains('-'))
        }
    }

    /**
     * Resolve exact model language string inside `modelLangs` for a requested code (e.g. `iw` -> `he`).
     */
    fun matchModelLanguageCode(modelLangs: List<String>, requested: String): String? {
        val normReq = normalizeLangCode(requested)
        if (normReq.isEmpty() || normReq == "auto") return null
        val baseReq = baseLangCode(normReq)
        // 1) Exact normalized match
        modelLangs.firstOrNull { normalizeLangCode(it) == normReq }?.let { return it }
        // 2) Exact base match against plain model code
        modelLangs.firstOrNull { normalizeLangCode(it) == baseReq }?.let { return it }
        // 3) Match model variant whose base matches requested base
        modelLangs.firstOrNull { baseLangCode(it) == baseReq }?.let { return it }
        // 4) Special aliases (Norwegian no <-> nb)
        if (baseReq == "no") {
            modelLangs.firstOrNull { baseLangCode(it) == "nb" }?.let { return it }
        }
        return null
    }

    /**
     * Parse catalog TinyASR pack filenames of the form `<lang1>-<lang2>-....tzf.gz` (case-insensitive)
     * without decompressing the file. Returns null for non-pack or malformed filenames (e.g. `tinylid.bin.gz`,
     * `silero_vad.onnx.gz`, `model.tzf.gz`, `en--de.tzf.gz`, `123.tzf.gz`).
     */
    fun parsePackFilenameLangs(filename: String): List<String>? {
        val baseName = filename.trim().substringAfterLast('/').substringAfterLast('\\')
        if (baseName.isEmpty()) return null
        val lower = baseName.lowercase()
        if (!lower.endsWith(".tzf.gz")) return null
        val stem = lower.removeSuffix(".tzf.gz")
        if (stem.isEmpty() || stem.startsWith('-') || stem.endsWith('-')) return null

        val rawTokens = stem.split('-')
        if (rawTokens.isEmpty()) return null
        val seen = LinkedHashSet<String>()
        for (tok in rawTokens) {
            if (!isoLangTokenRegex.matches(tok)) return null
            // Reject common non-language words that happen to be 2–3 letters
            if (tok in NON_LANGUAGE_STEMS) return null
            seen.add(normalizeLangCode(tok))
        }
        return if (seen.isEmpty()) null else seen.toList()
    }

    private val NON_LANGUAGE_STEMS = setOf("asr", "lid", "vad", "tzf", "bin", "tmp", "bak", "old", "new", "foo", "bar")

    data class CompanionPack(
        val id: String,
        val filename: String,
        val langs: List<String>,
    )

    data class PackRoute(
        val lang: String,
        val ownerPack: Int, // 0 = active pack, 1.. = selected companion index + 1
        val packId: String,
    )

    data class PlannedPackRoutes(
        val routes: List<PackRoute>,
        val selectedCompanions: List<CompanionPack>,
    ) {
        val coveredLanguages: List<String> get() = routes.map { it.lang }
    }

    /**
     * Pure, deterministic multi-pack routing planner.
     *
     * Rules:
     * - When `allowed` has < 2 languages (single-language hint or single-language list):
     *   NEVER load companion packs (`selectedCompanions` is always empty).
     * - When `allowed` has 2+ languages:
     *   1. Active pack (index 0) ALWAYS owns every language in `allowed` that it supports.
     *   2. While uncovered languages remain and `1 + selectedCompanions.size < maxPacks`, greedily
     *      pick the companion covering the MOST currently uncovered languages; tie-break by earliest
     *      uncovered language index in `allowed`, then deterministic filename order.
     *   3. Return `(lang, ownerPack)` routes strictly in the user's `allowed` order so `routes[0]`
     *      is always the user's preferred fallback for short clips.
     */
    fun planPackRoutes(
        activeLangs: List<String>,
        companions: List<CompanionPack>,
        allowed: List<String>,
        hint: String? = null,
        maxPacks: Int = MAX_LOADED_PACKS,
        activeId: String = "active",
    ): PlannedPackRoutes {
        val normActive = activeLangs.map { normalizeLangCode(it) }.filter { it.isNotEmpty() }.distinct()
        val normAllowed = allowed
            .map { normalizeLangCode(it) }
            .filter { it.isNotEmpty() && it != "auto" }
            .distinct()
        val normHint = hint?.let { normalizeLangCode(it) }.orEmpty().takeIf { it.isNotEmpty() && it != "auto" }

        // Single-language mode: NEVER load companion packs
        if (normAllowed.size < 2) {
            val singleTarget = normAllowed.firstOrNull() ?: normHint
            val routes = when {
                singleTarget != null && supportsLanguageCode(normActive, singleTarget) ->
                    listOf(PackRoute(singleTarget, ownerPack = 0, packId = activeId))
                singleTarget != null -> emptyList()
                else -> normActive.map { PackRoute(it, ownerPack = 0, packId = activeId) }
            }
            return PlannedPackRoutes(routes = routes, selectedCompanions = emptyList())
        }

        val cappedMax = maxPacks.coerceAtLeast(1)
        val ownerByLang = HashMap<String, Pair<Int, String>>()

        // 1) Active pack ALWAYS owns every language in `allowed` that it supports
        for (lang in normAllowed) {
            if (supportsLanguageCode(normActive, lang)) {
                ownerByLang[lang] = 0 to activeId
            }
        }

        // Deterministic sort of candidate companions by filename
        val remaining = companions
            .filter { it.langs.isNotEmpty() }
            .sortedWith(compareBy<CompanionPack>({ it.filename.lowercase() }, { it.filename }, { it.id }))
            .toMutableList()

        val selected = mutableListOf<CompanionPack>()
        val allowedIndex = normAllowed.withIndex().associate { (idx, l) -> l to idx }

        // 2) Greedy set-cover for uncovered languages while total packs < maxPacks
        while (1 + selected.size < cappedMax) {
            val uncovered = normAllowed.filter { it !in ownerByLang }
            if (uncovered.isEmpty() || remaining.isEmpty()) break

            var bestIdx = -1
            var bestCoverCount = 0
            var bestEarliestAllowed = Int.MAX_VALUE

            for (i in remaining.indices) {
                val comp = remaining[i]
                var count = 0
                var earliest = Int.MAX_VALUE
                for (u in uncovered) {
                    if (supportsLanguageCode(comp.langs, u)) {
                        count++
                        val pos = allowedIndex[u] ?: Int.MAX_VALUE
                        if (pos < earliest) earliest = pos
                    }
                }
                if (count == 0) continue
                val better = count > bestCoverCount ||
                    (count == bestCoverCount && earliest < bestEarliestAllowed)
                if (better) {
                    bestIdx = i
                    bestCoverCount = count
                    bestEarliestAllowed = earliest
                }
            }

            if (bestIdx < 0) break
            val chosen = remaining.removeAt(bestIdx)
            selected.add(chosen)
            val packIndex = selected.size // 1..maxPacks-1
            for (u in uncovered) {
                if (supportsLanguageCode(chosen.langs, u)) {
                    ownerByLang[u] = packIndex to chosen.id
                }
            }
        }

        // 3) Return routes strictly in the user's `allowed` order
        val routes = normAllowed.mapNotNull { lang ->
            ownerByLang[lang]?.let { (ownerIdx, packId) ->
                PackRoute(lang = lang, ownerPack = ownerIdx, packId = packId)
            }
        }
        return PlannedPackRoutes(routes = routes, selectedCompanions = selected)
    }

    /**
     * Build sorted CompanionPack descriptors from raw directory filenames (pure helper for directory scanning & tests).
     */
    fun discoverCompanionPacksFromFilenames(
        filenames: Collection<String>,
        excludeFilename: String? = null,
    ): List<CompanionPack> {
        val excl = excludeFilename?.lowercase()
        return filenames.mapNotNull { name ->
            if (excl != null && name.lowercase() == excl) return@mapNotNull null
            val langs = parsePackFilenameLangs(name) ?: return@mapNotNull null
            CompanionPack(id = name, filename = name, langs = langs)
        }.sortedWith(compareBy({ it.filename.lowercase() }, { it.filename }))
    }

    /**
     * Verify exact size & SHA-256 digest of `tinylid.bin.gz`.
     */
    fun verifyTinyLidFile(file: File): Boolean {
        if (!file.isFile || file.length() != TINYLID_EXACT_BYTES) return false
        return sha256Hex(file).equals(TINYLID_SHA256, ignoreCase = true)
    }

    fun sha256Hex(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        BufferedInputStream(file.inputStream()).use { inp ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = inp.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /**
     * Bounded gunzip (defaults to 16 MB cap) for reading `tinylid.bin.gz` safely.
     */
    fun gunzipBounded(file: File, maxBytes: Int = TINYLID_MAX_DECOMPRESSED_BYTES): ByteArray {
        val out = ByteArrayOutputStream()
        val buf = ByteArray(32 * 1024)
        var total = 0
        GZIPInputStream(BufferedInputStream(file.inputStream())).use { gis ->
            while (true) {
                val n = gis.read(buf)
                if (n <= 0) break
                total += n
                if (total > maxBytes) {
                    throw IllegalStateException("Decompressed tinylid.bin.gz exceeded $maxBytes byte safety limit.")
                }
                out.write(buf, 0, n)
            }
        }
        val bytes = out.toByteArray()
        if (bytes.isEmpty()) throw IllegalStateException("Decompressed tinylid.bin.gz is empty.")
        return bytes
    }

    /**
     * Readiness summary mirrored in UI/settings so home status & readiness checks account for companion packs + tinylid.bin.gz.
     */
    data class TinyAsrReadiness(
        val activePackId: String,
        val routes: List<PackRoute>,
        val selectedCompanions: List<CompanionPack>,
        val coveredLanguages: List<String>,
        val uncoveredLanguages: List<String>,
        val requiresLid: Boolean,
        val lidInstalled: Boolean,
        val isReady: Boolean,
        val statusDisplay: String,
    )

    fun evaluateReadiness(
        activePackId: String,
        activeLangs: List<String>,
        installedCompanions: List<CompanionPack>,
        allowedLanguages: List<String>,
        hint: String? = null,
        lidInstalled: Boolean,
        uiLangCode: String = "en",
        maxPacks: Int = MAX_LOADED_PACKS,
    ): TinyAsrReadiness {
        val planned = planPackRoutes(
            activeLangs = activeLangs,
            companions = installedCompanions,
            allowed = allowedLanguages,
            hint = hint,
            maxPacks = maxPacks,
            activeId = activePackId,
        )
        val covered = planned.coveredLanguages
        val normAllowed = allowedLanguages.map { normalizeLangCode(it) }.filter { it.isNotEmpty() && it != "auto" }.distinct()
        val uncovered = if (normAllowed.size >= 2) normAllowed.filter { it !in covered } else emptyList()
        val requiresLid = covered.size >= 2
        val isReady = covered.isNotEmpty() && (!requiresLid || lidInstalled)
        val langNames = covered.map { code ->
            val info = LanguageCatalog.find(code)
            LanguageCatalog.displayName(info, uiLangCode)
        }
        val display = if (langNames.isEmpty()) {
            "TinyASR"
        } else {
            "TinyASR · ${langNames.joinToString(", ")}"
        }
        return TinyAsrReadiness(
            activePackId = activePackId,
            routes = planned.routes,
            selectedCompanions = planned.selectedCompanions,
            coveredLanguages = covered,
            uncoveredLanguages = uncovered,
            requiresLid = requiresLid,
            lidInstalled = lidInstalled,
            isReady = isReady,
            statusDisplay = display,
        )
    }

    /**
     * Build ordered initial "Languages I speak" list (2–8 languages) preserving any previous single-language choice
     * or device locale as index 0 for short-clip fallback.
     */
    fun defaultSpokenLanguages(previousChoice: String?, deviceLocaleLang: String): List<String> {
        val first = listOf(previousChoice, deviceLocaleLang, "en")
            .mapNotNull { it?.let(::normalizeLangCode) }
            .firstOrNull { it.isNotEmpty() && it != "auto" && it in TINYASR_SELECTABLE_LANG_CODES }
            ?: "en"
        val second = if (first == "en") "sk" else "en"
        return listOf(first, second)
    }

    /**
     * Trim leading and trailing low-energy silence frames (10 ms @ 16 kHz) so short-clip duration checks
     * measure actual speech rather than dead air.
     */
    fun trimSilence(samples: FloatArray, threshold: Float = 0.008f): FloatArray {
        if (samples.isEmpty()) return samples
        var start = 0
        while (start < samples.size && abs(samples[start]) < threshold) start++
        if (start >= samples.size) return FloatArray(0)
        var end = samples.size - 1
        while (end > start && abs(samples[end]) < threshold) end--
        return samples.copyOfRange(start, end + 1)
    }

    val TINYASR_SELECTABLE_LANG_CODES: List<String> = listOf(
        "sk", "en", "cs", "de", "pl", "es", "fr", "it", "pt", "ru", "uk",
        "hu", "nl", "sv", "no", "da", "fi", "et", "hr", "sr", "sl", "bg",
        "ro", "el", "tr", "vi", "zh", "ja", "ko", "ar", "hi", "id", "th", "he", "fa", "lt", "lv",
    )
}

/** Thrown when 2+ TinyASR languages are active and `tinylid.bin.gz` is missing or corrupt (fail-closed). */
class TinyLidUnavailableException(message: String, val missingFile: Boolean = false) : IllegalStateException(message)

/**
 * Abstraction over `tinyasr::lid::Model` so `RestrictedLidDetector` can run identically
 * against native `TinyAsrBridge` on Android and mock backends in JVM unit tests.
 */
interface LidModelBackend {
    fun languages(): List<String>
    fun detect(samples: FloatArray, candidates: List<String>, minSpeechSamples: Int): String?
    fun close()
}

/**
 * Enforces the strict restricted-LID + short-clip + fail-closed policy:
 * - Verifies every candidate in `candidates` is supported by `backend.languages()` (with `iw` -> `he`).
 * - Maintains `previous`, initialized to `candidates[0]` (the user's primary language).
 * - Only runs `backend.detect()` when trimmed speech is at least 300 ms (`4800` samples @ 16 kHz);
 *   otherwise returns `previous`.
 * - Double-checks that any returned code is strictly in `candidates`, updates `previous`, and returns it.
 */
class RestrictedLidDetector(
    private val backend: LidModelBackend,
    rawCandidates: List<String>,
    private val minSpeechSamples: Int = TinyAsrRoutePlanner.MIN_LID_SPEECH_SAMPLES,
) {
    val candidates: List<String> = rawCandidates
        .map { TinyAsrRoutePlanner.normalizeLangCode(it) }
        .filter { it.isNotEmpty() && it != "auto" }
        .distinct()

    var previous: String
        private set

    init {
        if (candidates.size < 2) {
            throw IllegalArgumentException("RestrictedLidDetector requires at least 2 candidate languages.")
        }
        val supported = backend.languages().map { TinyAsrRoutePlanner.normalizeLangCode(it) }
        if (supported.isEmpty()) {
            throw TinyLidUnavailableException("TinyLID model returned no supported languages (corrupt detector).")
        }
        val unsupported = candidates.filter { cand -> !TinyAsrRoutePlanner.supportsLanguageCode(supported, cand) }
        if (unsupported.isNotEmpty()) {
            throw TinyLidUnavailableException(
                "TinyLID detector does not support candidate language(s): ${unsupported.joinToString(", ")}",
            )
        }
        previous = candidates.first()
    }

    fun detect(samples: FloatArray): String {
        val trimmed = TinyAsrRoutePlanner.trimSilence(samples)
        if (trimmed.size < minSpeechSamples) {
            return previous
        }
        val rawDetected = backend.detect(trimmed, candidates, minSpeechSamples) ?: return previous
        val normDetected = TinyAsrRoutePlanner.normalizeLangCode(rawDetected)
        val matched = candidates.firstOrNull { cand ->
            cand == normDetected || TinyAsrRoutePlanner.baseLangCode(cand) == TinyAsrRoutePlanner.baseLangCode(normDetected)
        }
        if (matched != null) {
            previous = matched
            return matched
        }
        // Fail safe to previous (strictly within `candidates`, never returning an unlisted language!)
        return previous
    }

    fun close() {
        backend.close()
    }
}
