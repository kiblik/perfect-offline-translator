package app.offlinetranslator.engine

import android.util.Log

/**
 * JNI bridge to Telegram's Apache-2.0 open-source TinyASR & TinyLID native Rust library (libtinyasr_jni.so).
 * Provides 30–38 MB INT4 Zipformer offline speech recognition across 75 languages + 3.7 MB 78-language spoken LID.
 */
object TinyAsrBridge {
    private const val TAG = "TinyAsrBridge"

    val isAvailable: Boolean = try {
        System.loadLibrary("tinyasr_jni")
        true
    } catch (t: Throwable) {
        try {
            Log.w(TAG, "libtinyasr_jni unavailable in this environment: ${t.message}")
        } catch (_: Throwable) {
        }
        false
    }

    @JvmStatic
    external fun nativeLoadModel(asrPath: String, vadPath: String, threads: Int): Long

    @JvmStatic
    external fun nativeFreeModel(handle: Long)

    @JvmStatic
    external fun nativeGetLanguages(handle: Long): String

    @JvmStatic
    external fun nativeTranscribe(handle: Long, lang: String, samples: FloatArray, beam: Int): String

    @JvmStatic
    external fun nativeLoadLid(lidPath: String, vadPath: String, threads: Int): Long

    @JvmStatic
    external fun nativeFreeLid(handle: Long)

    @JvmStatic
    external fun nativeDetectLang(handle: Long, samples: FloatArray, candidates: String): String

    private val tokenObjRegex = Regex("""\{[^{}]*"text"\s*:\s*"((?:\\.|[^"\\])*)"[^{}]*\}""")
    private val joinTrueRegex = Regex(""""join"\s*:\s*true""")

    private fun unescapeJsonString(s: String): String {
        if (!s.contains('\\')) return s
        val out = StringBuilder(s.length)
        var i = 0
        while (i < s.length) {
            val ch = s[i]
            if (ch == '\\' && i + 1 < s.length) {
                when (val nxt = s[i + 1]) {
                    '"' -> { out.append('"'); i += 2 }
                    '\\' -> { out.append('\\'); i += 2 }
                    '/' -> { out.append('/'); i += 2 }
                    'n' -> { out.append('\n'); i += 2 }
                    'r' -> { out.append('\r'); i += 2 }
                    't' -> { out.append('\t'); i += 2 }
                    'u' -> {
                        if (i + 5 < s.length) {
                            val code = s.substring(i + 2, i + 6).toIntOrNull(16)
                            if (code != null) {
                                out.append(code.toChar())
                                i += 6
                            } else {
                                out.append(ch); i++
                            }
                        } else {
                            out.append(ch); i++
                        }
                    }
                    else -> { out.append(nxt); i += 2 }
                }
            } else {
                out.append(ch)
                i++
            }
        }
        return out.toString()
    }

    /**
     * Parse the concatenated JSON arrays emitted by tinyasr_file_next() into clean punctuated text.
     * Pure Kotlin parser (zero Android org.json dependency so JVM unit tests run identically).
     */
    internal fun parseTranscriptJson(rawJson: String): String {
        val trimmed = rawJson.trim()
        if (trimmed.isEmpty() || trimmed == "[]") return ""
        val sb = StringBuilder()
        for (m in tokenObjRegex.findAll(trimmed)) {
            val token = unescapeJsonString(m.groupValues[1])
            if (token.isEmpty()) continue
            val join = joinTrueRegex.containsMatchIn(m.value)
            if (sb.isNotEmpty() && !join && !token.startsWith("\n") && !sb.endsWith("\n") && !sb.endsWith(" ")) {
                sb.append(' ')
            }
            sb.append(token)
        }
        return sb.toString()
            .replace(Regex("[ \\t]+"), " ")
            .replace(Regex(" ?\\n ?"), "\n")
            .trim()
    }

    /**
     * Map our app language code (e.g. "sk", "pt-BR", "zh-TW") or TinyLID output to one exact language code
     * supported by the loaded TinyASR .tzf model.
     */
    internal fun pickModelLanguage(
        modelLangs: List<String>,
        langHint: String,
        detectedByLid: String? = null,
    ): String {
        if (modelLangs.isEmpty()) return "en"
        fun match(code: String?): String? {
            if (code.isNullOrBlank() || code.equals("auto", ignoreCase = true)) return null
            val clean = code.trim()
            modelLangs.firstOrNull { it.equals(clean, ignoreCase = true) }?.let { return it }
            val base = clean.substringBefore('-').substringBefore('_').lowercase()
            if (base == "fil") {
                modelLangs.firstOrNull { it.equals("tl", ignoreCase = true) || it.equals("fil", ignoreCase = true) }?.let { return it }
            }
            if (base == "no") {
                modelLangs.firstOrNull { it.equals("nb", ignoreCase = true) || it.equals("no", ignoreCase = true) }?.let { return it }
            }
            modelLangs.firstOrNull { it.equals(base, ignoreCase = true) }?.let { return it }
            modelLangs.firstOrNull { it.substringBefore('-').equals(base, ignoreCase = true) }?.let { return it }
            return null
        }
        return match(langHint) ?: match(detectedByLid) ?: modelLangs.first()
    }
}
