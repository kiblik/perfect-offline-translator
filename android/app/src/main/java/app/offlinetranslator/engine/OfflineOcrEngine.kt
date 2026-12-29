package app.offlinetranslator.engine

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.pdf.PdfRenderer
import android.media.ExifInterface
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.util.Log
import androidx.core.content.ContextCompat
import com.googlecode.tesseract.android.TessBaseAPI
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import kotlin.coroutines.coroutineContext
import kotlin.math.pow
import kotlin.math.roundToInt

data class OcrScanResult(
    val text: String,
    val detectedLang: String,
    val confidence: Float,
    val tessLangs: String,
    val durationMs: Long,
)

/**
 * 100% offline, open-source Tesseract 5 OCR engine for scanned / image-only PDFs and photos.
 * Uses compact tessdata_fast language packs (~1.5–4 MB each) with zero Google Play Services dependencies
 * (runs cleanly on GrapheneOS & de-Googled Android).
 */
class OfflineOcrEngine(private val context: Context) {
    private val tag = "OfflineOcrEngine"
    val ocrRootDir: File = File(context.filesDir, "ocr").apply { mkdirs() }
    val tessDataDir: File = File(ocrRootDir, "tessdata").apply { mkdirs() }
    private val neuralOcr = NeuralOcrEngine(context)
    private val ocrMutex = Mutex()

    companion object {
        private const val TESSDATA_BASE = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"
        private const val TESSDATA_RAW_BASE = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main"
        private const val BUNDLED_ASSETS_DIR = "tessdata"
        private const val MAX_RENDER_PX = 2048
        private const val MIN_OCR_LONG_EDGE_PX = 900
        private const val TARGET_UPSCALED_LONG_EDGE_PX = 1100

        /** Map our 55 language codes to official Tesseract tessdata_fast codes. */
        val langToTessCode: Map<String, String> = mapOf(
            "en" to "eng",
            "sk" to "slk",
            "cs" to "ces",
            "de" to "deu",
            "fr" to "fra",
            "fr-CA" to "fra",
            "es" to "spa",
            "es-MX" to "spa",
            "it" to "ita",
            "pl" to "pol",
            "hu" to "hun",
            "uk" to "ukr",
            "ru" to "rus",
            "pt" to "por",
            "pt-BR" to "por",
            "nl" to "nld",
            "sv" to "swe",
            "no" to "nor",
            "da" to "dan",
            "fi" to "fin",
            "ro" to "ron",
            "bg" to "bul",
            "hr" to "hrv",
            "sr" to "srp_latn",
            "sl" to "slv",
            "el" to "ell",
            "tr" to "tur",
            "lt" to "lit",
            "lv" to "lav",
            "et" to "est",
            "ca" to "cat",
            "is" to "isl",
            "ar" to "ara",
            "ar-EG" to "ara",
            "he" to "heb",
            "fa" to "fas",
            "zh" to "chi_sim",
            "zh-TW" to "chi_tra",
            "ja" to "jpn",
            "ko" to "kor",
            "vi" to "vie",
            "th" to "tha",
            "id" to "ind",
            "fil" to "tgl",
            "hi" to "hin",
            "bn" to "ben",
            "ur" to "urd",
            "ta" to "tam",
            "te" to "tel",
            "mr" to "mar",
            "gu" to "guj",
            "kn" to "kan",
            "ml" to "mal",
            "pa" to "pan",
            "sw" to "swa",
        )

        fun toTessCode(langCode: String): String {
            val clean = langCode.trim()
            if (clean.isBlank() || clean == "auto") return "eng"
            langToTessCode[clean]?.let { return it }
            langToTessCode[clean.substringBefore('-').lowercase()]?.let { return it }
            return "eng"
        }

        fun tessDataUrl(tessCode: String): String = "$TESSDATA_BASE/$tessCode.traineddata"

        /** Direct raw.githubusercontent.com first (no redirect), falling back to github.com/raw/main. */
        fun tessDataMirrorUrls(tessCode: String): List<String> = listOf(
            "$TESSDATA_RAW_BASE/$tessCode.traineddata",
            "$TESSDATA_BASE/$tessCode.traineddata",
        )

        /**
         * Build an ordered list of Tesseract language codes (capped at 4) for fast offline OCR:
         * explicit source language + English, or in auto mode device language + English + up to 2 extra installed packs.
         */
        internal fun buildAutoTessLangList(
            langHint: String,
            deviceLang: String,
            installed: Set<String>,
            targetLang: String = "",
        ): List<String> {
            val wanted = linkedSetOf<String>()
            if (langHint.isNotBlank() && langHint != "auto") {
                wanted += toTessCode(langHint)
                wanted += "eng"
            } else {
                // Put diacritic-rich user languages (device locale / target language / installed non-eng)
                // BEFORE ASCII-only "eng" so Tesseract 5 LSTM preserves native diacritics on stylized fonts
                // while keeping full English recognition via "+eng".
                val deviceTess = toTessCode(deviceLang)
                if (deviceTess != "eng") wanted += deviceTess
                val targetTess = toTessCode(targetLang)
                if (targetLang.isNotBlank() && targetLang != "auto" && targetTess != "eng") {
                    wanted += targetTess
                }
                for (extra in installed.sorted()) {
                    if (extra != "eng" && extra != "osd" && extra !in wanted && wanted.size < 3) {
                        wanted += extra
                    }
                }
                wanted += "eng"
            }
            return wanted.toList().take(4)
        }
    }

    /**
     * Copy any offline tessdata packs bundled inside APK assets/tessdata/ (e.g. eng + slk) into filesDir
     * so offline OCR works immediately even when the device is 100% air-gapped (GrapheneOS Network revoked).
     */
    fun ensureBundledTessData() {
        runCatching { neuralOcr.ensureBundledModels() }
        val assetNames = try {
            context.assets.list(BUNDLED_ASSETS_DIR)
        } catch (_: Throwable) {
            null
        } ?: return
        tessDataDir.mkdirs()
        for (name in assetNames) {
            if (!name.endsWith(".traineddata")) continue
            val dest = File(tessDataDir, name)
            if (dest.isFile && dest.length() > 100_000L) continue
            val tmp = File(tessDataDir, "$name.bundled.tmp")
            try {
                context.assets.open("$BUNDLED_ASSETS_DIR/$name").use { inp ->
                    FileOutputStream(tmp).use { out -> inp.copyTo(out) }
                }
                if (tmp.length() > 100_000L) {
                    if (dest.exists()) dest.delete()
                    if (!tmp.renameTo(dest)) {
                        tmp.copyTo(dest, overwrite = true)
                        tmp.delete()
                    }
                } else {
                    tmp.delete()
                }
            } catch (t: Throwable) {
                tmp.delete()
                Log.w(tag, "Could not unpack bundled OCR pack $name: ${t.message}")
            }
        }
    }

    fun hasOsInternetPermission(): Boolean = try {
        ContextCompat.checkSelfPermission(context, Manifest.permission.INTERNET) == PackageManager.PERMISSION_GRANTED
    } catch (_: Throwable) {
        true
    }

    fun listInstalledTessCodes(): Set<String> {
        ensureBundledTessData()
        return tessDataDir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".traineddata") && it.length() > 100_000L }
            ?.map { it.name.removeSuffix(".traineddata") }
            ?.toSet()
            ?: emptySet()
    }

    fun firstRunTessCodes(appLangCode: String): List<String> {
        val out = linkedSetOf<String>()
        val primary = toTessCode(appLangCode)
        if (primary != "eng") out += primary
        out += "eng"
        return out.toList()
    }

    suspend fun ensureTessData(tessCode: String): File = withContext(Dispatchers.IO) {
        val safeCode = tessCode.replace(Regex("[^a-zA-Z0-9_]"), "")
        if (safeCode.isBlank()) error("Invalid OCR language code.")
        ensureBundledTessData()
        val dest = File(tessDataDir, "$safeCode.traineddata")
        if (dest.isFile && dest.length() > 100_000L) return@withContext dest

        NetworkGuard.assertNetworkAllowed("OCR language pack download ($safeCode)")
        if (!hasOsInternetPermission()) {
            error("OS Network permission is revoked — cannot download OCR pack ($safeCode).")
        }

        var lastError: Throwable? = null
        for (mirrorUrl in tessDataMirrorUrls(safeCode)) {
            val tmp = File(tessDataDir, "$safeCode.traineddata.part")
            var conn: HttpURLConnection? = null
            try {
                var urlStr = mirrorUrl
                var redirects = 0
                while (true) {
                    val parsed = URL(urlStr)
                    if (!parsed.protocol.equals("https", ignoreCase = true)) {
                        error("OCR download requires HTTPS.")
                    }
                    conn = (parsed.openConnection() as HttpURLConnection).apply {
                        connectTimeout = 15_000
                        readTimeout = 30_000
                        instanceFollowRedirects = false
                        setRequestProperty("User-Agent", "PerfectOfflineTranslator-Android/1.6")
                    }
                    val code = conn.responseCode
                    if (code in 301..308) {
                        val loc = conn.getHeaderField("Location") ?: break
                        conn.disconnect()
                        urlStr = URL(URL(urlStr), loc).toString()
                        if (++redirects > 10) error("Too many redirects downloading OCR pack.")
                    } else {
                        break
                    }
                }
                val rc = conn.responseCode
                if (rc !in 200..299) {
                    error("OCR pack download failed for $safeCode (HTTP $rc).")
                }
                var written = 0L
                val maxBytes = 40L * 1024L * 1024L // 40 MB safety cap per tessdata file
                conn.inputStream.use { inp ->
                    FileOutputStream(tmp).use { out ->
                        val buf = ByteArray(64 * 1024)
                        while (coroutineContext.isActive) {
                            val n = inp.read(buf)
                            if (n <= 0) break
                            written += n
                            if (written > maxBytes) error("OCR pack exceeded safety size limit.")
                            out.write(buf, 0, n)
                        }
                    }
                }
                if (!coroutineContext.isActive) {
                    tmp.delete()
                    error("OCR download cancelled.")
                }
                if (written < 100_000L) {
                    tmp.delete()
                    error("Downloaded OCR pack $safeCode looks truncated ($written bytes).")
                }
                if (dest.exists()) dest.delete()
                if (!tmp.renameTo(dest)) {
                    tmp.copyTo(dest, overwrite = true)
                    tmp.delete()
                }
                return@withContext dest
            } catch (t: Throwable) {
                tmp.delete()
                if (t is kotlinx.coroutines.CancellationException) throw t
                lastError = t
                Log.w(tag, "Mirror failed for tessdata $safeCode ($mirrorUrl): ${t.message}")
            } finally {
                try {
                    conn?.disconnect()
                } catch (_: Throwable) {
                }
            }
        }
        throw (lastError ?: IllegalStateException("OCR pack download failed for $safeCode."))
    }

    /**
     * Resolve Tesseract multi-language string (e.g. "slk+eng") and download missing tiny packs if network is allowed.
     */
    private suspend fun resolveOcrLangString(langHint: String, targetLang: String = ""): String {
        val installed = listInstalledTessCodes()
        val wanted = buildAutoTessLangList(langHint, java.util.Locale.getDefault().language, installed, targetLang)
        val canDownload = !NetworkGuard.isLockedDown() && hasOsInternetPermission()

        val ready = mutableListOf<String>()
        for (code in wanted) {
            if (code in installed) {
                ready += code
            } else if (canDownload) {
                try {
                    ensureTessData(code)
                    ready += code
                } catch (t: Throwable) {
                    Log.w(tag, "Could not fetch tessdata $code: ${t.message}")
                }
            }
        }
        if (ready.isEmpty()) {
            // Fall back to any installed/bundled pack when completely offline
            val anyInstalled = listInstalledTessCodes()
            if (anyInstalled.isNotEmpty()) {
                val fallback = buildList {
                    if ("eng" in anyInstalled) add("eng")
                    for (c in anyInstalled.sorted()) {
                        if (c !in this && size < 2) add(c)
                    }
                }
                return fallback.joinToString("+")
            }
            error(
                when {
                    NetworkGuard.isLockedDown() ->
                        "Offline OCR pack missing while Network Lockdown is ON. Turn off Lockdown briefly to download ~3 MB Tesseract data."
                    !hasOsInternetPermission() ->
                        "OS Network permission is revoked and no OCR pack is installed. Temporarily allow Network in Android Settings once to fetch ~3 MB OCR data."
                    else ->
                        "Could not download offline OCR language pack (check internet once to fetch ~3 MB Tesseract data)."
                }
            )
        }
        return ready.joinToString("+")
    }

    internal data class OcrPassCandidate(
        val text: String,
        val meanConf: Float,
        val alnumChars: Int,
        val alnumRatio: Float,
        val score: Double,
        val passTag: String,
    )

    internal object ImagePrep {
        fun normalizeOcrText(raw: String): String =
            raw.replace("\r\n", "\n")
                .replace("\r", "\n")
                .replace(Regex("[ \\t]+\\n"), "\n")
                .replace(Regex("\\n{3,}"), "\n\n")
                .trim()

        fun countAlnum(s: String): Int {
            var n = 0
            for (ch in s) if (ch.isLetterOrDigit()) n++
            return n
        }

        fun scoreOcrText(text: String, meanConf: Float, passTag: String): OcrPassCandidate {
            val cleaned = normalizeOcrText(text)
            if (cleaned.isEmpty()) return OcrPassCandidate("", 0f, 0, 0f, 0.0, passTag)
            var alnum = 0
            var nonWs = 0
            for (ch in cleaned) {
                if (!ch.isWhitespace()) {
                    nonWs++
                    if (ch.isLetterOrDigit()) alnum++
                }
            }
            val ratio = if (nonWs > 0) alnum.toFloat() / nonWs.toFloat() else 0f
            val clampedConf = meanConf.coerceIn(0f, 100f)
            // Weight confidence super-linearly so crisp 80%+ text always beats low-conf noise soup
            val score = if (alnum >= 2) {
                alnum.toDouble() * (clampedConf / 100.0).pow(2.2) * ratio.toDouble().pow(1.5)
            } else {
                0.0
            }
            return OcrPassCandidate(cleaned, clampedConf, alnum, ratio, score, passTag)
        }

        /**
         * Filter out obvious graphical-border noise lines (e.g. 1-2 random low-confidence strokes on a card edge)
         * whenever the OCR result contains genuine high-confidence words.
         */
        fun filterScoredLines(lines: List<List<Pair<String, Float>>>, passTag: String): OcrPassCandidate {
            if (lines.isEmpty()) return OcrPassCandidate("", 0f, 0, 0f, 0.0, passTag)
            val hasRealLine = lines.any { line ->
                line.any { (w, c) -> countAlnum(w) >= 3 && c >= 60f }
            }
            val keptLines = mutableListOf<String>()
            var confSum = 0.0
            var confCount = 0
            for (line in lines) {
                val kept = if (hasRealLine) {
                    line.filter { (w, c) -> c >= 45f || (countAlnum(w) >= 3 && c >= 30f) }
                } else {
                    line.filter { (_, c) -> c >= 25f }
                }
                if (kept.isEmpty()) continue
                val lineAlnum = kept.sumOf { (w, _) -> countAlnum(w) }
                val avgConf = kept.sumOf { it.second.toDouble() } / kept.size
                if (hasRealLine && lineAlnum <= 2 && avgConf < 78.0) continue
                keptLines += kept.joinToString(" ") { it.first }
                for ((_, c) in kept) {
                    confSum += c.toDouble()
                    confCount++
                }
            }
            val meanConf = if (confCount > 0) (confSum / confCount).toFloat() else 0f
            return scoreOcrText(keptLines.joinToString("\n"), meanConf, passTag)
        }

        /** Memory-safe strip-based RGB/ARGB -> 1-bpp BT.601 grayscale conversion (blends alpha over white). */
        fun bitmapToGrayscale(bmp: Bitmap): ByteArray {
            val w = bmp.width
            val h = bmp.height
            val out = ByteArray(w * h)
            val stripH = 64.coerceAtMost(h)
            val rowBuf = IntArray(w * stripH)
            var y = 0
            while (y < h) {
                val rows = minOf(stripH, h - y)
                bmp.getPixels(rowBuf, 0, w, 0, y, w, rows)
                var dst = y * w
                val count = rows * w
                for (i in 0 until count) {
                    val px = rowBuf[i]
                    val a = (px ushr 24) and 0xFF
                    var r = (px ushr 16) and 0xFF
                    var g = (px ushr 8) and 0xFF
                    var b = px and 0xFF
                    if (a < 255) {
                        val invA = 255 - a
                        r = (r * a + 255 * invA) / 255
                        g = (g * a + 255 * invA) / 255
                        b = (b * a + 255 * invA) / 255
                    }
                    out[dst++] = (((77 * r + 150 * g + 29 * b) shr 8) and 0xFF).toByte()
                }
                y += rows
            }
            return out
        }

        fun meanLuminance(gray: ByteArray): Float {
            if (gray.isEmpty()) return 128f
            var sum = 0L
            for (b in gray) sum += (b.toInt() and 0xFF)
            return sum.toFloat() / gray.size.toFloat()
        }

        /** 1%..99% percentile contrast normalization on 1-bpp grayscale. */
        fun contrastStretch(gray: ByteArray): ByteArray {
            if (gray.isEmpty()) return gray
            val hist = IntArray(256)
            for (b in gray) hist[b.toInt() and 0xFF]++
            val cut = (gray.size * 0.01).toInt().coerceAtLeast(1)
            var lo = 0
            var acc = 0
            for (i in 0..255) {
                acc += hist[i]
                if (acc >= cut) {
                    lo = i
                    break
                }
            }
            var hi = 255
            acc = 0
            for (i in 255 downTo 0) {
                acc += hist[i]
                if (acc >= cut) {
                    hi = i
                    break
                }
            }
            if (hi - lo < 20) return gray.copyOf()
            val lut = ByteArray(256)
            val span = (hi - lo).toFloat()
            for (i in 0..255) {
                val v = when {
                    i <= lo -> 0
                    i >= hi -> 255
                    else -> (((i - lo) * 255f) / span).roundToInt().coerceIn(0, 255)
                }
                lut[i] = v.toByte()
            }
            return ByteArray(gray.size) { lut[gray[it].toInt() and 0xFF] }
        }

        /**
         * Fast CamScanner-style local illumination flattening:
         * estimates smooth local paper/background illumination via downscaled 5x5 max-envelope + 3x3 box blur,
         * then divides out shadows, dark desk borders, warm/beige paper tints, and colorful gradients while
         * keeping smooth anti-aliased ink for Tesseract 5 LSTM.
         */
        fun flattenIllumination(gray: ByteArray, w: Int, h: Int): ByteArray {
            if (w < 8 || h < 8 || gray.size != w * h) return gray.copyOf()
            val dsW = (w / 8).coerceIn(24, 256).coerceAtMost(w)
            val dsH = (h / 8).coerceIn(24, 256).coerceAtMost(h)
            val small = IntArray(dsW * dsH)
            for (sy in 0 until dsH) {
                val y0 = (sy * h) / dsH
                val y1 = (((sy + 1) * h) / dsH).coerceAtLeast(y0 + 1).coerceAtMost(h)
                for (sx in 0 until dsW) {
                    val x0 = (sx * w) / dsW
                    val x1 = (((sx + 1) * w) / dsW).coerceAtLeast(x0 + 1).coerceAtMost(w)
                    var sum = 0
                    var cnt = 0
                    for (yy in y0 until y1) {
                        val row = yy * w
                        for (xx in x0 until x1) {
                            sum += gray[row + xx].toInt() and 0xFF
                            cnt++
                        }
                    }
                    small[sy * dsW + sx] = if (cnt > 0) sum / cnt else 255
                }
            }
            // Separable 5x5 max filter (local bright background envelope)
            val maxH = IntArray(dsW * dsH)
            for (sy in 0 until dsH) {
                val row = sy * dsW
                for (sx in 0 until dsW) {
                    var mx = 0
                    val x0 = (sx - 2).coerceAtLeast(0)
                    val x1 = (sx + 2).coerceAtMost(dsW - 1)
                    for (xx in x0..x1) {
                        val v = small[row + xx]
                        if (v > mx) mx = v
                    }
                    maxH[row + sx] = mx
                }
            }
            val maxHV = IntArray(dsW * dsH)
            for (sy in 0 until dsH) {
                val y0 = (sy - 2).coerceAtLeast(0)
                val y1 = (sy + 2).coerceAtMost(dsH - 1)
                for (sx in 0 until dsW) {
                    var mx = 0
                    for (yy in y0..y1) {
                        val v = maxH[yy * dsW + sx]
                        if (v > mx) mx = v
                    }
                    maxHV[sy * dsW + sx] = mx
                }
            }
            // Separable 3x3 box blur for smooth local illumination surface
            val blurH = IntArray(dsW * dsH)
            for (sy in 0 until dsH) {
                val row = sy * dsW
                for (sx in 0 until dsW) {
                    val x0 = (sx - 1).coerceAtLeast(0)
                    val x1 = (sx + 1).coerceAtMost(dsW - 1)
                    var sum = 0
                    for (xx in x0..x1) sum += maxHV[row + xx]
                    blurH[row + sx] = sum / (x1 - x0 + 1)
                }
            }
            val bgSmall = IntArray(dsW * dsH)
            for (sy in 0 until dsH) {
                val y0 = (sy - 1).coerceAtLeast(0)
                val y1 = (sy + 1).coerceAtMost(dsH - 1)
                for (sx in 0 until dsW) {
                    var sum = 0
                    for (yy in y0..y1) sum += blurH[yy * dsW + sx]
                    bgSmall[sy * dsW + sx] = sum / (y1 - y0 + 1)
                }
            }
            // Bilinearly upsample bgSmall and divide out illumination
            val out = ByteArray(w * h)
            val scaleX = if (w > 1) (dsW - 1).toFloat() / (w - 1).toFloat() else 0f
            val scaleY = if (h > 1) (dsH - 1).toFloat() / (h - 1).toFloat() else 0f
            for (y in 0 until h) {
                val fy = y * scaleY
                val y0 = fy.toInt().coerceIn(0, dsH - 1)
                val y1 = (y0 + 1).coerceAtMost(dsH - 1)
                val wy = fy - y0
                val row0 = y0 * dsW
                val row1 = y1 * dsW
                val dstRow = y * w
                for (x in 0 until w) {
                    val fx = x * scaleX
                    val x0 = fx.toInt().coerceIn(0, dsW - 1)
                    val x1 = (x0 + 1).coerceAtMost(dsW - 1)
                    val wx = fx - x0
                    val top = bgSmall[row0 + x0] * (1f - wx) + bgSmall[row0 + x1] * wx
                    val bot = bgSmall[row1 + x0] * (1f - wx) + bgSmall[row1 + x1] * wx
                    val bv = (top * (1f - wy) + bot * wy).toInt()
                    val res = if (bv < 24) {
                        255
                    } else {
                        val gv = gray[dstRow + x].toInt() and 0xFF
                        val v = (gv * 255) / bv
                        when {
                            v >= 218 -> 255
                            v <= 65 -> 0
                            else -> ((v - 65) * 255) / (218 - 65)
                        }
                    }
                    out[dstRow + x] = res.toByte()
                }
            }
            return out
        }

        /** O(N) Bradley-Roth integral-image local adaptive binarization for extreme shadow / backlit rescue. */
        fun adaptiveBradleyThreshold(gray: ByteArray, w: Int, h: Int): ByteArray {
            val stride = w + 1
            val integral = LongArray(stride * (h + 1))
            for (y in 0 until h) {
                var rowSum = 0L
                val srcRow = y * w
                val prevIntRow = y * stride
                val curIntRow = (y + 1) * stride
                for (x in 0 until w) {
                    rowSum += (gray[srcRow + x].toInt() and 0xFF).toLong()
                    integral[curIntRow + x + 1] = integral[prevIntRow + x + 1] + rowSum
                }
            }
            val half = ((minOf(w, h) / 14).coerceIn(25, 75)) / 2
            val out = ByteArray(w * h)
            for (y in 0 until h) {
                val y1 = (y - half).coerceAtLeast(0)
                val y2 = (y + half + 1).coerceAtMost(h)
                val row1 = y1 * stride
                val row2 = y2 * stride
                val srcRow = y * w
                for (x in 0 until w) {
                    val x1 = (x - half).coerceAtLeast(0)
                    val x2 = (x + half + 1).coerceAtMost(w)
                    val cnt = (x2 - x1).toLong() * (y2 - y1).toLong()
                    val sum = integral[row2 + x2] - integral[row1 + x2] - integral[row2 + x1] + integral[row1 + x1]
                    val px = (gray[srcRow + x].toInt() and 0xFF).toLong()
                    out[srcRow + x] = if (px * cnt * 100L < sum * 86L) 0 else 255.toByte()
                }
            }
            return out
        }

        fun invertGray(gray: ByteArray): ByteArray =
            ByteArray(gray.size) { (255 - (gray[it].toInt() and 0xFF)).toByte() }

        fun downscaleGray(gray: ByteArray, w: Int, h: Int, targetMaxDim: Int): Triple<ByteArray, Int, Int> {
            val maxDim = maxOf(w, h)
            if (maxDim <= targetMaxDim || w < 2 || h < 2) return Triple(gray, w, h)
            val scale = targetMaxDim.toFloat() / maxDim.toFloat()
            val nw = (w * scale).roundToInt().coerceAtLeast(2)
            val nh = (h * scale).roundToInt().coerceAtLeast(2)
            val out = ByteArray(nw * nh)
            val sx = (w - 1).toFloat() / (nw - 1).toFloat()
            val sy = (h - 1).toFloat() / (nh - 1).toFloat()
            for (y in 0 until nh) {
                val fy = y * sy
                val y0 = fy.toInt().coerceIn(0, h - 1)
                val y1 = (y0 + 1).coerceAtMost(h - 1)
                val wy = fy - y0
                val r0 = y0 * w
                val r1 = y1 * w
                val dst = y * nw
                for (x in 0 until nw) {
                    val fx = x * sx
                    val x0 = fx.toInt().coerceIn(0, w - 1)
                    val x1 = (x0 + 1).coerceAtMost(w - 1)
                    val wx = fx - x0
                    val top = (gray[r0 + x0].toInt() and 0xFF) * (1f - wx) + (gray[r0 + x1].toInt() and 0xFF) * wx
                    val bot = (gray[r1 + x0].toInt() and 0xFF) * (1f - wx) + (gray[r1 + x1].toInt() and 0xFF) * wx
                    out[dst + x] = (top * (1f - wy) + bot * wy).roundToInt().coerceIn(0, 255).toByte()
                }
            }
            return Triple(out, nw, nh)
        }

        fun rotateGray90CW(gray: ByteArray, w: Int, h: Int): Triple<ByteArray, Int, Int> {
            val out = ByteArray(w * h)
            for (y in 0 until h) {
                val srcRow = y * w
                val dstX = h - 1 - y
                for (x in 0 until w) {
                    out[x * h + dstX] = gray[srcRow + x]
                }
            }
            return Triple(out, h, w)
        }

        fun rotateGray270CW(gray: ByteArray, w: Int, h: Int): Triple<ByteArray, Int, Int> {
            val out = ByteArray(w * h)
            for (y in 0 until h) {
                val srcRow = y * w
                for (x in 0 until w) {
                    out[(w - 1 - x) * h + y] = gray[srcRow + x]
                }
            }
            return Triple(out, h, w)
        }
    }

    private fun extractPassCandidate(
        api: TessBaseAPI,
        grayBytes: ByteArray,
        w: Int,
        h: Int,
        psm: Int,
        passTag: String,
    ): OcrPassCandidate {
        api.clear()
        api.pageSegMode = psm
        api.setImage(grayBytes, w, h, 1, w)
        val rawText = api.utF8Text.orEmpty()
        if (rawText.isBlank()) {
            return OcrPassCandidate("", 0f, 0, 0f, 0.0, passTag)
        }
        val lines = mutableListOf<MutableList<Pair<String, Float>>>()
        val iter = try {
            api.resultIterator
        } catch (_: Throwable) {
            null
        }
        if (iter != null) {
            try {
                iter.begin()
                var curLine = mutableListOf<Pair<String, Float>>()
                do {
                    val word = iter.getUTF8Text(TessBaseAPI.PageIteratorLevel.RIL_WORD)?.trim()
                    if (!word.isNullOrEmpty()) {
                        val atNewLine = iter.isAtBeginningOf(TessBaseAPI.PageIteratorLevel.RIL_TEXTLINE) ||
                            iter.isAtBeginningOf(TessBaseAPI.PageIteratorLevel.RIL_PARA)
                        if (atNewLine && curLine.isNotEmpty()) {
                            lines += curLine
                            curLine = mutableListOf()
                        }
                        val conf = iter.confidence(TessBaseAPI.PageIteratorLevel.RIL_WORD)
                        curLine += word to conf
                    }
                } while (iter.next(TessBaseAPI.PageIteratorLevel.RIL_WORD))
                if (curLine.isNotEmpty()) lines += curLine
            } catch (_: Throwable) {
                lines.clear()
            } finally {
                try {
                    iter.delete()
                } catch (_: Throwable) {
                }
            }
        }
        if (lines.isNotEmpty()) {
            val filtered = ImagePrep.filterScoredLines(lines, passTag)
            if (filtered.text.isNotEmpty()) return filtered
        }
        val meanConf = try {
            api.meanConfidence().toFloat()
        } catch (_: Throwable) {
            60f
        }
        return ImagePrep.scoreOcrText(rawText, meanConf, passTag)
    }

    private suspend fun runTesseractOnBitmap(bitmap: Bitmap, tessLang: String): String = ocrMutex.withLock {
        val t0 = System.currentTimeMillis()
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        val w = argb.width
        val h = argb.height
        val rawGray = try {
            ImagePrep.bitmapToGrayscale(argb)
        } finally {
            if (argb !== bitmap) argb.recycle()
        }
        val gray = ImagePrep.contrastStretch(rawGray)
        val flat = ImagePrep.flattenIllumination(gray, w, h)
        val meanLum = ImagePrep.meanLuminance(rawGray)

        val api = TessBaseAPI()
        try {
            val ok = api.init(ocrRootDir.absolutePath, tessLang, TessBaseAPI.OEM_LSTM_ONLY)
            if (!ok) {
                error("Failed to initialize offline Tesseract OCR ($tessLang).")
            }
            api.setVariable("user_defined_dpi", "300")

            var best = OcrPassCandidate("", 0f, 0, 0f, 0.0, "none")
            fun tryPass(buf: ByteArray, bw: Int, bh: Int, psm: Int, label: String): OcrPassCandidate {
                val cand = extractPassCandidate(api, buf, bw, bh, psm, label)
                if (cand.score > best.score || (best.text.isEmpty() && cand.text.isNotEmpty())) {
                    best = cand
                }
                return cand
            }

            // Pass 1: Illumination-flattened + PSM_AUTO (handles clean scans, shadowed book pages, & letters on desks)
            val p1 = tryPass(flat, w, h, TessBaseAPI.PageSegMode.PSM_AUTO, "flat_psm3")
            val strongDoc = p1.alnumChars >= 15 && p1.meanConf >= 72f && p1.alnumRatio >= 0.72f

            if (!strongDoc) {
                // Pass 2: Illumination-flattened + PSM_SINGLE_BLOCK (vouchers, cards, labels, short notices)
                val p2 = tryPass(flat, w, h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "flat_psm6")
                val strongCard = p2.alnumChars >= 8 && p2.meanConf >= 74f && p2.alnumRatio >= 0.78f

                if (!strongCard) {
                    // Pass 3: Illumination-flattened + PSM_SPARSE_TEXT (signs, packaging, scattered text on graphics)
                    tryPass(flat, w, h, TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT, "flat_psm11")

                    // Pass 4-5: Unflattened contrast-stretched grayscale (in case pastel ink was faint)
                    if (best.score < 12.0 || best.meanConf < 72f) {
                        tryPass(gray, w, h, TessBaseAPI.PageSegMode.PSM_AUTO, "gray_psm3")
                        tryPass(gray, w, h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "gray_psm6")
                    }
                }
            }

            // Pass 6: Dark-mode screens / white text on dark signs or packaging
            val alreadyStrong = best.alnumChars >= 8 && best.meanConf >= 75f && best.alnumRatio >= 0.78f
            if (!alreadyStrong && (meanLum < 125f || best.score < 6.0 || best.alnumChars < 4)) {
                val invFlat = ImagePrep.invertGray(flat)
                tryPass(invFlat, w, h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "inv_flat_psm6")
                if (best.score < 8.0 || best.alnumChars < 6) {
                    val invGray = ImagePrep.invertGray(gray)
                    tryPass(invGray, w, h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "inv_gray_psm6")
                    tryPass(invGray, w, h, TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT, "inv_gray_psm11")
                }
            }

            // Pass 7: Local Bradley-Roth adaptive binarization rescue for heavy glare / textured backgrounds
            if (best.score < 5.0 || best.alnumChars < 4) {
                val bin = ImagePrep.adaptiveBradleyThreshold(gray, w, h)
                tryPass(bin, w, h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "bradley_psm6")
                if (best.alnumChars < 4) {
                    tryPass(bin, w, h, TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT, "bradley_psm11")
                }
            }

            // Pass 8: Downscale rescue for ultra-close-up camera photos with giant (>150px) letters
            if (maxOf(w, h) > 1300 && best.alnumChars < 4) {
                val (dsBuf, dsW, dsH) = ImagePrep.downscaleGray(flat, w, h, 900)
                tryPass(dsBuf, dsW, dsH, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "down_psm6")
                if (best.alnumChars < 4) {
                    tryPass(dsBuf, dsW, dsH, TessBaseAPI.PageSegMode.PSM_SPARSE_TEXT, "down_psm11")
                }
            }

            // Pass 9: Stripped-EXIF sideways photo rescue (90° / 270° rotation)
            if (best.alnumChars < 3) {
                val (rot90, r90w, r90h) = ImagePrep.rotateGray90CW(flat, w, h)
                tryPass(rot90, r90w, r90h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "rot90_psm6")
                if (best.alnumChars < 3) {
                    val (rot270, r270w, r270h) = ImagePrep.rotateGray270CW(flat, w, h)
                    tryPass(rot270, r270w, r270h, TessBaseAPI.PageSegMode.PSM_SINGLE_BLOCK, "rot270_psm6")
                }
            }

            Log.i(
                tag,
                "Offline OCR ${w}x${h} langs=$tessLang winner=${best.passTag} " +
                    "conf=${best.meanConf.roundToInt()}% chars=${best.text.length} in ${System.currentTimeMillis() - t0}ms"
            )
            best.text
        } finally {
            try {
                api.recycle()
            } catch (_: Throwable) {
            }
        }
    }

    suspend fun recognizeBitmap(bitmap: Bitmap, langHint: String = "auto"): String = withContext(Dispatchers.IO) {
        val tessLang = resolveOcrLangString(langHint)
        runTesseractOnBitmap(bitmap, tessLang)
    }

    /**
     * Render a single page of a scanned/image-only PDF at ~200 DPI via native Android PdfRenderer
     * and extract all readable text 100% offline via Tesseract 5.
     */
    suspend fun ocrPdfPage(pdfFile: File, pageIndexZeroBased: Int, langHint: String = "auto"): String =
        withContext(Dispatchers.IO) {
            val pfd = ParcelFileDescriptor.open(pdfFile, ParcelFileDescriptor.MODE_READ_ONLY)
            try {
                PdfRenderer(pfd).use { renderer ->
                    if (pageIndexZeroBased < 0 || pageIndexZeroBased >= renderer.pageCount) return@withContext ""
                    renderer.openPage(pageIndexZeroBased).use { page ->
                        // Scale ~2.5x (~180-200 DPI) capped cleanly at MAX_RENDER_PX to stay memory-safe
                        val scale = minOf(
                            2.6f,
                            MAX_RENDER_PX.toFloat() / page.width.coerceAtLeast(1),
                            MAX_RENDER_PX.toFloat() / page.height.coerceAtLeast(1),
                        ).coerceAtLeast(1.0f)
                        val w = (page.width * scale).toInt().coerceAtLeast(1)
                        val h = (page.height * scale).toInt().coerceAtLeast(1)
                        val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                        try {
                            Canvas(bmp).drawColor(Color.WHITE)
                            page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_PRINT)
                            recognizeBitmap(bmp, langHint)
                        } finally {
                            bmp.recycle()
                        }
                    }
                }
            } finally {
                try {
                    pfd.close()
                } catch (_: Throwable) {
                }
            }
        }

    private fun readExifOrientation(uri: Uri): Int = try {
        context.contentResolver.openInputStream(uri)?.use { inp ->
            ExifInterface(inp).getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL,
            )
        } ?: ExifInterface.ORIENTATION_NORMAL
    } catch (_: Throwable) {
        ExifInterface.ORIENTATION_NORMAL
    }

    private fun applyExifOrientation(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            else -> return bitmap
        }
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    private fun decodeOrientedBitmap(
        uri: Uri,
        maxDimPx: Int = MAX_RENDER_PX,
        minDimPx: Int = MIN_OCR_LONG_EDGE_PX,
    ): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        val maxDim = maxOf(bounds.outWidth, bounds.outHeight)
        var sample = 1
        while (maxDim > 0 && maxDim / sample > maxDimPx) sample *= 2

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = context.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, opts)
        } ?: error("Could not decode image for offline OCR.")
        val orientation = readExifOrientation(uri)
        var oriented = applyExifOrientation(raw, orientation)
        val curMax = maxOf(oriented.width, oriented.height)
        if (minDimPx > 0 && curMax in 1 until minDimPx) {
            val scale = minOf(4.0f, TARGET_UPSCALED_LONG_EDGE_PX.toFloat() / curMax.toFloat())
            val upW = (oriented.width * scale).roundToInt().coerceAtLeast(1)
            val upH = (oriented.height * scale).roundToInt().coerceAtLeast(1)
            val scaled = Bitmap.createScaledBitmap(oriented, upW, upH, true)
            if (scaled !== oriented) oriented.recycle()
            oriented = scaled
        }
        return oriented
    }

    /** Decode a small upright thumbnail for displaying the scanned/uploaded photo in the Translate tab. */
    suspend fun decodeThumbnailBitmap(uri: Uri, maxDimPx: Int = 480): Bitmap? = withContext(Dispatchers.IO) {
        try {
            decodeOrientedBitmap(uri, maxDimPx = maxDimPx, minDimPx = 0)
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Extract text from an image file (.png, .jpg, .jpeg, .webp) with EXIF upright correction and OOM-safe downsampling.
     * Uses Apache-2.0 PP-OCRv5 neural scene-text OCR first for Latin/Auto photos, falling back to Tesseract 5.
     */
    suspend fun ocrImageUri(uri: Uri, langHint: String = "auto"): String = withContext(Dispatchers.IO) {
        val bmp = decodeOrientedBitmap(uri)
        try {
            if (NeuralOcrEngine.supportsLangHint(langHint)) {
                val neural = neuralOcr.recognizeBitmap(bmp)
                if (neural != null && neural.text.isNotBlank() && neural.meanConfidence >= 0.55f) {
                    return@withContext neural.text
                }
            }
            recognizeBitmap(bmp, langHint)
        } finally {
            bmp.recycle()
        }
    }

    /**
     * Run 100% offline OCR on a camera scan or uploaded photo, identify its language automatically,
     * using PP-OCRv5 neural scene-text OCR (handles tilted cards, stylized fonts, shadows & colorful backgrounds)
     * with automatic Tesseract 5 fallback + 2nd-pass refinement for non-Latin scripts.
     */
    suspend fun ocrAndDetectImageUri(
        uri: Uri,
        langHint: String = "auto",
        targetLang: String = "sk",
    ): OcrScanResult = withContext(Dispatchers.IO) {
        val t0 = System.currentTimeMillis()
        val bmp = decodeOrientedBitmap(uri)
        try {
            fun detectFromText(sample: String): Pair<String, Float> {
                val det = LanguageDetector.detect(sample)
                if (det.confidence < 0.45f) {
                    val shortLang = OfflineDictionary.peekLoaded()
                        ?.detectLanguageForShortTerm(sample, targetLang)
                    if (shortLang != null) return shortLang to 0.90f
                }
                return det.code to det.confidence
            }

            // Primary camera-grade engine: Apache-2.0 PP-OCRv5 Mobile neural scene-text OCR
            var neuralBest: NeuralOcrOutput? = null
            if (NeuralOcrEngine.supportsLangHint(langHint)) {
                neuralBest = neuralOcr.recognizeBitmap(bmp)
                if (neuralBest != null && neuralBest.text.isNotBlank()) {
                    val neuralAlnum = ImagePrep.countAlnum(neuralBest.text)
                    val strongNeural = neuralAlnum >= 3 && neuralBest.meanConfidence >= 0.65f
                    if (strongNeural) {
                        val (detCode, detConf) = detectFromText(neuralBest.text)
                        return@withContext OcrScanResult(
                            text = neuralBest.text,
                            detectedLang = if (langHint == "auto" || langHint.isBlank()) detCode else langHint,
                            confidence = if (langHint == "auto" || langHint.isBlank()) detConf else 1.0f,
                            tessLangs = "PP-OCRv5",
                            durationMs = (System.currentTimeMillis() - t0).coerceAtLeast(1L),
                        )
                    }
                }
            }

            // Fallback / non-Latin script path: illumination-flattened multi-PSM Tesseract 5
            var tessLangs = ""
            var text = ""
            try {
                tessLangs = resolveOcrLangString(langHint, targetLang)
                text = runTesseractOnBitmap(bmp, tessLangs)
            } catch (t: Throwable) {
                if (neuralBest == null || neuralBest.text.isBlank()) throw t
            }

            // If Tesseract returned empty or weaker text than a weak neural hit, keep the neural hit
            if (neuralBest != null && neuralBest.text.isNotBlank()) {
                val nAlnum = ImagePrep.countAlnum(neuralBest.text)
                val tAlnum = ImagePrep.countAlnum(text)
                if (text.isBlank() || (nAlnum >= tAlnum && neuralBest.meanConfidence >= 0.55f)) {
                    val (detCode, detConf) = detectFromText(neuralBest.text)
                    return@withContext OcrScanResult(
                        text = neuralBest.text,
                        detectedLang = if (langHint == "auto" || langHint.isBlank()) detCode else langHint,
                        confidence = if (langHint == "auto" || langHint.isBlank()) detConf else 1.0f,
                        tessLangs = "PP-OCRv5",
                        durationMs = (System.currentTimeMillis() - t0).coerceAtLeast(1L),
                    )
                }
            }

            if (text.isBlank()) {
                return@withContext OcrScanResult(
                    text = "",
                    detectedLang = if (langHint == "auto") "en" else langHint,
                    confidence = 0f,
                    tessLangs = tessLangs.ifBlank { "PP-OCRv5" },
                    durationMs = (System.currentTimeMillis() - t0).coerceAtLeast(1L),
                )
            }

            var (detCode, detConf) = detectFromText(text)

            // Two-pass refinement in auto mode: recover accurate diacritics/script when detected language wasn't in Pass 1
            if ((langHint.isBlank() || langHint == "auto") && detConf >= 0.45f) {
                val detTess = toTessCode(detCode)
                val usedSet = tessLangs.split("+").toSet()
                if (detTess !in usedSet) {
                    val installed = listInstalledTessCodes()
                    val haveDet = detTess in installed || (
                        !NetworkGuard.isLockedDown() && hasOsInternetPermission() && runCatching {
                            ensureTessData(detTess)
                            true
                        }.getOrDefault(false)
                    )
                    if (haveDet) {
                        val updatedInstalled = listInstalledTessCodes()
                        val pass2Langs = if ("eng" in updatedInstalled && detTess != "eng") "$detTess+eng" else detTess
                        runCatching {
                            val refined = runTesseractOnBitmap(bmp, pass2Langs)
                            if (refined.isNotBlank()) {
                                text = refined
                                tessLangs = pass2Langs
                                val reDet = detectFromText(text)
                                detCode = reDet.first
                                detConf = reDet.second
                            }
                        }
                    }
                }
            }

            OcrScanResult(
                text = text,
                detectedLang = if (langHint == "auto" || langHint.isBlank()) detCode else langHint,
                confidence = if (langHint == "auto" || langHint.isBlank()) detConf else 1.0f,
                tessLangs = tessLangs,
                durationMs = (System.currentTimeMillis() - t0).coerceAtLeast(1L),
            )
        } finally {
            bmp.recycle()
        }
    }
}
