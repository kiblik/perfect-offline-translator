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
    private val ocrMutex = Mutex()

    companion object {
        private const val TESSDATA_BASE = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"
        private const val TESSDATA_RAW_BASE = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main"
        private const val BUNDLED_ASSETS_DIR = "tessdata"
        private const val MAX_RENDER_PX = 2200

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
        ): List<String> {
            val wanted = linkedSetOf<String>()
            if (langHint.isNotBlank() && langHint != "auto") {
                wanted += toTessCode(langHint)
                wanted += "eng"
            } else {
                val deviceTess = toTessCode(deviceLang)
                if (deviceTess != "eng") wanted += deviceTess
                wanted += "eng"
                for (extra in installed.sorted()) {
                    if (extra !in wanted && extra != "osd") {
                        wanted += extra
                        if (wanted.size >= 4) break
                    }
                }
            }
            return wanted.toList()
        }
    }

    /**
     * Copy any offline tessdata packs bundled inside APK assets/tessdata/ (e.g. eng + slk) into filesDir
     * so offline OCR works immediately even when the device is 100% air-gapped (GrapheneOS Network revoked).
     */
    fun ensureBundledTessData() {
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
                val rc = conn!!.responseCode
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
    private suspend fun resolveOcrLangString(langHint: String): String {
        val installed = listInstalledTessCodes()
        val wanted = buildAutoTessLangList(langHint, java.util.Locale.getDefault().language, installed)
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

    private suspend fun runTesseractOnBitmap(bitmap: Bitmap, tessLang: String): String = ocrMutex.withLock {
        val argb = if (bitmap.config == Bitmap.Config.ARGB_8888) {
            bitmap
        } else {
            bitmap.copy(Bitmap.Config.ARGB_8888, false)
        }
        val api = TessBaseAPI()
        try {
            val ok = api.init(ocrRootDir.absolutePath, tessLang, TessBaseAPI.OEM_LSTM_ONLY)
            if (!ok) {
                error("Failed to initialize offline Tesseract OCR ($tessLang).")
            }
            api.pageSegMode = TessBaseAPI.PageSegMode.PSM_AUTO
            api.setImage(argb)
            val raw = api.utF8Text.orEmpty()
            raw.replace(Regex("[ \\t]+\\n"), "\n")
                .replace(Regex("\\n{3,}"), "\n\n")
                .trim()
        } finally {
            try {
                api.recycle()
            } catch (_: Throwable) {
            }
            if (argb !== bitmap) {
                argb.recycle()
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

    private fun decodeOrientedBitmap(uri: Uri, maxDimPx: Int = MAX_RENDER_PX): Bitmap {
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
        return applyExifOrientation(raw, orientation)
    }

    /** Decode a small upright thumbnail for displaying the scanned/uploaded photo in the Translate tab. */
    suspend fun decodeThumbnailBitmap(uri: Uri, maxDimPx: Int = 480): Bitmap? = withContext(Dispatchers.IO) {
        try {
            decodeOrientedBitmap(uri, maxDimPx = maxDimPx)
        } catch (_: Throwable) {
            null
        }
    }

    /**
     * Extract text from an image file (.png, .jpg, .jpeg, .webp) with EXIF upright correction and OOM-safe downsampling.
     */
    suspend fun ocrImageUri(uri: Uri, langHint: String = "auto"): String = withContext(Dispatchers.IO) {
        val bmp = decodeOrientedBitmap(uri)
        try {
            recognizeBitmap(bmp, langHint)
        } finally {
            bmp.recycle()
        }
    }

    /**
     * Run 100% offline OCR on a camera scan or uploaded photo, identify its language automatically,
     * and perform a targeted 2nd OCR pass when auto-detected language requires a specific tessdata pack.
     */
    suspend fun ocrAndDetectImageUri(
        uri: Uri,
        langHint: String = "auto",
        targetLang: String = "sk",
    ): OcrScanResult = withContext(Dispatchers.IO) {
        val t0 = System.currentTimeMillis()
        val bmp = decodeOrientedBitmap(uri)
        try {
            var tessLangs = resolveOcrLangString(langHint)
            var text = runTesseractOnBitmap(bmp, tessLangs)
            if (text.isBlank()) {
                return@withContext OcrScanResult(
                    text = "",
                    detectedLang = if (langHint == "auto") "en" else langHint,
                    confidence = 0f,
                    tessLangs = tessLangs,
                    durationMs = (System.currentTimeMillis() - t0).coerceAtLeast(1L),
                )
            }

            fun detectFromText(sample: String): Pair<String, Float> {
                val det = LanguageDetector.detect(sample)
                if (det.confidence < 0.45f) {
                    val shortLang = OfflineDictionary.peekLoaded()
                        ?.detectLanguageForShortTerm(sample, targetLang)
                    if (shortLang != null) return shortLang to 0.90f
                }
                return det.code to det.confidence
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
