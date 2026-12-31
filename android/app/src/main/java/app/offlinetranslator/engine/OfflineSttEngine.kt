package app.offlinetranslator.engine

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import com.k2fsa.sherpa.onnx.FeatureConfig
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig
import com.k2fsa.sherpa.onnx.SileroVadModelConfig
import com.k2fsa.sherpa.onnx.Vad
import com.k2fsa.sherpa.onnx.VadModelConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.isActive
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.GZIPInputStream
import kotlin.coroutines.coroutineContext
import kotlin.math.sqrt

data class SttResult(
    val text: String,
    val detectedLang: String,
    val engineBadge: String,
    val durationMs: Long,
)

/**
 * 100% offline Speech-to-Text (ASR) & Real-Time Live Voice Interpreter engine
 * powered by bundled Sherpa-ONNX v1.13.8 (NVIDIA Parakeet-TDT-0.6B-v3 + OpenAI Whisper Large-v3-Turbo + Silero VAD v5).
 */
class OfflineSttEngine(private val context: Context) {
    private val tag = "OfflineSttEngine"
    val sttDir: File = File(context.filesDir, "stt_models").apply { mkdirs() }
    /** Auxiliary directory strictly separate from speech packs so tinylid.bin.gz is never listed as a speech model. */
    val sttAuxDir: File = File(context.filesDir, "stt_aux").apply { mkdirs() }
    private val vadFile: File = File(sttDir, SttModelCatalog.SILERO_VAD_FILENAME)
    private val tinyAsrVadFile: File = File(sttDir, SttModelCatalog.TINYASR_VAD_FILENAME)
    val tinyLidFile: File = File(sttAuxDir, SttModelCatalog.TINYLID_FILENAME)

    private data class LoadedTinyAsrPack(
        val id: String,
        val handle: Long,
        val langs: List<String>,
    )

    private val asrMutex = Mutex()
    private var loadedKey: String? = null
    private var loadedRecognizer: OfflineRecognizer? = null
    private var loadedTinyAsrSignature: String? = null
    private val loadedTinyAsrPacks = mutableListOf<LoadedTinyAsrPack>()
    private var loadedTinyAsrRoutes: List<TinyAsrRoutePlanner.PackRoute> = emptyList()
    private var loadedRestrictedLid: RestrictedLidDetector? = null

    private val stopRequested = AtomicBoolean(false)

    companion object {
        const val SAMPLE_RATE = 16_000
        private const val VAD_WINDOW_SAMPLES = 512 // 32 ms @ 16 kHz (required by Silero VAD v5)
    }

    fun listInstalledModelIds(): Set<String> {
        return sttDir.listFiles()
            ?.filter { dir ->
                dir.isDirectory &&
                    File(dir, ".ready").exists() &&
                    (
                        (findTokensFile(dir) != null && findOnnx(dir, "encoder") != null) ||
                            File(dir, "model.tzf").let { it.isFile && it.length() > 1_000_000L }
                    )
            }
            ?.map { it.name }
            ?.toSet()
            ?: emptySet()
    }

    fun deleteModel(modelId: String) {
        stopRecording()
        if (loadedKey?.startsWith(modelId) == true) {
            unloadRecognizerLocked()
        }
        if (loadedTinyAsrPacks.any { it.id == modelId }) {
            unloadTinyAsrLocked()
        }
        val dir = File(sttDir, modelId)
        if (dir.canonicalFile.parentFile == sttDir.canonicalFile && dir.exists()) {
            dir.deleteRecursively()
        }
    }

    fun isTinyLidInstalled(): Boolean =
        tinyLidFile.isFile && tinyLidFile.length() == SttModelCatalog.TINYLID_EXACT_BYTES

    fun verifyTinyLidIntegrity(): Boolean =
        TinyAsrRoutePlanner.verifyTinyLidFile(tinyLidFile)

    /**
     * One-time HTTPS download of the pinned Apache-2.0 `tinylid.bin.gz` (~3.9 MB) into the separate
     * auxiliary directory `stt_aux/`, verified against exact byte size (3877996) and SHA-256.
     */
    suspend fun downloadTinyLid(
        onProgress: (progress: Float, label: String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        NetworkGuard.assertNetworkAllowed("TinyLID language detector download")
        sttAuxDir.mkdirs()
        if (verifyTinyLidIntegrity()) {
            onProgress(1f, "TinyLID ready (100% offline)")
            return@withContext tinyLidFile
        }
        val partFile = File(sttAuxDir, "${SttModelCatalog.TINYLID_FILENAME}.part")
        try {
            onProgress(0.05f, "Downloading TinyLID language detector (3.9 MB)...")
            var lastReport = 0L
            downloadHttpsFile(SttModelCatalog.TINYLID_URL, partFile) { got, total ->
                val denom = if (total > 0L) total else SttModelCatalog.TINYLID_EXACT_BYTES
                val now = System.currentTimeMillis()
                if (now - lastReport > 150) {
                    lastReport = now
                    val pct = 0.05f + (got.toFloat() / denom.toFloat()).coerceIn(0f, 1f) * 0.85f
                    onProgress(
                        pct,
                        "TinyLID: %.1f / %.1f MB".format(got / (1024.0 * 1024.0), denom / (1024.0 * 1024.0)),
                    )
                }
            }
            if (!coroutineContext.isActive) {
                partFile.delete()
                error("TinyLID download cancelled.")
            }
            onProgress(0.94f, "Verifying TinyLID SHA-256...")
            val actualSize = partFile.length()
            if (actualSize != SttModelCatalog.TINYLID_EXACT_BYTES) {
                partFile.delete()
                error("TinyLID size mismatch: expected ${SttModelCatalog.TINYLID_EXACT_BYTES} bytes, got $actualSize.")
            }
            val actualSha = TinyAsrRoutePlanner.sha256Hex(partFile)
            if (!actualSha.equals(SttModelCatalog.TINYLID_SHA256, ignoreCase = true)) {
                partFile.delete()
                error("TinyLID SHA-256 verification failed.")
            }
            if (tinyLidFile.exists()) tinyLidFile.delete()
            if (!partFile.renameTo(tinyLidFile)) {
                partFile.copyTo(tinyLidFile, overwrite = true)
                partFile.delete()
            }
            // Remove any legacy uncompressed tinylid.bin left inside stt_models/
            runCatching { File(sttDir, "tinylid.bin").delete() }
            asrMutex.withLock {
                // Force reload so newly-installed detector is picked up cleanly on next utterance
                unloadTinyAsrLocked()
            }
            onProgress(1f, "TinyLID ready (100% offline)")
            tinyLidFile
        } catch (t: Throwable) {
            partFile.delete()
            throw t
        }
    }

    /**
     * Discover installed companion TinyASR packs in `sttDir` (catalog dirs + any standalone `<langs>.tzf.gz` files)
     * without decompressing unneeded packs, pre-filtering via `parsePackFilenameLangs`.
     */
    fun discoverInstalledTinyAsrCompanions(activePackId: String? = null): List<TinyAsrRoutePlanner.CompanionPack> {
        val installedIds = listInstalledModelIds()
        val seenIds = HashSet<String>()
        val out = mutableListOf<TinyAsrRoutePlanner.CompanionPack>()

        for (pack in SttModelCatalog.models) {
            if (pack.type != SttModelType.TINY_ASR) continue
            if (pack.id == activePackId || pack.id !in installedIds) continue
            val parsedLangs = TinyAsrRoutePlanner.parsePackFilenameLangs(pack.archiveName)
                ?: pack.coveredLanguages.orEmpty().map { TinyAsrRoutePlanner.normalizeLangCode(it) }.distinct()
            if (parsedLangs.isNotEmpty()) {
                out.add(TinyAsrRoutePlanner.CompanionPack(id = pack.id, filename = pack.archiveName, langs = parsedLangs))
                seenIds.add(pack.archiveName.lowercase())
            }
        }

        // Also support standalone `<lang1>-<lang2>.tzf.gz` files directly in `sttDir`
        sttDir.listFiles()?.forEach { f ->
            if (!f.isFile) return@forEach
            if (f.name.lowercase() in seenIds) return@forEach
            if (f.name == activePackId) return@forEach
            val parsed = TinyAsrRoutePlanner.parsePackFilenameLangs(f.name) ?: return@forEach
            out.add(TinyAsrRoutePlanner.CompanionPack(id = f.name, filename = f.name, langs = parsed))
            seenIds.add(f.name.lowercase())
        }

        return out.sortedWith(compareBy({ it.filename.lowercase() }, { it.filename }, { it.id }))
    }

    /**
     * Mirrors `planPackRoutes` in the UI/readiness layer so status text and readiness checks account
     * for active + installed companion packs and `tinylid.bin.gz`.
     */
    fun evaluateTinyAsrReadiness(
        activePack: SttModelPack,
        allowedLanguages: List<String>,
        hint: String? = null,
        uiLangCode: String = "en",
    ): TinyAsrRoutePlanner.TinyAsrReadiness {
        val activeLangs = TinyAsrRoutePlanner.parsePackFilenameLangs(activePack.archiveName)
            ?: activePack.coveredLanguages.orEmpty().map { TinyAsrRoutePlanner.normalizeLangCode(it) }.distinct()
        val companions = discoverInstalledTinyAsrCompanions(activePackId = activePack.id)
        return TinyAsrRoutePlanner.evaluateReadiness(
            activePackId = activePack.id,
            activeLangs = activeLangs,
            installedCompanions = companions,
            allowedLanguages = allowedLanguages,
            hint = hint,
            lidInstalled = isTinyLidInstalled(),
            uiLangCode = uiLangCode,
        )
    }

    fun stopRecording() {
        stopRequested.set(true)
    }

    /**
     * One-time HTTPS download + path-traversal-safe .tar.bz2 extraction of a neural ASR model
     * plus automatic 2.3 MB Silero VAD v5 download for instant Live Translation speech segmentation.
     */
    suspend fun downloadModel(
        pack: SttModelPack,
        onProgress: (progress: Float, label: String) -> Unit,
    ): File = withContext(Dispatchers.IO) {
        NetworkGuard.assertNetworkAllowed("ASR model download (${pack.id})")
        if (pack.type == SttModelType.TINY_ASR) {
            return@withContext downloadTinyAsrPack(pack, onProgress)
        }
        val archiveFile = File(sttDir, "${pack.id}.tar.bz2.part")
        val stagingDir = File(sttDir, "${pack.id}.staging")
        val targetDir = File(sttDir, pack.id)
        if (stagingDir.exists()) stagingDir.deleteRecursively()

        try {
            // 1) Ensure Silero VAD v5 (2.3 MB) is present for Live Translation
            if (!vadFile.isFile || vadFile.length() < 100_000L) {
                onProgress(0.01f, "Downloading Silero VAD v5 (2.3 MB)...")
                downloadHttpsFile(SttModelCatalog.SILERO_VAD_URL, vadFile) { _, _ -> }
            }

            // 2) Download ASR archive
            onProgress(0.04f, "Downloading ${pack.engineBadge} (${pack.sizeLabel})...")
            var lastReport = 0L
            downloadHttpsFile(pack.downloadUrl, archiveFile) { got, total ->
                val denom = if (total > 0L) total else pack.sizeBytesEstimate
                val now = System.currentTimeMillis()
                if (now - lastReport > 200) {
                    lastReport = now
                    val pct = 0.04f + (got.toFloat() / denom.toFloat()).coerceIn(0f, 1f) * 0.78f
                    val dlMb = got / (1024.0 * 1024.0)
                    val totMb = denom / (1024.0 * 1024.0)
                    onProgress(pct, "${pack.engineBadge}: %.1f / %.1f MB".format(dlMb, totMb))
                }
            }

            if (!coroutineContext.isActive) {
                archiveFile.delete()
                error("Voice recognition download cancelled.")
            }

            // 3) Safely extract .tar.bz2
            onProgress(0.85f, "Extracting ${pack.engineBadge}...")
            stagingDir.mkdirs()
            extractTarBz2Safely(archiveFile, stagingDir)
            archiveFile.delete()

            val children = stagingDir.listFiles().orEmpty()
            val contentRoot = if (children.size == 1 && children[0].isDirectory) children[0] else stagingDir
            if (findTokensFile(contentRoot) == null || findOnnx(contentRoot, "encoder") == null) {
                error("Invalid ASR model archive (missing encoder .onnx or tokens.txt).")
            }

            if (targetDir.exists()) targetDir.deleteRecursively()
            if (contentRoot != stagingDir) {
                if (!contentRoot.renameTo(targetDir)) {
                    contentRoot.copyRecursively(targetDir, overwrite = true)
                }
                stagingDir.deleteRecursively()
            } else {
                if (!stagingDir.renameTo(targetDir)) {
                    stagingDir.copyRecursively(targetDir, overwrite = true)
                    stagingDir.deleteRecursively()
                }
            }
            File(targetDir, ".ready").writeText("ok\n")
            onProgress(1f, "${pack.engineBadge} ready (100% offline)")
            targetDir
        } catch (t: Throwable) {
            archiveFile.delete()
            if (stagingDir.exists()) stagingDir.deleteRecursively()
            throw t
        }
    }

    /**
     * Download a Telegram TinyASR INT4 Zipformer pack (.tzf.gz, ~30–38 MB) + tiny Silero VAD (1.8 MB)
     * + optional 3.7 MB TinyLID spoken language identifier, gunzipping cleanly to disk.
     */
    private suspend fun downloadTinyAsrPack(
        pack: SttModelPack,
        onProgress: (progress: Float, label: String) -> Unit,
    ): File {
        val gzFile = File(sttDir, "${pack.id}.tzf.gz.part")
        val targetDir = File(sttDir, pack.id)
        val outModel = File(targetDir, "model.tzf")
        try {
            // 1) Ensure Silero VAD for TinyASR (1.8 MB) & Sherpa VAD if absent
            if (!tinyAsrVadFile.isFile || tinyAsrVadFile.length() < 100_000L) {
                onProgress(0.02f, "Downloading Silero VAD (1.8 MB)...")
                val vadGz = File(sttDir, "tinyasr_vad.onnx.gz.part")
                try {
                    downloadHttpsFile(SttModelCatalog.TINYASR_VAD_URL, vadGz) { _, _ -> }
                    gunzipFileSafely(vadGz, tinyAsrVadFile, maxBytes = 20L * 1024L * 1024L)
                } finally {
                    vadGz.delete()
                }
            }
            if (!vadFile.isFile || vadFile.length() < 100_000L) {
                runCatching { tinyAsrVadFile.copyTo(vadFile, overwrite = true) }
            }

            // 2) Download compressed .tzf.gz model (~30–38 MB)
            // Note: `tinylid.bin.gz` is stored strictly in `stt_aux/` and downloaded on demand when 2+ languages are active.
            onProgress(0.10f, "Downloading ${pack.title}...")
            var lastReport = 0L
            downloadHttpsFile(pack.downloadUrl, gzFile) { got, total ->
                val denom = if (total > 0L) total else pack.sizeBytesEstimate
                val now = System.currentTimeMillis()
                if (now - lastReport > 180) {
                    lastReport = now
                    val pct = 0.10f + (got.toFloat() / denom.toFloat()).coerceIn(0f, 1f) * 0.78f
                    onProgress(
                        pct,
                        "TinyASR: %.1f / %.1f MB".format(got / (1024.0 * 1024.0), denom / (1024.0 * 1024.0)),
                    )
                }
            }

            if (!coroutineContext.isActive) {
                gzFile.delete()
                error("Voice recognition download cancelled.")
            }

            onProgress(0.90f, "Decompressing TinyASR model...")
            targetDir.mkdirs()
            val tmpTzf = File(targetDir, "model.tzf.part")
            try {
                gunzipFileSafely(gzFile, tmpTzf, maxBytes = 120L * 1024L * 1024L)
                if (tmpTzf.length() < 1_000_000L) {
                    error("Decompressed TinyASR model is unexpectedly small.")
                }
                if (outModel.exists()) outModel.delete()
                if (!tmpTzf.renameTo(outModel)) {
                    tmpTzf.copyTo(outModel, overwrite = true)
                    tmpTzf.delete()
                }
            } finally {
                tmpTzf.delete()
                gzFile.delete()
            }
            File(targetDir, ".ready").writeText("tinyasr\n")
            onProgress(1f, "${pack.title} ready (100% offline)")
            return targetDir
        } catch (t: Throwable) {
            gzFile.delete()
            throw t
        }
    }

    private fun gunzipFileSafely(gzSource: File, dest: File, maxBytes: Long) {
        val part = File(dest.parentFile, "${dest.name}.gunzip")
        var total = 0L
        try {
            GZIPInputStream(BufferedInputStream(gzSource.inputStream())).use { gis ->
                FileOutputStream(part).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = gis.read(buf)
                        if (n <= 0) break
                        total += n
                        if (total > maxBytes) error("Decompressed ASR file exceeded safety size limit.")
                        out.write(buf, 0, n)
                    }
                }
            }
            if (dest.exists()) dest.delete()
            if (!part.renameTo(dest)) {
                part.copyTo(dest, overwrite = true)
                part.delete()
            }
        } catch (t: Throwable) {
            part.delete()
            throw t
        }
    }

    private suspend fun downloadHttpsFile(
        initialUrl: String,
        destFile: File,
        onBytes: (got: Long, total: Long) -> Unit,
    ) {
        val partFile = File(destFile.parentFile, "${destFile.name}.dl")
        var urlStr = initialUrl
        var conn: HttpURLConnection
        var redirects = 0
        while (true) {
            val parsed = URL(urlStr)
            if (!parsed.protocol.equals("https", ignoreCase = true)) {
                error("ASR model download requires HTTPS.")
            }
            conn = (parsed.openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 45_000
                instanceFollowRedirects = false
                setRequestProperty("User-Agent", "PerfectOfflineTranslator-Android/1.3")
            }
            val code = conn.responseCode
            if (code in 301..308) {
                val loc = conn.getHeaderField("Location") ?: break
                conn.disconnect()
                urlStr = URL(URL(urlStr), loc).toString()
                if (++redirects > 10) error("Too many redirects while downloading ASR model.")
            } else {
                break
            }
        }
        val respCode = conn.responseCode
        if (respCode !in 200..299) {
            conn.disconnect()
            error("ASR model download failed (HTTP $respCode).")
        }
        val total = conn.contentLengthLong
        var downloaded = 0L
        try {
            conn.inputStream.use { inp ->
                FileOutputStream(partFile).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (coroutineContext.isActive) {
                        val n = inp.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                        downloaded += n
                        onBytes(downloaded, total)
                    }
                }
            }
            if (!coroutineContext.isActive) {
                partFile.delete()
                error("Download cancelled.")
            }
            if (destFile.exists()) destFile.delete()
            if (!partFile.renameTo(destFile)) {
                partFile.copyTo(destFile, overwrite = true)
                partFile.delete()
            }
        } finally {
            conn.disconnect()
        }
    }

    private fun extractTarBz2Safely(archive: File, destRoot: File) {
        val canonicalRoot = destRoot.canonicalPath + File.separator
        val maxTotalBytes = 1_600L * 1024L * 1024L // 1.6 GB safety cap (Whisper Large-v3-Turbo int8 extracts ~900 MB)
        val maxEntries = 5_000
        var totalWritten = 0L
        var entryCount = 0

        BufferedInputStream(archive.inputStream()).use { bis ->
            BZip2CompressorInputStream(bis).use { bzis ->
                TarArchiveInputStream(bzis).use { tis ->
                    var entry = tis.nextEntry
                    val buf = ByteArray(64 * 1024)
                    while (entry != null) {
                        if (++entryCount > maxEntries) error("ASR archive exceeded file count limit.")
                        val name = entry.name
                        if (name.contains("..") || name.startsWith("/") || name.startsWith("\\")) {
                            error("Unsafe path in ASR archive: $name")
                        }
                        val outFile = File(destRoot, name)
                        if (!outFile.canonicalPath.startsWith(canonicalRoot) && outFile.canonicalPath != destRoot.canonicalPath) {
                            error("Zip-Slip blocked path: $name")
                        }
                        if (entry.isDirectory) {
                            outFile.mkdirs()
                        } else if (entry.isFile) {
                            outFile.parentFile?.mkdirs()
                            FileOutputStream(outFile).use { fos ->
                                while (true) {
                                    val n = tis.read(buf)
                                    if (n <= 0) break
                                    totalWritten += n
                                    if (totalWritten > maxTotalBytes) {
                                        error("ASR archive exceeded safety size limit.")
                                    }
                                    fos.write(buf, 0, n)
                                }
                            }
                        }
                        entry = tis.nextEntry
                    }
                }
            }
        }
    }

    /**
     * Single-utterance Dictate mode: listens via microphone until user taps Stop OR natural silence
     * after speech, then transcribes 100% locally in studio quality.
     */
    @SuppressLint("MissingPermission")
    suspend fun recordAndTranscribeOnce(
        pack: SttModelPack,
        langHint: String = "auto",
        allowedLanguages: List<String> = emptyList(),
        vocabulary: String = "",
        onLevel: (level: Float, speechDetected: Boolean) -> Unit = { _, _ -> },
    ): SttResult = withContext(Dispatchers.IO) {
        stopRequested.set(false)
        // Warm up recognizer while preparing audio so transcription feels instantaneous
        val captured = captureSingleUtterance(onLevel)
        if (captured.size < SAMPLE_RATE / 5) {
            return@withContext SttResult("", "", pack.engineBadge, 0L)
        }
        transcribeSamples(pack, captured, langHint, allowedLanguages, vocabulary)
    }

    @SuppressLint("MissingPermission")
    private suspend fun captureSingleUtterance(
        onLevel: (level: Float, speechDetected: Boolean) -> Unit,
    ): FloatArray {
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(VAD_WINDOW_SAMPLES * 4)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            error("Could not initialize microphone AudioRecord.")
        }

        val vad = createVadOrNull(minSilenceDuration = 1.25f, maxSpeechDuration = 28.0f)
        val pcmBuf = ShortArray(VAD_WINDOW_SAMPLES)
        val floatChunk = FloatArray(VAD_WINDOW_SAMPLES)
        val allSamples = FloatArrayList(SAMPLE_RATE * 10)
        var heardSpeech = false
        var silentFramesAfterSpeech = 0
        val maxSamples = SAMPLE_RATE * 30 // 30s single utterance cap
        val silenceStopFrames = (1.35f * SAMPLE_RATE / VAD_WINDOW_SAMPLES).toInt()

        try {
            recorder.startRecording()
            while (coroutineContext.isActive && !stopRequested.get() && allSamples.size < maxSamples) {
                val read = recorder.read(pcmBuf, 0, pcmBuf.size)
                if (read <= 0) continue

                var sumSq = 0.0
                for (i in 0 until read) {
                    val f = pcmBuf[i] / 32768.0f
                    floatChunk[i] = f
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / read).toFloat().coerceIn(0f, 1f)
                allSamples.append(floatChunk, read)

                val isSpeech = if (vad != null && read == VAD_WINDOW_SAMPLES) {
                    vad.acceptWaveform(floatChunk)
                    vad.isSpeechDetected()
                } else {
                    rms > 0.018f
                }

                onLevel((rms * 5f).coerceIn(0f, 1f), isSpeech)

                if (isSpeech) {
                    heardSpeech = true
                    silentFramesAfterSpeech = 0
                } else if (heardSpeech) {
                    silentFramesAfterSpeech++
                    if (vad != null && !vad.empty()) {
                        val seg = vad.front()
                        vad.pop()
                        return seg.samples
                    }
                    if (silentFramesAfterSpeech >= silenceStopFrames) {
                        break
                    }
                }
            }
            if (vad != null) {
                vad.flush()
                if (!vad.empty()) {
                    val seg = vad.front()
                    vad.pop()
                    if (seg.samples.size >= SAMPLE_RATE / 4) {
                        return seg.samples
                    }
                }
            }
            return allSamples.toFloatArray()
        } finally {
            try {
                recorder.stop()
            } catch (_: Throwable) {
            }
            recorder.release()
            try {
                vad?.release()
            } catch (_: Throwable) {
            }
        }
    }

    /**
     * Hold-to-Talk (Push-to-Talk) capture for Bluetooth Multi-Device Discussions:
     * Never cuts off mid-sentence on pauses — keeps recording until stopRecording() is invoked on button release!
     */
    @SuppressLint("MissingPermission")
    suspend fun recordPushToTalkAndTranscribe(
        pack: SttModelPack,
        langHint: String = "auto",
        allowedLanguages: List<String> = emptyList(),
        vocabulary: String = "",
        onLevel: (level: Float) -> Unit = {},
        onTranscribing: () -> Unit = {},
    ): SttResult = withContext(Dispatchers.IO) {
        stopRequested.set(false)
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(VAD_WINDOW_SAMPLES * 4)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            error("Could not initialize microphone for Push-to-Talk.")
        }

        val pcmBuf = ShortArray(VAD_WINDOW_SAMPLES)
        val floatChunk = FloatArray(VAD_WINDOW_SAMPLES)
        val allSamples = FloatArrayList(SAMPLE_RATE * 15)
        val maxSamples = SAMPLE_RATE * 60 // Up to 60s uninterrupted thought while holding button

        try {
            recorder.startRecording()
            while (coroutineContext.isActive && !stopRequested.get() && allSamples.size < maxSamples) {
                val read = recorder.read(pcmBuf, 0, pcmBuf.size)
                if (read <= 0) continue
                var sumSq = 0.0
                for (i in 0 until read) {
                    val f = pcmBuf[i] / 32768.0f
                    floatChunk[i] = f
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / read).toFloat().coerceIn(0f, 1f)
                allSamples.append(floatChunk, read)
                onLevel((rms * 5f).coerceIn(0f, 1f))
            }
        } finally {
            try {
                recorder.stop()
            } catch (_: Throwable) {
            }
            recorder.release()
        }

        val captured = allSamples.toFloatArray()
        if (captured.size < SAMPLE_RATE / 5) {
            return@withContext SttResult("", "", pack.engineBadge, 0L)
        }
        onTranscribing()
        transcribeSamples(pack, captured, langHint, allowedLanguages, vocabulary)
    }

    /**
     * Continuous Real-Time Live Translation session:
     * Streams microphone audio through Silero VAD v5, auto-segments natural utterances on 0.65s pauses,
     * transcribes each utterance locally via Sherpa-ONNX or TinyASR, and invokes onUtterance() for instant translation + TTS.
     */
    @SuppressLint("MissingPermission")
    suspend fun runLiveSession(
        pack: SttModelPack,
        langHintProvider: () -> String,
        allowedLanguagesProvider: () -> List<String> = { emptyList() },
        vocabularyProvider: () -> String = { "" },
        isMutedForTts: () -> Boolean,
        onLevel: (level: Float, speechDetected: Boolean) -> Unit,
        onUtterance: suspend (SttResult) -> Unit,
    ) = withContext(Dispatchers.IO) {
        stopRequested.set(false)
        // Pre-load ASR model(s) + restricted TinyLID before opening live mic so fail-closed checks happen immediately
        asrMutex.withLock {
            if (pack.type == SttModelType.TINY_ASR) {
                ensureTinyAsrLoadedLocked(pack, allowedLanguagesProvider(), langHintProvider())
            } else {
                ensureRecognizerLoadedLocked(pack, langHintProvider())
            }
        }

        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(VAD_WINDOW_SAMPLES * 4)

        val recorder = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            minBuf * 2,
        )
        if (recorder.state != AudioRecord.STATE_INITIALIZED) {
            recorder.release()
            error("Could not initialize microphone for Live Translation.")
        }

        val vad = createVadOrNull(minSilenceDuration = 0.65f, maxSpeechDuration = 12.0f)
        val pcmBuf = ShortArray(VAD_WINDOW_SAMPLES)
        val floatChunk = FloatArray(VAD_WINDOW_SAMPLES)
        val fallbackBuf = FloatArrayList(SAMPLE_RATE * 6)
        var fallbackSpeaking = false
        var fallbackSilenceFrames = 0
        val fallbackSilenceThresholdFrames = (0.7f * SAMPLE_RATE / VAD_WINDOW_SAMPLES).toInt()
        var wasMuted = false

        try {
            recorder.startRecording()
            while (coroutineContext.isActive && !stopRequested.get()) {
                val read = recorder.read(pcmBuf, 0, pcmBuf.size)
                if (read <= 0) continue

                // Avoid hearing our own TTS audio output during Live Interpreter playback
                if (isMutedForTts()) {
                    if (!wasMuted) {
                        wasMuted = true
                        vad?.clear()
                        fallbackBuf.clear()
                        fallbackSpeaking = false
                        fallbackSilenceFrames = 0
                        onLevel(0f, false)
                    }
                    continue
                } else if (wasMuted) {
                    wasMuted = false
                }

                var sumSq = 0.0
                for (i in 0 until read) {
                    val f = pcmBuf[i] / 32768.0f
                    floatChunk[i] = f
                    sumSq += f * f
                }
                val rms = sqrt(sumSq / read).toFloat().coerceIn(0f, 1f)

                if (vad != null && read == VAD_WINDOW_SAMPLES) {
                    vad.acceptWaveform(floatChunk)
                    val speech = vad.isSpeechDetected()
                    onLevel((rms * 5f).coerceIn(0f, 1f), speech)

                    while (!vad.empty() && coroutineContext.isActive && !stopRequested.get()) {
                        val seg = vad.front()
                        vad.pop()
                        if (seg.samples.size >= SAMPLE_RATE / 4) {
                            val res = transcribeSamples(
                                pack = pack,
                                samples = seg.samples,
                                langHint = langHintProvider(),
                                allowedLanguages = allowedLanguagesProvider(),
                                vocabulary = vocabularyProvider(),
                            )
                            if (res.text.isNotBlank()) {
                                onUtterance(res)
                            }
                        }
                    }
                } else {
                    // Fallback RMS energy segmentation if Silero VAD file is missing
                    val speech = rms > 0.02f
                    onLevel((rms * 5f).coerceIn(0f, 1f), speech)
                    if (speech) {
                        fallbackSpeaking = true
                        fallbackSilenceFrames = 0
                        fallbackBuf.append(floatChunk, read)
                    } else if (fallbackSpeaking) {
                        fallbackBuf.append(floatChunk, read)
                        fallbackSilenceFrames++
                        if (fallbackSilenceFrames >= fallbackSilenceThresholdFrames || fallbackBuf.size >= SAMPLE_RATE * 10) {
                            val segSamples = fallbackBuf.toFloatArray()
                            fallbackBuf.clear()
                            fallbackSpeaking = false
                            fallbackSilenceFrames = 0
                            if (segSamples.size >= SAMPLE_RATE / 3) {
                                val res = transcribeSamples(
                                    pack = pack,
                                    samples = segSamples,
                                    langHint = langHintProvider(),
                                    allowedLanguages = allowedLanguagesProvider(),
                                    vocabulary = vocabularyProvider(),
                                )
                                if (res.text.isNotBlank()) {
                                    onUtterance(res)
                                }
                            }
                        }
                    }
                }
            }
        } finally {
            try {
                recorder.stop()
            } catch (_: Throwable) {
            }
            recorder.release()
            try {
                vad?.release()
            } catch (_: Throwable) {
            }
        }
    }

    suspend fun transcribeSamples(
        pack: SttModelPack,
        samples: FloatArray,
        langHint: String = "auto",
        allowedLanguages: List<String> = emptyList(),
        vocabulary: String = "",
    ): SttResult = asrMutex.withLock {
        val t0 = System.currentTimeMillis()
        if (pack.type == SttModelType.TINY_ASR) {
            return@withLock transcribeWithTinyAsrLocked(pack, samples, langHint, allowedLanguages, vocabulary, t0)
        }
        val recognizer = ensureRecognizerLoadedLocked(pack, langHint)
        val stream = recognizer.createStream()
        try {
            stream.acceptWaveform(samples, SAMPLE_RATE)
            recognizer.decode(stream)
            val result = recognizer.getResult(stream)
            val cleaned = result.text
                .replace(Regex("\\s+"), " ")
                .trim()
            val detLang = result.lang.trim().lowercase().ifBlank {
                if (cleaned.length >= 3) LanguageDetector.detect(cleaned).code else ""
            }
            val dur = (System.currentTimeMillis() - t0).coerceAtLeast(1L)
            Log.i(tag, "ASR (${pack.id}) ${dur}ms [${detLang}]: ${cleaned.take(80)}")
            SttResult(cleaned, detLang, pack.engineBadge, dur)
        } finally {
            stream.release()
        }
    }

    private fun createVadOrNull(minSilenceDuration: Float, maxSpeechDuration: Float): Vad? {
        if (!vadFile.isFile || vadFile.length() < 100_000L) return null
        return try {
            val cfg = VadModelConfig(
                sileroVadModelConfig = SileroVadModelConfig(
                    model = vadFile.absolutePath,
                    threshold = 0.45f,
                    minSilenceDuration = minSilenceDuration,
                    minSpeechDuration = 0.25f,
                    windowSize = VAD_WINDOW_SAMPLES,
                    maxSpeechDuration = maxSpeechDuration,
                ),
                sampleRate = SAMPLE_RATE,
                numThreads = 1,
                provider = "cpu",
                debug = false,
            )
            Vad(assetManager = null, config = cfg)
        } catch (t: Throwable) {
            Log.w(tag, "Failed to init Silero VAD, using RMS fallback: ${t.message}")
            null
        }
    }

    private fun ensureRecognizerLoadedLocked(pack: SttModelPack, langHint: String): OfflineRecognizer {
        val whisperLang = if (pack.type == SttModelType.WHISPER && langHint != "auto" && langHint.isNotBlank()) {
            langHint.substringBefore('-').lowercase()
        } else {
            ""
        }
        val key = if (whisperLang.isEmpty()) pack.id else "${pack.id}:$whisperLang"
        if (loadedKey == key && loadedRecognizer != null) {
            return loadedRecognizer!!
        }
        unloadRecognizerLocked()

        val dir = File(sttDir, pack.id)
        val tokensFile = findTokensFile(dir) ?: error("Missing tokens.txt for ASR model ${pack.id}.")
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)

        val modelCfg = when (pack.type) {
            SttModelType.NEMO_TRANSDUCER -> {
                val enc = findOnnx(dir, "encoder") ?: error("Missing encoder .onnx for ${pack.id}.")
                val dec = findOnnx(dir, "decoder") ?: error("Missing decoder .onnx for ${pack.id}.")
                val join = findOnnx(dir, "joiner") ?: error("Missing joiner .onnx for ${pack.id}.")
                OfflineModelConfig(
                    transducer = OfflineTransducerModelConfig(
                        encoder = enc.absolutePath,
                        decoder = dec.absolutePath,
                        joiner = join.absolutePath,
                    ),
                    tokens = tokensFile.absolutePath,
                    modelType = "nemo_transducer",
                    numThreads = threads,
                    provider = "cpu",
                    debug = false,
                )
            }
            SttModelType.WHISPER -> {
                val enc = findOnnx(dir, "encoder") ?: error("Missing Whisper encoder .onnx for ${pack.id}.")
                val dec = findOnnx(dir, "decoder") ?: error("Missing Whisper decoder .onnx for ${pack.id}.")
                OfflineModelConfig(
                    whisper = OfflineWhisperModelConfig(
                        encoder = enc.absolutePath,
                        decoder = dec.absolutePath,
                        language = whisperLang,
                        task = "transcribe",
                        tailPaddings = -1,
                    ),
                    tokens = tokensFile.absolutePath,
                    numThreads = threads,
                    provider = "cpu",
                    debug = false,
                )
            }
            SttModelType.TINY_ASR -> error("TinyASR uses native TinyAsrBridge, not Sherpa OfflineRecognizer.")
        }

        val cfg = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = SAMPLE_RATE, featureDim = 80),
            modelConfig = modelCfg,
            decodingMethod = "greedy_search",
        )
        Log.i(tag, "Loading Sherpa-ONNX ASR model $key (threads=$threads)")
        val rec = OfflineRecognizer(assetManager = null, config = cfg)
        loadedKey = key
        loadedRecognizer = rec
        return rec
    }

    private fun resolveTinyAsrModelFile(packId: String): File? {
        val catalogModel = File(File(sttDir, packId), "model.tzf")
        if (catalogModel.isFile && catalogModel.length() > 1_000_000L) return catalogModel
        // Standalone `.tzf.gz` file in sttDir: lazily gunzip into cache only when actually selected by router!
        val gzFile = File(sttDir, packId)
        if (gzFile.isFile && gzFile.name.lowercase().endsWith(".tzf.gz")) {
            val cacheDir = File(context.cacheDir, "tinyasr_unpacked").apply { mkdirs() }
            val outTzf = File(cacheDir, "${gzFile.name.removeSuffix(".gz")}.tzf")
            if (outTzf.isFile && outTzf.length() > 1_000_000L && outTzf.lastModified() >= gzFile.lastModified()) {
                return outTzf
            }
            gunzipFileSafely(gzFile, outTzf, maxBytes = 120L * 1024L * 1024L)
            return outTzf
        }
        return null
    }

    /**
     * Multi-pack TinyASR loader with deterministic routing, corrupt-companion isolation,
     * authoritative `recognizer.langs()` verification, and fail-closed restricted `tinylid.bin.gz`.
     */
    private fun ensureTinyAsrLoadedLocked(
        pack: SttModelPack,
        allowedLanguages: List<String>,
        langHint: String,
    ) {
        if (!TinyAsrBridge.isAvailable) {
            error("Native TinyASR runtime (libtinyasr_jni.so) is not available on this ABI.")
        }
        val normAllowed = allowedLanguages
            .map { TinyAsrRoutePlanner.normalizeLangCode(it) }
            .filter { it.isNotEmpty() && it != "auto" }
            .distinct()
        val normHint = TinyAsrRoutePlanner.normalizeLangCode(langHint).takeIf { it.isNotEmpty() && it != "auto" }
        val companions = discoverInstalledTinyAsrCompanions(activePackId = pack.id)
        val sig = "${pack.id}|${normAllowed.joinToString(",")}|${normHint.orEmpty()}|${companions.joinToString(",") { it.id }}|${isTinyLidInstalled()}"
        if (loadedTinyAsrSignature == sig && loadedTinyAsrPacks.isNotEmpty()) {
            return
        }
        unloadTinyAsrLocked()

        val vad = when {
            tinyAsrVadFile.isFile && tinyAsrVadFile.length() > 100_000L -> tinyAsrVadFile
            vadFile.isFile && vadFile.length() > 100_000L -> vadFile
            else -> error("Missing Silero VAD file for TinyASR.")
        }
        val threads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)

        // 1) Open active pack (index 0) and inspect its authoritative recognizer.langs()
        val activeFile = resolveTinyAsrModelFile(pack.id) ?: error("Missing model.tzf for ${pack.id}.")
        val activeHandle = TinyAsrBridge.nativeLoadModel(activeFile.absolutePath, vad.absolutePath, threads)
        if (activeHandle == 0L) {
            error("Failed to initialize Telegram TinyASR model (${pack.id}).")
        }
        val activeLangs = TinyAsrBridge.nativeGetLanguages(activeHandle)
            .split(",")
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        loadedTinyAsrPacks.add(LoadedTinyAsrPack(id = pack.id, handle = activeHandle, langs = activeLangs))
        Log.i(tag, "Loaded active TinyASR ${pack.id} langs=$activeLangs threads=$threads")

        // 2) Plan multi-pack routes deterministically against active pack + installed companions
        val planned = TinyAsrRoutePlanner.planPackRoutes(
            activeLangs = activeLangs,
            companions = companions,
            allowed = normAllowed,
            hint = normHint,
            maxPacks = TinyAsrRoutePlanner.MAX_LOADED_PACKS,
            activeId = pack.id,
        )

        // 3) Open each selected companion pack (same thread count); skip damaged companions with a warning!
        val packIndexById = HashMap<String, Int>().apply { put(pack.id, 0) }
        for (comp in planned.selectedCompanions) {
            try {
                val compFile = resolveTinyAsrModelFile(comp.id)
                if (compFile == null) {
                    Log.w(tag, "Skipping companion TinyASR pack ${comp.id}: model file missing")
                    continue
                }
                val compHandle = TinyAsrBridge.nativeLoadModel(compFile.absolutePath, vad.absolutePath, threads)
                if (compHandle == 0L) {
                    Log.w(tag, "Skipping damaged companion TinyASR pack ${comp.id}: native load failed")
                    continue
                }
                val compLangs = TinyAsrBridge.nativeGetLanguages(compHandle)
                    .split(",")
                    .map { it.trim() }
                    .filter { it.isNotEmpty() }
                if (compLangs.isEmpty()) {
                    Log.w(tag, "Skipping companion TinyASR pack ${comp.id}: empty recognizer.langs()")
                    runCatching { TinyAsrBridge.nativeFreeModel(compHandle) }
                    continue
                }
                val idx = loadedTinyAsrPacks.size
                loadedTinyAsrPacks.add(LoadedTinyAsrPack(id = comp.id, handle = compHandle, langs = compLangs))
                packIndexById[comp.id] = idx
                Log.i(tag, "Loaded companion TinyASR #$idx ${comp.id} langs=$compLangs threads=$threads")
            } catch (t: Throwable) {
                Log.w(tag, "Skipping corrupt companion TinyASR pack ${comp.id}: ${t.message}")
            }
        }

        // 4) Verify every routed language against its opened pack's authoritative recognizer.langs()
        val verifiedRoutes = mutableListOf<TinyAsrRoutePlanner.PackRoute>()
        for (route in planned.routes) {
            val loadedIdx = packIndexById[route.packId] ?: continue
            val loadedPack = loadedTinyAsrPacks.getOrNull(loadedIdx) ?: continue
            if (TinyAsrRoutePlanner.matchModelLanguageCode(loadedPack.langs, route.lang) != null) {
                verifiedRoutes.add(route.copy(ownerPack = loadedIdx))
            } else {
                Log.w(tag, "Companion ${route.packId} authoritative langs ${loadedPack.langs} missing routed lang ${route.lang}")
            }
        }
        // If single-language or no allowed overlap, keep active pack routes so active pack still functions cleanly
        if (verifiedRoutes.isEmpty() && activeLangs.isNotEmpty()) {
            val fallbackLang = normHint?.takeIf { TinyAsrRoutePlanner.matchModelLanguageCode(activeLangs, it) != null }
                ?: TinyAsrRoutePlanner.normalizeLangCode(activeLangs.first())
            verifiedRoutes.add(TinyAsrRoutePlanner.PackRoute(lang = fallbackLang, ownerPack = 0, packId = pack.id))
        }
        loadedTinyAsrRoutes = verifiedRoutes

        val chosen = verifiedRoutes.map { it.lang }

        // 5) Load restricted LidModel ONLY if chosen has 2+ languages; FAIL CLOSED if missing or corrupt!
        if (chosen.size >= 2) {
            if (!tinyLidFile.isFile) {
                unloadTinyAsrLocked()
                throw TinyLidUnavailableException(
                    "Multi-language TinyASR (${chosen.joinToString(", ")}) requires tinylid.bin.gz (3.9 MB). Please download it first.",
                    missingFile = true,
                )
            }
            if (!verifyTinyLidIntegrity()) {
                unloadTinyAsrLocked()
                throw TinyLidUnavailableException(
                    "tinylid.bin.gz failed size/SHA-256 verification (corrupt file). Please re-download TinyLID.",
                    missingFile = true,
                )
            }
            try {
                val backend = TinyAsrBridge.NativeLidBackend(
                    lidPath = tinyLidFile.absolutePath,
                    vadPath = vad.absolutePath,
                    threads = threads.coerceAtMost(2),
                )
                loadedRestrictedLid = RestrictedLidDetector(
                    backend = backend,
                    rawCandidates = chosen,
                    minSpeechSamples = TinyAsrRoutePlanner.MIN_LID_SPEECH_SAMPLES,
                )
                Log.i(tag, "Restricted TinyLID active for candidates=$chosen (primary=${loadedRestrictedLid?.previous})")
            } catch (t: Throwable) {
                unloadTinyAsrLocked()
                if (t is TinyLidUnavailableException) throw t
                throw TinyLidUnavailableException("Failed to initialize TinyLID detector: ${t.message}")
            }
        } else {
            loadedRestrictedLid = null
        }
        loadedTinyAsrSignature = sig
    }

    private fun transcribeWithTinyAsrLocked(
        pack: SttModelPack,
        samples: FloatArray,
        langHint: String,
        allowedLanguages: List<String>,
        vocabulary: String,
        t0: Long,
    ): SttResult {
        ensureTinyAsrLoadedLocked(pack, allowedLanguages, langHint)
        val explicitOverride = TinyAsrRoutePlanner.normalizeLangCode(langHint)
            .takeIf { it.isNotEmpty() && it != "auto" }

        // 1) Resolve utterance language (explicit override OR restricted detector OR single configured language)
        val selectedLang: String = when {
            explicitOverride != null -> explicitOverride
            loadedTinyAsrRoutes.size >= 2 -> {
                val det = loadedRestrictedLid
                    ?: throw TinyLidUnavailableException("TinyLID detector is required for multi-language TinyASR.", missingFile = true)
                det.detect(samples)
            }
            else -> loadedTinyAsrRoutes.firstOrNull()?.lang
                ?: TinyAsrRoutePlanner.normalizeLangCode(loadedTinyAsrPacks.first().langs.firstOrNull() ?: "en")
        }

        // 2) Normalize (`iw` -> `he`) and dispatch to owning pack in `pack_routes`
        //    (falling back to scanning all loaded packs for explicit overrides)
        val normLang = TinyAsrRoutePlanner.normalizeLangCode(selectedLang)
        var targetPack: LoadedTinyAsrPack? = loadedTinyAsrRoutes
            .firstOrNull {
                it.lang == normLang || TinyAsrRoutePlanner.baseLangCode(it.lang) == TinyAsrRoutePlanner.baseLangCode(normLang)
            }
            ?.let { loadedTinyAsrPacks.getOrNull(it.ownerPack) }

        if (targetPack == null) {
            targetPack = loadedTinyAsrPacks.firstOrNull { p ->
                TinyAsrRoutePlanner.matchModelLanguageCode(p.langs, normLang) != null
            } ?: loadedTinyAsrPacks.first()
        }

        val modelLang = TinyAsrRoutePlanner.matchModelLanguageCode(targetPack.langs, normLang)
            ?: targetPack.langs.firstOrNull()
            ?: "en"

        val rawJson = TinyAsrBridge.nativeTranscribe(targetPack.handle, modelLang, samples, beam = 4, vocabulary = vocabulary)
        val cleaned = TinyAsrBridge.parseTranscriptJson(rawJson)
        val detLang = TinyAsrRoutePlanner.normalizeLangCode(
            explicitOverride ?: normLang.ifBlank { modelLang }
        )
        val dur = (System.currentTimeMillis() - t0).coerceAtLeast(1L)
        val coveredBadge = if (loadedTinyAsrRoutes.size >= 2) {
            "TinyASR · ${loadedTinyAsrRoutes.joinToString(", ") { it.lang.uppercase() }}"
        } else {
            pack.engineBadge
        }
        Log.i(tag, "TinyASR (pack=${targetPack.id}, lang=$modelLang, routes=${loadedTinyAsrRoutes.size}) ${dur}ms [$detLang]: chars=${cleaned.length}")
        return SttResult(cleaned, detLang, coveredBadge, dur)
    }

    private fun unloadTinyAsrLocked() {
        for (p in loadedTinyAsrPacks) {
            if (p.handle != 0L) {
                runCatching { TinyAsrBridge.nativeFreeModel(p.handle) }
            }
        }
        loadedTinyAsrPacks.clear()
        loadedTinyAsrRoutes = emptyList()
        loadedTinyAsrSignature = null
        loadedRestrictedLid?.let { runCatching { it.close() } }
        loadedRestrictedLid = null
    }

    private fun unloadRecognizerLocked() {
        try {
            loadedRecognizer?.release()
        } catch (_: Throwable) {
        }
        loadedRecognizer = null
        loadedKey = null
    }

    private fun findOnnx(dir: File, keyword: String): File? {
        val matches = dir.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".onnx", ignoreCase = true) && it.name.contains(keyword, ignoreCase = true) }
            .orEmpty()
        return matches.firstOrNull { it.name.contains("int8", ignoreCase = true) } ?: matches.firstOrNull()
    }

    private fun findTokensFile(dir: File): File? {
        val files = dir.listFiles()?.filter { it.isFile && it.name.endsWith("tokens.txt", ignoreCase = true) }.orEmpty()
        return files.firstOrNull { it.name.equals("tokens.txt", ignoreCase = true) } ?: files.firstOrNull()
    }

    fun release() {
        stopRecording()
        unloadRecognizerLocked()
        unloadTinyAsrLocked()
    }
}

private class FloatArrayList(initialCapacity: Int) {
    private var data = FloatArray(initialCapacity.coerceAtLeast(1024))
    var size: Int = 0
        private set

    fun append(src: FloatArray, count: Int) {
        val needed = size + count
        if (needed > data.size) {
            data = data.copyOf(maxOf(data.size * 2, needed))
        }
        System.arraycopy(src, 0, data, size, count)
        size = needed
    }

    fun clear() {
        size = 0
    }

    fun toFloatArray(): FloatArray = data.copyOf(size)
}
