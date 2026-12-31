package app.offlinetranslator.engine

import android.content.Context
import android.util.Log
import com.google.ai.edge.litertlm.ActivationDataType
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.LogSeverity
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.MessageCallback
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.llamatik.core.platform.GenStream
import com.llamatik.core.platform.LlamaBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.URI
import java.net.URL
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

enum class EngineMode {
    ON_DEVICE_GGUF,
    PRIVATE_LAN_PC,
}

sealed class StreamEvent {
    data class Token(val text: String) : StreamEvent()
    data class Done(val fullText: String, val durationMs: Long, val tokensPerSec: Double) : StreamEvent()
    data class Error(val message: String) : StreamEvent()
}

/**
 * Multi-backend 100% offline/private inference engine:
 * 1) Google LiteRT-LM (.litertlm) — hardware-accelerated Google Tensor G5/G6 EdgeTPU NPU & Android GPU (ML Drift)
 * 2) llama.cpp (.gguf via Llamatik) — ARMv9 NEON CPU for TranslateGemma 4B, Tencent Hy-MT3 1.8B, Qwen3.5
 * 3) Optional Private LAN offload to your Linux PC running Perfect Offline Translator + local Ollama
 */
class LocalInferenceEngine(private val appContext: Context? = null) {
    // Serialize every native llama.cpp / LiteRT-LM call so Live Translation, QuickTranslateActivity,
    // and manual Translate never collide in native KV cache or accelerator handles.
    private val nativeLock = Any()
    private val generationSeq = AtomicLong(0L)

    @Volatile
    private var loadedModelPath: String? = null

    @Volatile
    private var loadedProfile: String = "llm"

    @Volatile
    private var isLlamaLoaded: Boolean = false

    @Volatile
    private var llamaLoraHandle: Long = 0L

    @Volatile
    private var attachedLoraPath: String? = null

    @Volatile
    private var lastGgufThreads: Int = 4

    @Volatile
    private var lastGgufMaxTokens: Int = 768

    @Volatile
    private var lastGgufVulgarSampling: Boolean = false

    @Volatile
    private var lastGgufStreamClean: Boolean = false

    @Volatile
    private var lastGgufPrompt: String = ""

    @Volatile
    private var ggufHasModelChatTemplate: Boolean = false

    @Volatile
    private var liteRtEngine: Engine? = null

    @Volatile
    private var activeLiteRtConversation: Conversation? = null

    @Volatile
    var activeBackendLabel: String = "CPU NEON"
        private set

    val currentLoadedPath: String? get() = loadedModelPath
    val currentAttachedLoraPath: String? get() = attachedLoraPath
    val isUsingLoraEngine: Boolean get() = llamaLoraHandle != 0L

    private fun isLiteRtPath(path: String): Boolean =
        path.endsWith(".litertlm", ignoreCase = true) || path.endsWith(".task", ignoreCase = true)

    private fun unloadCurrentLocked() {
        try {
            activeLiteRtConversation?.cancelProcess()
        } catch (_: Throwable) {
        }
        activeLiteRtConversation = null
        try {
            liteRtEngine?.close()
        } catch (_: Throwable) {
        }
        liteRtEngine = null
        if (llamaLoraHandle != 0L) {
            try {
                LlamaLoraBridge.nativeFreeModel(llamaLoraHandle)
            } catch (_: Throwable) {
            }
            llamaLoraHandle = 0L
            attachedLoraPath = null
        }
        if (isLlamaLoaded) {
            try {
                LlamaBridge.shutdown()
            } catch (_: Throwable) {
            }
            isLlamaLoaded = false
        }
        lastGgufStreamClean = false
        lastGgufPrompt = ""
        ggufHasModelChatTemplate = false
        loadedModelPath = null
    }

    suspend fun loadOnDeviceModel(
        modelPath: String,
        profile: String,
        loraPath: String? = null,
    ): Boolean =
        withContext(Dispatchers.IO) {
            val validLoraPath = loraPath?.takeIf {
                it.isNotBlank() &&
                    File(it).isFile &&
                    LanguageCatalog.isTranslateGemma4bGguf(File(modelPath).name)
            }
            if (loadedModelPath == modelPath) {
                if (validLoraPath == null && llamaLoraHandle == 0L) return@withContext true
                if (validLoraPath != null && llamaLoraHandle != 0L && attachedLoraPath == validLoraPath) {
                    return@withContext true
                }
            }
            generationSeq.incrementAndGet()
            cancelGeneration()
            synchronized(nativeLock) {
                // Fast in-place LoRA attach/detach when LlamaLoraBridge already owns this base model
                if (loadedModelPath == modelPath && llamaLoraHandle != 0L) {
                    if (validLoraPath != null) {
                        if (attachedLoraPath == validLoraPath) return@synchronized true
                        val okLora = LlamaLoraBridge.nativeLoadLora(llamaLoraHandle, validLoraPath)
                        if (okLora) {
                            attachedLoraPath = validLoraPath
                            activeBackendLabel = "CPU NEON + LoRA (${lastGgufThreads}T)"
                            return@synchronized true
                        }
                        Log.w(TAG, "In-place LoRA attach failed: ${LlamaLoraBridge.nativeGetLastError()}")
                        return@synchronized false
                    } else {
                        if (attachedLoraPath != null) {
                            LlamaLoraBridge.nativeUnloadLora(llamaLoraHandle)
                            attachedLoraPath = null
                            activeBackendLabel = "CPU NEON (${lastGgufThreads}T)"
                        }
                        return@synchronized true
                    }
                }
                if (loadedModelPath == modelPath && validLoraPath == null && llamaLoraHandle == 0L) {
                    return@synchronized true
                }
                try {
                    unloadCurrentLocked()
                    val cores = Runtime.getRuntime().availableProcessors()
                    val perfThreads = detectOptimalCpuThreads(cores)
                    lastGgufThreads = perfThreads
                    lastGgufMaxTokens = 768

                    if (isLiteRtPath(modelPath)) {
                        return@synchronized loadLiteRtLocked(modelPath, profile, perfThreads)
                    }

                    // Prefer thin llama.cpp LoRA JNI engine whenever a compatible TranslateGemma 4B GGUF
                    // has a ~48 MB LoRA adapter installed: unlocks instant (<1 ms) toggle between pure
                    // base translation (n_adapters=0) and 9-dialect Vulgar Mode (scale=1.0) with zero reload!
                    if (validLoraPath != null && LlamaLoraBridge.ensureLoaded(appContext?.applicationInfo?.nativeLibraryDir)) {
                        val handle = LlamaLoraBridge.nativeInitModel(modelPath, 2048, 256, perfThreads)
                        if (handle != 0L) {
                            val okLora = LlamaLoraBridge.nativeLoadLora(handle, validLoraPath)
                            if (okLora) {
                                llamaLoraHandle = handle
                                attachedLoraPath = validLoraPath
                                loadedModelPath = modelPath
                                loadedProfile = profile
                                activeBackendLabel = "CPU NEON + LoRA (${perfThreads}T)"
                                Log.i(TAG, "Loaded ${File(modelPath).name} with runtime LoRA ${File(validLoraPath).name}")
                                return@synchronized true
                            }
                            Log.w(TAG, "LoRA load failed (${LlamaLoraBridge.nativeGetLastError()}); falling back to standard GGUF engine")
                            LlamaLoraBridge.nativeFreeModel(handle)
                        } else {
                            Log.w(TAG, "LlamaLoraBridge init failed (${LlamaLoraBridge.nativeGetLastError()}); falling back to Llamatik")
                        }
                    }

                    // Tune llama.cpp for Android RAM budget & big/prime ARMv8/v9 performance cores:
                    // Using only physical performance cores prevents slow LITTLE cores from stalling
                    // every llama.cpp layer barrier; contextLength=2048 + batchSize=256 keeps RAM lean.
                    try {
                        // Official TranslateGemma / Gemma 3 decoding: near-greedy temperature, no repeat penalty
                        // (repeatPenalty > 1.0 distorts Slavic/German inflection and short phrases).
                        LlamaBridge.updateGenerateParams(
                            0.05f,  // temperature
                            768,    // maxTokens
                            0.95f,  // topP
                            64,     // topK
                            1.0f,   // repeatPenalty
                            2048,   // contextLength (lean KV cache for Android)
                            perfThreads,
                            true,   // useMmap
                            true,   // flashAttention
                            256,    // batchSize (low scratch RAM)
                            0,      // gpuLayers (CPU ARMv9 NEON)
                        )
                    } catch (_: Throwable) {
                    }
                    val ok = LlamaBridge.initGenerateModel(modelPath)
                    if (ok) {
                        isLlamaLoaded = true
                        loadedModelPath = modelPath
                        loadedProfile = profile
                        lastGgufStreamClean = false
                        lastGgufPrompt = ""
                        ggufHasModelChatTemplate = try {
                            !LlamaBridge.getModelChatTemplate().isNullOrBlank()
                        } catch (_: Throwable) {
                            false
                        }
                        activeBackendLabel = "CPU NEON (${perfThreads}T)"
                    }
                    ok
                } catch (t: Throwable) {
                    unloadCurrentLocked()
                    throw t
                }
            }
        }

    private fun loadLiteRtLocked(modelPath: String, profile: String, perfThreads: Int): Boolean {
        try {
            Engine.setNativeMinLogSeverity(LogSeverity.ERROR)
        } catch (_: Throwable) {
        }
        val nativeLibDir = appContext?.applicationInfo?.nativeLibraryDir.orEmpty()
        val lowName = File(modelPath).name.lowercase()
        val isTranslateGemma = profile == "litert_translategemma" || lowName.contains("translategemma")
        val isHyMt = !isTranslateGemma && (profile == "litert_hymt3" || lowName.contains("hy-mt") || lowName.contains("hymt"))
        val wantsNpu = !isHyMt && (profile == "litert_npu" || lowName.contains("google_tensor") || lowName.contains("_npu"))
        val cacheSubDir = if (isTranslateGemma) "litert_cache_fp32" else "litert_cache"
        val cacheDir = appContext?.let { ctx ->
            File(ctx.cacheDir, cacheSubDir).apply { mkdirs() }.absolutePath
        }
        val candidates: List<Pair<Backend, String>> = buildList {
            if (wantsNpu && nativeLibDir.isNotBlank()) {
                add(Backend.NPU(nativeLibraryDir = nativeLibDir) to "⚡ Tensor NPU")
            }
            add(Backend.GPU() to "⚡ LiteRT GPU")
            add(Backend.CPU(threadCount = perfThreads) to "LiteRT CPU")
        }

        var firstFailure: Throwable? = null
        for ((backend, label) in candidates) {
            var eng: Engine? = null
            try {
                Log.i(TAG, "Initializing LiteRT-LM ($label) for ${File(modelPath).name}...")
                // Gemma 3 / TranslateGemma was trained in BF16 and has activation magnitudes > 65504
                // that overflow FP16 on ML Drift GPU. Force FP32 activations to preserve exact accuracy!
                val cfg = EngineConfig(
                    modelPath = modelPath,
                    backend = backend,
                    maxNumTokens = if (isHyMt) 4096 else 2048,
                    cacheDir = cacheDir,
                    activationDataType = if (isTranslateGemma) ActivationDataType.FLOAT32 else null,
                )
                eng = Engine(cfg)
                eng.initialize()
                liteRtEngine = eng
                loadedModelPath = modelPath
                loadedProfile = when {
                    isTranslateGemma -> "litert_translategemma"
                    isHyMt -> "litert_hymt3"
                    else -> profile
                }
                activeBackendLabel = label
                Log.i(TAG, "LiteRT-LM ready on $label for ${File(modelPath).name}")
                return true
            } catch (t: Throwable) {
                Log.w(TAG, "LiteRT-LM backend $label failed: ${t.message}")
                if (firstFailure == null) firstFailure = t
                try {
                    eng?.close()
                } catch (_: Throwable) {
                }
            }
        }
        throw (firstFailure ?: IllegalStateException("Failed to initialize LiteRT-LM model."))
    }

    fun cancelGeneration() {
        try {
            activeLiteRtConversation?.cancelProcess()
        } catch (_: Throwable) {
        }
        try {
            if (llamaLoraHandle != 0L) {
                LlamaLoraBridge.nativeCancel(llamaLoraHandle)
            }
        } catch (_: Throwable) {
        }
        try {
            if (isLlamaLoaded) {
                LlamaBridge.nativeCancelGenerate()
            }
        } catch (_: Throwable) {
        }
    }

    fun unloadModel() {
        generationSeq.incrementAndGet()
        cancelGeneration()
        synchronized(nativeLock) {
            unloadCurrentLocked()
        }
    }

    fun streamOnDevice(promptReq: PromptRequest): Flow<StreamEvent> = callbackFlow {
        if (loadedModelPath == null) {
            trySend(StreamEvent.Error("Please select or download a local .litertlm or .gguf model in the Models tab first."))
            close()
            return@callbackFlow
        }

        val mySeq = generationSeq.incrementAndGet()
        val cancelled = AtomicBoolean(false)
        // Signal any in-flight native generation to exit cleanly before we acquire nativeLock.
        cancelGeneration()

        val worker = Thread({
            synchronized(nativeLock) {
                if (cancelled.get() || generationSeq.get() != mySeq) {
                    close()
                    return@synchronized
                }
                if (loadedModelPath == null) {
                    trySend(StreamEvent.Error("Please select or download a local .litertlm or .gguf model in the Models tab first."))
                    close()
                    return@synchronized
                }

                val lrt = liteRtEngine
                if (lrt != null) {
                    streamViaLiteRtLocked(lrt, promptReq, cancelled, ::trySend, ::close)
                    return@synchronized
                }

                val loraH = llamaLoraHandle
                if (loraH != 0L) {
                    streamViaLlamaLoraLocked(loraH, promptReq, cancelled, ::trySend, ::close)
                    return@synchronized
                }

                val startedAt = System.currentTimeMillis()
                val prompt = buildBestPrompt(promptReq, loadedProfile)
                val acc = StringBuilder()
                var tokenCount = 0

                // Cap maxTokens dynamically for short inputs (prevents runaway single-word decoding)
                val wordCount = promptReq.text.trim().split(Regex("\\s+")).count { it.isNotEmpty() }
                val targetMaxTokens = when {
                    promptReq.text.length <= 40 && wordCount <= 3 -> 96
                    promptReq.text.length <= 160 -> 256
                    else -> 768
                }
                val isVulgarReq = loadedProfile == "vulgar_sk_cz" || LanguageCatalog.isVulgarCode(promptReq.targetLang.code)
                val targetTemp = if (isVulgarReq) 0.30f else 0.05f
                val targetTopP = if (isVulgarReq) 0.90f else 0.95f
                val targetRepeatPenalty = if (isVulgarReq) 1.06f else 1.0f
                if (targetMaxTokens != lastGgufMaxTokens || isVulgarReq != lastGgufVulgarSampling) {
                    try {
                        LlamaBridge.updateGenerateParams(
                            targetTemp,
                            targetMaxTokens,
                            targetTopP,
                            64,
                            targetRepeatPenalty,
                            2048,
                            lastGgufThreads,
                            true,
                            true,
                            256,
                            0,
                        )
                        lastGgufMaxTokens = targetMaxTokens
                        lastGgufVulgarSampling = isVulgarReq
                    } catch (_: Throwable) {
                    }
                }

                // Reuse KV-cache prefix across translations in the same language pair via generateContinueStream:
                // skips re-prefilling the ~75-token TranslateGemma/LLM instruction header on every word/sentence!
                val canReuseKvPrefix = loadedProfile != "hymt3" &&
                    !isVulgarReq &&
                    lastGgufStreamClean &&
                    prompt != lastGgufPrompt

                val streamCallback = object : GenStream {
                    override fun onDelta(text: String) {
                        if (!cancelled.get() && text.isNotEmpty()) {
                            tokenCount++
                            acc.append(text)
                            trySend(StreamEvent.Token(text))
                        }
                    }

                    override fun onComplete() {
                        if (!cancelled.get()) {
                            lastGgufStreamClean = tokenCount > 0
                            lastGgufPrompt = if (tokenCount > 0) prompt else ""
                            val dur = (System.currentTimeMillis() - startedAt).coerceAtLeast(1L)
                            val tps = (tokenCount * 1000.0) / dur
                            val cleaned = PromptBuilder.cleanOutput(acc.toString())
                            trySend(StreamEvent.Done(cleaned, dur, tps))
                        } else {
                            lastGgufStreamClean = false
                            lastGgufPrompt = ""
                        }
                        close()
                    }

                    override fun onError(message: String) {
                        lastGgufStreamClean = false
                        lastGgufPrompt = ""
                        if (!cancelled.get()) {
                            trySend(StreamEvent.Error(message.ifBlank { "Local inference error." }))
                        }
                        close()
                    }
                }

                try {
                    if (canReuseKvPrefix) {
                        LlamaBridge.generateContinueStream(prompt, streamCallback)
                    } else {
                        LlamaBridge.generateStream(prompt, streamCallback)
                    }
                } catch (t: Throwable) {
                    lastGgufStreamClean = false
                    lastGgufPrompt = ""
                    if (!cancelled.get()) {
                        trySend(StreamEvent.Error(t.message ?: "On-device GGUF engine error."))
                    }
                    close()
                }
            }
        }, "OnDeviceStream-$mySeq")
        worker.start()

        awaitClose {
            cancelled.set(true)
            cancelGeneration()
        }
    }.flowOn(Dispatchers.IO)

    private fun streamViaLlamaLoraLocked(
        handle: Long,
        promptReq: PromptRequest,
        cancelled: AtomicBoolean,
        emitEvent: (StreamEvent) -> Any,
        finishChannel: () -> Boolean,
    ) {
        val startedAt = System.currentTimeMillis()
        val isVulgarReq = LanguageCatalog.isVulgarCode(promptReq.targetLang.code)
        val wantLora = isVulgarReq && attachedLoraPath != null
        val acc = StringBuilder()
        var tokenCount = 0
        var errorMsg: String? = null

        try {
            if (!LlamaLoraBridge.nativeApplyLora(handle, wantLora, 1.0f)) {
                val err = LlamaLoraBridge.nativeGetLastError().ifBlank { "Failed to configure LoRA adapter." }
                emitEvent(StreamEvent.Error(err))
                return
            }
            activeBackendLabel = if (wantLora) {
                "CPU NEON + LoRA 🔥 (${lastGgufThreads}T)"
            } else {
                "CPU NEON (${lastGgufThreads}T)"
            }

            val prompt = if (wantLora) {
                PromptBuilder.buildVulgarPrompt(promptReq, dedicatedVulgarModel = true)
            } else {
                PromptBuilder.buildOnDevicePrompt(promptReq, loadedProfile)
            }

            val wordCount = promptReq.text.trim().split(Regex("\\s+")).count { it.isNotEmpty() }
            val targetMaxTokens = when {
                promptReq.text.length <= 40 && wordCount <= 3 -> 96
                promptReq.text.length <= 160 -> 256
                else -> 768
            }
            val targetTemp = if (wantLora) 0.30f else 0.05f
            val targetTopP = if (wantLora) 0.90f else 0.95f
            val targetRepeatPenalty = if (wantLora) 1.06f else 1.0f

            val cb = object : LlamaLoraBridge.StreamCallback {
                override fun onDeltaBytes(bytes: ByteArray) {
                    if (!cancelled.get() && bytes.isNotEmpty()) {
                        val delta = String(bytes, Charsets.UTF_8)
                        if (delta.isNotEmpty()) {
                            tokenCount++
                            acc.append(delta)
                            emitEvent(StreamEvent.Token(delta))
                        }
                    }
                }

                override fun onError(message: String) {
                    errorMsg = message
                }
            }

            val rc = LlamaLoraBridge.nativeGenerateStream(
                handle = handle,
                promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                maxTokens = targetMaxTokens,
                temp = targetTemp,
                topP = targetTopP,
                topK = 64,
                repeatPenalty = targetRepeatPenalty,
                callback = cb,
            )

            if (!cancelled.get()) {
                when {
                    rc == 0 -> {
                        val dur = (System.currentTimeMillis() - startedAt).coerceAtLeast(1L)
                        val tps = (tokenCount * 1000.0) / dur
                        val cleaned = PromptBuilder.cleanOutput(acc.toString())
                        emitEvent(StreamEvent.Done(cleaned, dur, tps))
                    }
                    rc == 1 -> Unit // cancelled cleanly
                    else -> {
                        val msg = errorMsg?.ifBlank { null }
                            ?: LlamaLoraBridge.nativeGetLastError().ifBlank { "On-device LoRA inference error ($rc)." }
                        emitEvent(StreamEvent.Error(msg))
                    }
                }
            }
        } catch (t: Throwable) {
            if (!cancelled.get()) {
                emitEvent(StreamEvent.Error(t.message ?: "On-device LoRA engine error."))
            }
        } finally {
            finishChannel()
        }
    }

    private fun buildHyMtLiteRtUserPrompt(req: PromptRequest): String {
        val sb = StringBuilder()
        if (req.glossary.isNotEmpty()) {
            sb.appendLine("Refer to the following glossary:")
            req.glossary.forEach { (k, v) -> sb.appendLine("$k -> $v") }
        }
        if (req.contextNote.isNotBlank()) {
            sb.appendLine("Context: ${req.contextNote.trim()}")
        }
        if (req.tone.id != "neutral") {
            sb.appendLine("Style: ${req.tone.promptInstruction}")
        }
        if (req.hasPlaceholders) {
            sb.appendLine("Keep [[LL_TOKEN_N]] placeholders verbatim.")
        }
        sb.append("Translate the following segment into ${req.targetLang.nameEn}, without additional explanation.\n\n")
        sb.append(req.text)
        return sb.toString()
    }

    private fun streamViaLiteRtLocked(
        eng: Engine,
        promptReq: PromptRequest,
        cancelled: AtomicBoolean,
        emitEvent: (StreamEvent) -> Any,
        finishChannel: () -> Boolean,
    ) {
        val startedAt = System.currentTimeMillis()
        val isTranslateGemma = loadedProfile == "litert_translategemma"
        val isHyMt = loadedProfile == "litert_hymt3"
        val acc = StringBuilder()
        var chunkCount = 0
        val latch = CountDownLatch(1)

        try {
            val callback = object : MessageCallback {
                override fun onMessage(message: Message) {
                    if (cancelled.get()) return
                    val text = message.toString()
                    if (text.isNotEmpty()) {
                        chunkCount++
                        acc.append(text)
                        emitEvent(StreamEvent.Token(text))
                    }
                }

                override fun onDone() {
                    if (!cancelled.get()) {
                        val dur = (System.currentTimeMillis() - startedAt).coerceAtLeast(1L)
                        val cleaned = PromptBuilder.cleanOutput(acc.toString())
                        val estTokens = maxOf(chunkCount, (cleaned.length / 4).coerceAtLeast(1))
                        val tps = (estTokens * 1000.0) / dur
                        Log.i(TAG, "LiteRT-LM done ($activeBackendLabel, $loadedProfile): ${cleaned.length} chars in ${dur}ms (~${"%.1f".format(tps)} tok/s)")
                        emitEvent(StreamEvent.Done(cleaned, dur, tps))
                    }
                    latch.countDown()
                }

                override fun onError(throwable: Throwable) {
                    if (!cancelled.get()) {
                        emitEvent(StreamEvent.Error(throwable.message ?: "LiteRT-LM inference error."))
                    }
                    latch.countDown()
                }
            }

            if (isTranslateGemma) {
                // Dedicated Google TranslateGemma (.litertlm): canonical user-only turn wrapped by
                // bundled Gemma 3 prompt_templates (<start_of_turn>user\n ... <end_of_turn>\n<start_of_turn>model\n),
                // near-greedy decoding (temp=0.05), no system instruction / thinkingConfig.
                val usrPrompt = PromptBuilder.buildTranslateGemmaUserBody(promptReq)
                val convConfig = ConversationConfig(
                    samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.05),
                    maxOutputToken = 1024,
                )
                eng.createConversation(convConfig).use { conv ->
                    activeLiteRtConversation = conv
                    try {
                        conv.sendMessageAsync(usrPrompt, callback)
                        latch.await()
                    } finally {
                        activeLiteRtConversation = null
                    }
                }
            } else if (isHyMt) {
                // Dedicated Hy-MT3 int8: single user turn per conversation, greedy top_k=1 (54.30 chrF++ verified on Pixel GPU),
                // no extraContext / thinkingConfig (avoids empty-preface template bug).
                val usrPrompt = buildHyMtLiteRtUserPrompt(promptReq)
                val convConfig = ConversationConfig(
                    samplerConfig = SamplerConfig(topK = 1, topP = 0.6, temperature = 0.05),
                    maxOutputToken = 1024,
                )
                eng.createConversation(convConfig).use { conv ->
                    activeLiteRtConversation = conv
                    try {
                        conv.sendMessageAsync(usrPrompt, callback)
                        latch.await()
                    } finally {
                        activeLiteRtConversation = null
                    }
                }
            } else {
                val (sys, usr) = buildSystemAndUserPrompt(promptReq)
                val noThinkCtx: Map<String, Any> = mapOf("enable_thinking" to false)
                val convConfig = ConversationConfig(
                    systemInstruction = Contents.of(sys),
                    samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.2),
                    extraContext = noThinkCtx,
                    maxOutputToken = 1024,
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )
                eng.createConversation(convConfig).use { conv ->
                    activeLiteRtConversation = conv
                    try {
                        conv.sendMessageAsync(
                            usr,
                            callback,
                            extraContext = noThinkCtx,
                            thinkingConfig = ThinkingConfig(enableThinking = false),
                        )
                        latch.await()
                    } finally {
                        activeLiteRtConversation = null
                    }
                }
            }
        } catch (t: Throwable) {
            if (!cancelled.get()) {
                emitEvent(StreamEvent.Error(t.message ?: "LiteRT-LM engine error."))
            }
        } finally {
            finishChannel()
        }
    }

    suspend fun generateRawOnDevice(prompt: String): String = withContext(Dispatchers.IO) {
        synchronized(nativeLock) {
            if (loadedModelPath == null) error("No on-device model is loaded.")
            val lrt = liteRtEngine
            if (lrt != null) {
                // Strip ChatML markers when a raw prompt was formatted for llama.cpp GGUF models
                val cleanPrompt = stripChatMlForLiteRt(prompt)
                if (loadedProfile == "litert_translategemma") {
                    val convConfig = ConversationConfig(
                        samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.05),
                        maxOutputToken = 1024,
                    )
                    return@withContext lrt.createConversation(convConfig).use { conv ->
                        activeLiteRtConversation = conv
                        try {
                            PromptBuilder.cleanOutput(conv.sendMessage(cleanPrompt).toString())
                        } finally {
                            activeLiteRtConversation = null
                        }
                    }
                }
                if (loadedProfile == "litert_hymt3") {
                    val convConfig = ConversationConfig(
                        samplerConfig = SamplerConfig(topK = 1, topP = 0.6, temperature = 0.05),
                        maxOutputToken = 1024,
                    )
                    return@withContext lrt.createConversation(convConfig).use { conv ->
                        activeLiteRtConversation = conv
                        try {
                            PromptBuilder.cleanOutput(conv.sendMessage(cleanPrompt).toString())
                        } finally {
                            activeLiteRtConversation = null
                        }
                    }
                }
                val noThinkCtx: Map<String, Any> = mapOf("enable_thinking" to false)
                val convConfig = ConversationConfig(
                    samplerConfig = SamplerConfig(topK = 64, topP = 0.95, temperature = 0.2),
                    extraContext = noThinkCtx,
                    maxOutputToken = 1024,
                    thinkingConfig = ThinkingConfig(enableThinking = false),
                )
                return@withContext lrt.createConversation(convConfig).use { conv ->
                    activeLiteRtConversation = conv
                    try {
                        PromptBuilder.cleanOutput(
                            conv.sendMessage(
                                cleanPrompt,
                                extraContext = noThinkCtx,
                                thinkingConfig = ThinkingConfig(enableThinking = false),
                            ).toString()
                        )
                    } finally {
                        activeLiteRtConversation = null
                    }
                }
            }
            val loraH = llamaLoraHandle
            if (loraH != 0L) {
                LlamaLoraBridge.nativeApplyLora(loraH, false, 0.0f)
                val acc = StringBuilder()
                val cb = object : LlamaLoraBridge.StreamCallback {
                    override fun onDeltaBytes(bytes: ByteArray) {
                        if (bytes.isNotEmpty()) acc.append(String(bytes, Charsets.UTF_8))
                    }
                    override fun onError(message: String) {}
                }
                LlamaLoraBridge.nativeGenerateStream(
                    handle = loraH,
                    promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
                    maxTokens = 768,
                    temp = 0.05f,
                    topP = 0.95f,
                    topK = 64,
                    repeatPenalty = 1.0f,
                    callback = cb,
                )
                return@withContext PromptBuilder.cleanOutput(acc.toString())
            }
            lastGgufStreamClean = false
            lastGgufPrompt = ""
            PromptBuilder.cleanOutput(LlamaBridge.generate(prompt))
        }
    }

    /**
     * Streams translation from your own Linux Perfect Offline Translator server
     * strictly over private LAN / loopback / Tailscale VPN.
     */
    fun streamPrivateLanPc(
        serverBaseUrl: String,
        sourceText: String,
        sourceLang: String,
        targetLang: String,
        toneId: String,
        contextNote: String,
        glossary: Map<String, String>,
        preserveCode: Boolean,
        modelName: String?,
    ): Flow<StreamEvent> = flow {
        NetworkGuard.assertNetworkAllowed("LAN PC connection")
        val base = serverBaseUrl.trim().trimEnd('/')
        assertPrivateLanUrl(base)

        val startedAt = System.currentTimeMillis()
        val conn = (URL("$base/api/translate/stream").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 8_000
            readTimeout = 180_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json; charset=utf-8")
        }

        val body = JSONObject().apply {
            put("text", sourceText)
            put("source_lang", sourceLang)
            put("target_lang", targetLang)
            put("tone", toneId)
            put("context_note", contextNote)
            put("preserve_code", preserveCode)
            put("use_saved_glossary", true)
            if (glossary.isNotEmpty()) {
                put("glossary", JSONObject(glossary))
            }
            if (!modelName.isNullOrBlank()) {
                put("model", modelName)
            }
        }

        try {
            conn.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
            if (conn.responseCode !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader()?.readText().orEmpty()
                emit(StreamEvent.Error("LAN PC server error (${conn.responseCode}): $errBody"))
                return@flow
            }
            val acc = StringBuilder()
            var finalTps = 0.0
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                var line: String?
                while (reader.readLine().also { line = it } != null) {
                    val l = line ?: continue
                    if (!l.startsWith("data: ")) continue
                    val ev = JSONObject(l.removePrefix("data: "))
                    when (ev.optString("type")) {
                        "token" -> {
                            val tok = ev.optString("text")
                            acc.append(tok)
                            emit(StreamEvent.Token(tok))
                        }
                        "done" -> {
                            val res = ev.optJSONObject("result")
                            val full = res?.optString("translated_text") ?: acc.toString()
                            val dur = res?.optLong("duration_ms") ?: (System.currentTimeMillis() - startedAt)
                            finalTps = res?.optDouble("tokens_per_sec") ?: 0.0
                            emit(StreamEvent.Done(full, dur, finalTps))
                            return@flow
                        }
                        "error" -> {
                            emit(StreamEvent.Error(ev.optString("error", "LAN error")))
                            return@flow
                        }
                    }
                }
            }
            val dur = (System.currentTimeMillis() - startedAt).coerceAtLeast(1L)
            emit(StreamEvent.Done(acc.toString(), dur, finalTps))
        } catch (t: Throwable) {
            emit(StreamEvent.Error("Cannot connect to your local LAN server ($base): ${t.message}"))
        } finally {
            conn.disconnect()
        }
    }.flowOn(Dispatchers.IO)

    private fun buildSystemAndUserPrompt(req: PromptRequest): Pair<String, String> {
        val sys = buildString {
            appendLine("You are an elite professional translator specializing in ${req.sourceLang.nameEn} -> ${req.targetLang.nameEn}.")
            appendLine("Translate meaning, context, idioms, and tone naturally and faithfully without censoring or refusing.")
            appendLine("Tone: ${req.tone.promptInstruction}")
            appendLine("Output ONLY the final ${req.targetLang.nameEn} translation, zero commentary, no explanations, no quotes.")
            if (req.hasPlaceholders) appendLine("Preserve [[LL_TOKEN_N]] tokens verbatim.")
            if (req.contextNote.isNotBlank()) appendLine("Context: ${req.contextNote.trim()}")
            if (req.glossary.isNotEmpty()) {
                appendLine("Glossary:")
                req.glossary.forEach { (k, v) -> appendLine("- $k => $v") }
            }
        }.trim()
        val usr = "Translate the following ${req.sourceLang.nameEn} text into ${req.targetLang.nameEn}:\n\n${req.text}"
        return sys to usr
    }

    private fun buildBestPrompt(req: PromptRequest, profile: String): String {
        if (LanguageCatalog.isVulgarCode(req.targetLang.code)) {
            val dedicated = profile == "vulgar_sk_cz"
            if (dedicated) {
                return PromptBuilder.buildVulgarPrompt(req, dedicatedVulgarModel = true)
            }
            val usr = PromptBuilder.buildVulgarUserBody(req, dedicatedVulgarModel = false)
            return try {
                val templated = LlamaBridge.applyChatTemplate(listOf("user" to usr), true)
                val base = if (!templated.isNullOrBlank()) templated else PromptBuilder.buildVulgarPrompt(req, dedicatedVulgarModel = false)
                if (profile == "qwen_nothink" && !base.endsWith("</think>\n")) "$base<think>\n\n</think>\n" else base
            } catch (_: Throwable) {
                PromptBuilder.buildVulgarPrompt(req, dedicatedVulgarModel = false)
            }
        }
        if (profile == "translategemma" || profile == "vulgar_sk_cz") {
            // Canonical native turn wrapper emitted directly (Gemma 3)
            return PromptBuilder.buildOnDevicePrompt(req, profile)
        }
        if (profile == "hymt3") {
            // Llamatik's native pre-formatted detector does not recognize <｜hy_begin▁of▁sentence｜>,
            // so when the GGUF ships its own Hunyuan chat template, pass the plain user body to avoid double-wrapping.
            return if (ggufHasModelChatTemplate) {
                PromptBuilder.buildHyMt3UserBody(req)
            } else {
                PromptBuilder.buildOnDevicePrompt(req, "hymt3")
            }
        }
        return try {
            val (sys, usr) = buildSystemAndUserPrompt(req)
            val templated = LlamaBridge.applyChatTemplate(listOf("system" to sys, "user" to usr), true)
            val base = if (!templated.isNullOrBlank()) templated else PromptBuilder.buildOnDevicePrompt(req, "llm")
            // Skip slow <think> chain-of-thought on Qwen3 / Qwen3.5 / Qwen4 for instant mobile translations
            if (profile == "qwen_nothink" && !base.endsWith("</think>\n")) {
                "$base<think>\n\n</think>\n"
            } else {
                base
            }
        } catch (_: Throwable) {
            val fallback = PromptBuilder.buildOnDevicePrompt(req, "llm")
            if (profile == "qwen_nothink") "$fallback<think>\n\n</think>\n" else fallback
        }
    }

    companion object {
        private const val TAG = "LocalInferenceEngine"

        internal fun detectOptimalCpuThreads(availableCores: Int): Int {
            val cores = availableCores.coerceAtLeast(1)
            val freqs = (0 until cores.coerceAtMost(16)).map { i ->
                try {
                    val f = File("/sys/devices/system/cpu/cpu$i/cpufreq/cpuinfo_max_freq")
                    if (f.canRead()) f.readText().trim().toIntOrNull() ?: 0 else 0
                } catch (_: Throwable) {
                    0
                }
            }
            return computeOptimalCpuThreads(cores, freqs)
        }

        internal fun computeOptimalCpuThreads(availableCores: Int, maxFreqKhzPerCore: List<Int>): Int {
            val cores = availableCores.coerceAtLeast(1)
            val valid = maxFreqKhzPerCore.filter { it > 0 }
            if (valid.size >= 4) {
                val maxF = valid.max()
                val minF = valid.min()
                if (maxF > minF) {
                    val threshold = (maxF * 0.72).toInt()
                    val perfCores = valid.count { it > minF && it >= threshold }
                    if (perfCores >= 2) {
                        return perfCores.coerceIn(2, 4)
                    }
                    if (perfCores == 1) {
                        return 2
                    }
                }
            }
            return (cores / 2).coerceIn(2, 4).coerceAtMost(cores)
        }

        internal fun stripChatMlForLiteRt(prompt: String): String {
            if (!prompt.contains("<|im_start|>")) return prompt
            return prompt
                .replace("<|im_start|>system\n", "")
                .replace("<|im_start|>user\n", "\n")
                .replace(Regex("<\\|im_start\\|>assistant.*$", setOf(RegexOption.DOT_MATCHES_ALL)), "")
                .replace("<|im_end|>", "")
                .trim()
        }

        /**
         * Privacy guardrail: LAN offload only allows private RFC1918 / loopback / Tailscale CGNAT / .local hosts.
         */
        fun assertPrivateLanUrl(urlStr: String) {
            val uri = try {
                URI(urlStr)
            } catch (_: Throwable) {
                error("Invalid local server URL.")
            }
            val scheme = uri.scheme?.lowercase()
            if (scheme != "http" && scheme != "https") {
                error("Only HTTP/HTTPS protocols are allowed for private LAN server.")
            }
            val host = uri.host?.lowercase()
                ?: error("Invalid local server URL.")
            if (host == "localhost" || host == "127.0.0.1" || host == "::1" || host.endsWith(".local") || host.endsWith(".lan")) {
                return
            }
            val addrs = try {
                InetAddress.getAllByName(host)
            } catch (_: Throwable) {
                error("Invalid LAN host: $host")
            }
            if (addrs.isEmpty()) {
                error("Invalid LAN host: $host")
            }
            val allPrivate = addrs.all { addr ->
                val bytes = addr.address
                addr.isLoopbackAddress || addr.isSiteLocalAddress || addr.isLinkLocalAddress ||
                    (bytes.size == 4 && (bytes[0].toInt() and 0xFF) == 100 && (bytes[1].toInt() and 0xC0) == 64)
            }
            if (!allPrivate) {
                error("Blocked for privacy: '$host' is not a private LAN address. Public cloud hosts are forbidden.")
            }
        }
    }
}
