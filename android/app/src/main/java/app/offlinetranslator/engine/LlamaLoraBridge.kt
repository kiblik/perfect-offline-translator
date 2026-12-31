package app.offlinetranslator.engine

import android.util.Log

/**
 * Thin native JNI wrapper around the bundled llama.cpp (libllama.so from com.llamatik:core:2.6.0)
 * unlocking dynamic ~48 MB GGUF LoRA adapters on top of an already-loaded base model (TranslateGemma 4B)
 * with instant (<1 ms) toggle between pure base translation and 9-dialect Vulgar Mode.
 */
object LlamaLoraBridge {
    private const val TAG = "LlamaLoraBridge"

    @Volatile
    private var libsLoaded: Boolean = false

    @Volatile
    private var loadError: String? = null

    interface StreamCallback {
        fun onDeltaBytes(bytes: ByteArray)
        fun onError(message: String)
    }

    @Synchronized
    fun ensureLoaded(nativeLibDir: String? = null): Boolean {
        if (libsLoaded) return true
        return try {
            System.loadLibrary("ggml-base")
            System.loadLibrary("ggml")
            System.loadLibrary("llama")
            System.loadLibrary("llama_lora_jni")
            nativeInitBackend(nativeLibDir ?: "")
            libsLoaded = true
            loadError = null
            Log.i(TAG, "libllama_lora_jni loaded cleanly (llama.cpp=${safeVersion()})")
            true
        } catch (t: Throwable) {
            loadError = t.message ?: t.javaClass.simpleName
            Log.w(TAG, "libllama_lora_jni unavailable: $loadError")
            false
        }
    }

    fun isAvailable(): Boolean = libsLoaded

    fun getLoadError(): String? = loadError

    fun safeVersion(): String = try {
        nativeGetLlamaVersion()
    } catch (_: Throwable) {
        "unavailable"
    }

    external fun nativeInitBackend(nativeLibDir: String)
    external fun nativeGetLlamaVersion(): String
    external fun nativeGetLastError(): String
    external fun nativeInitModel(modelPath: String, nCtx: Int, nBatch: Int, nThreads: Int): Long
    external fun nativeLoadLora(handle: Long, loraPath: String): Boolean
    external fun nativeApplyLora(handle: Long, active: Boolean, scale: Float): Boolean
    external fun nativeUnloadLora(handle: Long)
    external fun nativeCancel(handle: Long)
    external fun nativeGenerateStream(
        handle: Long,
        promptUtf8: ByteArray,
        maxTokens: Int,
        temp: Float,
        topP: Float,
        topK: Int,
        repeatPenalty: Float,
        callback: StreamCallback,
    ): Int
    external fun nativeFreeModel(handle: Long)
}
