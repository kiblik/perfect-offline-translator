/*
 * Thin JNI wrapper around llama.cpp's C API (linking directly against the
 * libllama.so + libggml.so already bundled by com.llamatik:core:2.6.0, commit
 * 171527522610996f5f0acf12334e185156ca8f44) to support dynamic runtime LoRA
 * adapters (~48 MB) on top of an already-loaded base GGUF (e.g. TranslateGemma 4B).
 *
 * Key properties:
 * - Zero duplicate libllama.so in APK (~25 KB per ABI, 16 KB page-aligned).
 * - Instant (<1 ms) toggle between base model (n_adapters = 0) and LoRA (scale = 1.0)
 *   without reloading the 2.5–3.2 GB base model from disk.
 * - UTF-8 codepoint-safe byte-array streaming (immune to Android CheckJNI
 *   Modified-UTF-8 aborts on 4-byte emojis or split multi-byte diacritics).
 * - Lock-free atomic cancel via llama_set_abort_callback.
 */

#include <jni.h>
#include <android/log.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama_headers/llama.h"

#define LOG_TAG "LlamaLoraJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static pthread_mutex_t g_err_lock = PTHREAD_MUTEX_INITIALIZER;
static char g_last_error[512] = "";
static pthread_mutex_t g_backend_lock = PTHREAD_MUTEX_INITIALIZER;
static bool g_backend_ready = false;

static void set_last_error(const char * msg) {
    pthread_mutex_lock(&g_err_lock);
    if (msg && msg[0] != '\0') {
        snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
    } else {
        g_last_error[0] = '\0';
    }
    pthread_mutex_unlock(&g_err_lock);
}

typedef struct {
    struct llama_model        * model;
    struct llama_context      * ctx;
    const struct llama_vocab  * vocab;
    struct llama_adapter_lora * lora;
    char                        lora_path[1024];
    bool                        lora_active;
    float                       lora_scale;
    int32_t                     n_ctx;
    int32_t                     n_batch;
    int32_t                     n_threads;
    atomic_int                  abort_flag;
    pthread_mutex_t             lock;
} LlamaLoraSession;

static bool abort_cb(void * user_data) {
    LlamaLoraSession * sess = (LlamaLoraSession *)user_data;
    if (!sess) return false;
    return atomic_load_explicit(&sess->abort_flag, memory_order_relaxed) != 0;
}

/* Returns how many leading bytes of buf[0..len) form complete UTF-8 codepoints. */
static size_t utf8_complete_prefix(const uint8_t * buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = buf[i];
        size_t need = 1;
        if ((c & 0x80u) == 0x00u) {
            need = 1;
        } else if ((c & 0xE0u) == 0xC0u) {
            need = 2;
        } else if ((c & 0xF0u) == 0xE0u) {
            need = 3;
        } else if ((c & 0xF8u) == 0xF0u) {
            need = 4;
        } else {
            /* Invalid stray continuation byte — advance 1 so we never stall. */
            i += 1;
            continue;
        }
        if (i + need > len) {
            break;
        }
        i += need;
    }
    return i;
}

static void emit_delta_bytes(
    JNIEnv * env,
    jobject callback,
    jmethodID on_delta_mid,
    const uint8_t * data,
    size_t len
) {
    if (!callback || !on_delta_mid || !data || len == 0) return;
    jbyteArray arr = (*env)->NewByteArray(env, (jsize)len);
    if (!arr) return;
    (*env)->SetByteArrayRegion(env, arr, 0, (jsize)len, (const jbyte *)data);
    (*env)->CallVoidMethod(env, callback, on_delta_mid, arr);
    (*env)->DeleteLocalRef(env, arr);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
}

static void emit_error_msg(
    JNIEnv * env,
    jobject callback,
    jmethodID on_error_mid,
    const char * msg
) {
    set_last_error(msg);
    if (!callback || !on_error_mid || !msg) return;
    jstring jmsg = (*env)->NewStringUTF(env, msg);
    if (!jmsg) return;
    (*env)->CallVoidMethod(env, callback, on_error_mid, jmsg);
    (*env)->DeleteLocalRef(env, jmsg);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
}

JNIEXPORT void JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeInitBackend(
    JNIEnv * env,
    jobject thiz,
    jstring j_native_lib_dir
) {
    (void)thiz;
    pthread_mutex_lock(&g_backend_lock);
    if (!g_backend_ready) {
        const char * dir = NULL;
        if (j_native_lib_dir) {
            dir = (*env)->GetStringUTFChars(env, j_native_lib_dir, NULL);
        }
        if (dir && dir[0] != '\0') {
            LOGI("Loading ggml backends from: %s", dir);
            ggml_backend_load_all_from_path(dir);
        } else {
            ggml_backend_load_all();
        }
        if (dir) {
            (*env)->ReleaseStringUTFChars(env, j_native_lib_dir, dir);
        }
        llama_backend_init();
        g_backend_ready = true;
        LOGI("llama.cpp backend initialized (version=%s)", llama_version());
    }
    pthread_mutex_unlock(&g_backend_lock);
}

JNIEXPORT jstring JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeGetLlamaVersion(
    JNIEnv * env,
    jobject thiz
) {
    (void)thiz;
    const char * v = llama_version();
    return (*env)->NewStringUTF(env, v ? v : "unknown");
}

JNIEXPORT jstring JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeGetLastError(
    JNIEnv * env,
    jobject thiz
) {
    (void)thiz;
    pthread_mutex_lock(&g_err_lock);
    jstring out = (*env)->NewStringUTF(env, g_last_error);
    pthread_mutex_unlock(&g_err_lock);
    return out;
}

JNIEXPORT jlong JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeInitModel(
    JNIEnv * env,
    jobject thiz,
    jstring j_model_path,
    jint n_ctx,
    jint n_batch,
    jint n_threads
) {
    (void)thiz;
    set_last_error("");
    if (!j_model_path) {
        set_last_error("Model path is null");
        return 0;
    }

    const char * model_path = (*env)->GetStringUTFChars(env, j_model_path, NULL);
    if (!model_path || model_path[0] == '\0') {
        if (model_path) (*env)->ReleaseStringUTFChars(env, j_model_path, model_path);
        set_last_error("Model path is empty");
        return 0;
    }

    int32_t safe_ctx = n_ctx >= 512 ? (int32_t)n_ctx : 2048;
    int32_t safe_batch = n_batch >= 32 ? (int32_t)n_batch : 256;
    if (safe_batch > safe_ctx) safe_batch = safe_ctx;
    int32_t safe_threads = n_threads >= 1 ? (int32_t)n_threads : 4;

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    LOGI("Loading base GGUF: %s (ctx=%d, batch=%d, threads=%d)", model_path, safe_ctx, safe_batch, safe_threads);
    struct llama_model * model = llama_model_load_from_file(model_path, mparams);
    (*env)->ReleaseStringUTFChars(env, j_model_path, model_path);

    if (!model) {
        set_last_error("llama_model_load_from_file failed");
        LOGE("llama_model_load_from_file failed");
        return 0;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t)safe_ctx;
    cparams.n_batch = (uint32_t)safe_batch;
    cparams.n_ubatch = (uint32_t)safe_batch;
    cparams.n_seq_max = 1;
    cparams.n_threads = safe_threads;
    cparams.n_threads_batch = safe_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = true;

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        llama_model_free(model);
        set_last_error("llama_init_from_model failed");
        LOGE("llama_init_from_model failed");
        return 0;
    }

    LlamaLoraSession * sess = (LlamaLoraSession *)calloc(1, sizeof(LlamaLoraSession));
    if (!sess) {
        llama_free(ctx);
        llama_model_free(model);
        set_last_error("Out of memory allocating LlamaLoraSession");
        return 0;
    }

    sess->model = model;
    sess->ctx = ctx;
    sess->vocab = llama_model_get_vocab(model);
    sess->lora = NULL;
    sess->lora_path[0] = '\0';
    sess->lora_active = false;
    sess->lora_scale = 0.0f;
    sess->n_ctx = safe_ctx;
    sess->n_batch = safe_batch;
    sess->n_threads = safe_threads;
    atomic_init(&sess->abort_flag, 0);
    pthread_mutex_init(&sess->lock, NULL);

    llama_set_abort_callback(sess->ctx, abort_cb, sess);
    LOGI("LlamaLoraSession ready (vocab=%d)", llama_vocab_n_tokens(sess->vocab));
    return (jlong)(intptr_t)sess;
}

JNIEXPORT jboolean JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeLoadLora(
    JNIEnv * env,
    jobject thiz,
    jlong handle,
    jstring j_lora_path
) {
    (void)thiz;
    set_last_error("");
    LlamaLoraSession * sess = (LlamaLoraSession *)(intptr_t)handle;
    if (!sess || !sess->model || !sess->ctx || !j_lora_path) {
        set_last_error("Invalid session or null LoRA path");
        return JNI_FALSE;
    }

    const char * lora_path = (*env)->GetStringUTFChars(env, j_lora_path, NULL);
    if (!lora_path || lora_path[0] == '\0') {
        if (lora_path) (*env)->ReleaseStringUTFChars(env, j_lora_path, lora_path);
        set_last_error("LoRA path is empty");
        return JNI_FALSE;
    }

    pthread_mutex_lock(&sess->lock);
    if (sess->lora != NULL && strcmp(sess->lora_path, lora_path) == 0) {
        pthread_mutex_unlock(&sess->lock);
        (*env)->ReleaseStringUTFChars(env, j_lora_path, lora_path);
        return JNI_TRUE;
    }

    if (sess->lora != NULL) {
        llama_set_adapters_lora(sess->ctx, NULL, 0, NULL);
        llama_adapter_lora_free(sess->lora);
        sess->lora = NULL;
        sess->lora_path[0] = '\0';
        sess->lora_active = false;
        sess->lora_scale = 0.0f;
        llama_memory_clear(llama_get_memory(sess->ctx), true);
    }

    LOGI("Loading LoRA adapter: %s", lora_path);
    struct llama_adapter_lora * adapter = llama_adapter_lora_init(sess->model, lora_path);
    if (!adapter) {
        LOGE("llama_adapter_lora_init failed for %s", lora_path);
        set_last_error("Failed to load LoRA adapter (file corrupt or incompatible with base model)");
        pthread_mutex_unlock(&sess->lock);
        (*env)->ReleaseStringUTFChars(env, j_lora_path, lora_path);
        return JNI_FALSE;
    }

    sess->lora = adapter;
    snprintf(sess->lora_path, sizeof(sess->lora_path), "%s", lora_path);
    sess->lora_active = false;
    sess->lora_scale = 0.0f;
    pthread_mutex_unlock(&sess->lock);

    (*env)->ReleaseStringUTFChars(env, j_lora_path, lora_path);
    LOGI("LoRA adapter loaded cleanly");
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeApplyLora(
    JNIEnv * env,
    jobject thiz,
    jlong handle,
    jboolean active,
    jfloat scale
) {
    (void)env;
    (void)thiz;
    set_last_error("");
    LlamaLoraSession * sess = (LlamaLoraSession *)(intptr_t)handle;
    if (!sess || !sess->ctx) {
        set_last_error("Invalid session");
        return JNI_FALSE;
    }

    pthread_mutex_lock(&sess->lock);
    bool want_active = (active == JNI_TRUE);
    float want_scale = (scale > 0.0f) ? scale : 1.0f;

    if (want_active) {
        if (!sess->lora) {
            set_last_error("No LoRA adapter loaded");
            pthread_mutex_unlock(&sess->lock);
            return JNI_FALSE;
        }
        if (!sess->lora_active || fabsf(sess->lora_scale - want_scale) > 1e-4f) {
            llama_memory_clear(llama_get_memory(sess->ctx), true);
            struct llama_adapter_lora * adapters[1] = { sess->lora };
            float scales[1] = { want_scale };
            int32_t rc = llama_set_adapters_lora(sess->ctx, adapters, 1, scales);
            if (rc != 0) {
                set_last_error("llama_set_adapters_lora(active) failed");
                LOGE("llama_set_adapters_lora(active) returned %d", rc);
                pthread_mutex_unlock(&sess->lock);
                return JNI_FALSE;
            }
            sess->lora_active = true;
            sess->lora_scale = want_scale;
            LOGI("LoRA adapter ACTIVATED (scale=%.2f)", want_scale);
        }
    } else {
        if (sess->lora_active) {
            llama_memory_clear(llama_get_memory(sess->ctx), true);
            int32_t rc = llama_set_adapters_lora(sess->ctx, NULL, 0, NULL);
            if (rc != 0) {
                set_last_error("llama_set_adapters_lora(clear) failed");
                LOGE("llama_set_adapters_lora(clear) returned %d", rc);
                pthread_mutex_unlock(&sess->lock);
                return JNI_FALSE;
            }
            sess->lora_active = false;
            sess->lora_scale = 0.0f;
            LOGI("LoRA adapter CLEARED (base model mode)");
        }
    }

    pthread_mutex_unlock(&sess->lock);
    return JNI_TRUE;
}

JNIEXPORT void JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeUnloadLora(
    JNIEnv * env,
    jobject thiz,
    jlong handle
) {
    (void)env;
    (void)thiz;
    LlamaLoraSession * sess = (LlamaLoraSession *)(intptr_t)handle;
    if (!sess || !sess->ctx) return;
    pthread_mutex_lock(&sess->lock);
    if (sess->lora) {
        llama_set_adapters_lora(sess->ctx, NULL, 0, NULL);
        llama_adapter_lora_free(sess->lora);
        sess->lora = NULL;
        sess->lora_path[0] = '\0';
        sess->lora_active = false;
        sess->lora_scale = 0.0f;
        llama_memory_clear(llama_get_memory(sess->ctx), true);
    }
    pthread_mutex_unlock(&sess->lock);
}

JNIEXPORT void JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeCancel(
    JNIEnv * env,
    jobject thiz,
    jlong handle
) {
    (void)env;
    (void)thiz;
    LlamaLoraSession * sess = (LlamaLoraSession *)(intptr_t)handle;
    if (!sess) return;
    atomic_store_explicit(&sess->abort_flag, 1, memory_order_relaxed);
}

JNIEXPORT jint JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeGenerateStream(
    JNIEnv * env,
    jobject thiz,
    jlong handle,
    jbyteArray j_prompt_utf8,
    jint max_tokens,
    jfloat temp,
    jfloat top_p,
    jint top_k,
    jfloat repeat_penalty,
    jobject callback
) {
    (void)thiz;
    set_last_error("");
    LlamaLoraSession * sess = (LlamaLoraSession *)(intptr_t)handle;
    if (!sess || !sess->ctx || !sess->vocab || !j_prompt_utf8 || !callback) {
        set_last_error("Invalid arguments to nativeGenerateStream");
        return -1;
    }

    jclass cb_cls = (*env)->GetObjectClass(env, callback);
    jmethodID on_delta_mid = (*env)->GetMethodID(env, cb_cls, "onDeltaBytes", "([B)V");
    jmethodID on_error_mid = (*env)->GetMethodID(env, cb_cls, "onError", "(Ljava/lang/String;)V");
    (*env)->DeleteLocalRef(env, cb_cls);
    if (!on_delta_mid || !on_error_mid) {
        set_last_error("Missing callback methods onDeltaBytes/onError");
        return -1;
    }

    jsize prompt_len = (*env)->GetArrayLength(env, j_prompt_utf8);
    if (prompt_len <= 0) {
        emit_error_msg(env, callback, on_error_mid, "Empty prompt");
        return -1;
    }
    char * prompt_buf = (char *)malloc((size_t)prompt_len + 1);
    if (!prompt_buf) {
        emit_error_msg(env, callback, on_error_mid, "Out of memory allocating prompt");
        return -1;
    }
    (*env)->GetByteArrayRegion(env, j_prompt_utf8, 0, prompt_len, (jbyte *)prompt_buf);
    prompt_buf[prompt_len] = '\0';

    pthread_mutex_lock(&sess->lock);
    atomic_store_explicit(&sess->abort_flag, 0, memory_order_relaxed);

    /* Tokenize prompt (add_special=true adds single <bos>, parse_special=true parses <start_of_turn>/<end_of_turn>) */
    int32_t n_est = llama_tokenize(sess->vocab, prompt_buf, (int32_t)prompt_len, NULL, 0, true, true);
    int32_t n_tokens = (n_est < 0) ? -n_est : n_est;
    if (n_tokens <= 0) {
        free(prompt_buf);
        pthread_mutex_unlock(&sess->lock);
        emit_error_msg(env, callback, on_error_mid, "Tokenization failed");
        return -2;
    }

    llama_token * tokens = (llama_token *)malloc((size_t)n_tokens * sizeof(llama_token));
    if (!tokens) {
        free(prompt_buf);
        pthread_mutex_unlock(&sess->lock);
        emit_error_msg(env, callback, on_error_mid, "Out of memory allocating tokens");
        return -2;
    }
    int32_t actual_tokens = llama_tokenize(sess->vocab, prompt_buf, (int32_t)prompt_len, tokens, n_tokens, true, true);
    free(prompt_buf);
    if (actual_tokens <= 0) {
        free(tokens);
        pthread_mutex_unlock(&sess->lock);
        emit_error_msg(env, callback, on_error_mid, "Tokenization pass 2 failed");
        return -2;
    }

    /* Cap prompt safely within context window */
    int32_t safe_max_gen = max_tokens > 0 ? (int32_t)max_tokens : 256;
    if (actual_tokens > sess->n_ctx - 16) {
        actual_tokens = sess->n_ctx - 16;
    }
    if (actual_tokens + safe_max_gen > sess->n_ctx) {
        safe_max_gen = sess->n_ctx - actual_tokens;
        if (safe_max_gen < 1) safe_max_gen = 1;
    }

    /* Clear KV cache metadata cleanly for deterministic single-turn decoding */
    llama_memory_clear(llama_get_memory(sess->ctx), false);

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    struct llama_batch batch = llama_batch_init(sess->n_batch, 0, 1);

    /* Chunked prompt prefill */
    int32_t n_cur = 0;
    int32_t rc_code = 0;
    for (int32_t offset = 0; offset < actual_tokens; offset += sess->n_batch) {
        if (atomic_load_explicit(&sess->abort_flag, memory_order_relaxed) != 0) {
            rc_code = 1;
            break;
        }
        int32_t chunk = actual_tokens - offset;
        if (chunk > sess->n_batch) chunk = sess->n_batch;

        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; i++) {
            batch.token[i] = tokens[offset + i];
            batch.pos[i] = offset + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (offset + i == actual_tokens - 1) ? 1 : 0;
        }

        int32_t dec = llama_decode(sess->ctx, batch);
        if (dec != 0) {
            rc_code = (dec == 2 || atomic_load_explicit(&sess->abort_flag, memory_order_relaxed) != 0) ? 1 : -3;
            if (rc_code < 0) {
                emit_error_msg(env, callback, on_error_mid, "Prompt prefill decode failed");
            }
            break;
        }
        n_cur = offset + chunk;
    }
    free(tokens);

    if (rc_code != 0) {
        llama_batch_free(batch);
        pthread_mutex_unlock(&sess->lock);
        return rc_code;
    }

    /* Build sampler chain */
    struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    struct llama_sampler * smpl = llama_sampler_chain_init(sparams);
    int32_t n_vocab = llama_vocab_n_tokens(sess->vocab);
    if (repeat_penalty > 1.001f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(n_vocab, 64, repeat_penalty, 0.0f, 0.0f));
    }
    if (temp <= 0.01f) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        if (top_k > 0) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_k(top_k));
        }
        if (top_p > 0.0f && top_p < 1.0f) {
            llama_sampler_chain_add(smpl, llama_sampler_init_top_p(top_p, 1));
        }
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(temp));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
    }

    uint8_t utf8_buf[512];
    size_t utf8_len = 0;

    for (int32_t step = 0; step < safe_max_gen; step++) {
        if (atomic_load_explicit(&sess->abort_flag, memory_order_relaxed) != 0) {
            rc_code = 1;
            break;
        }

        llama_token tok = llama_sampler_sample(smpl, sess->ctx, -1);
        if (llama_vocab_is_eog(sess->vocab, tok)) {
            break;
        }

        char piece[256];
        int32_t n_piece = llama_token_to_piece(sess->vocab, tok, piece, (int32_t)sizeof(piece), 0, false);
        if (n_piece > 0) {
            size_t copy_n = (size_t)n_piece;
            if (utf8_len + copy_n > sizeof(utf8_buf)) {
                /* Flush existing buffer before appending */
                emit_delta_bytes(env, callback, on_delta_mid, utf8_buf, utf8_len);
                utf8_len = 0;
            }
            if (copy_n <= sizeof(utf8_buf)) {
                memcpy(utf8_buf + utf8_len, piece, copy_n);
                utf8_len += copy_n;
                size_t ready = utf8_complete_prefix(utf8_buf, utf8_len);
                if (ready > 0) {
                    emit_delta_bytes(env, callback, on_delta_mid, utf8_buf, ready);
                    if (ready < utf8_len) {
                        memmove(utf8_buf, utf8_buf + ready, utf8_len - ready);
                    }
                    utf8_len -= ready;
                }
            }
        }

        if (n_cur >= sess->n_ctx) {
            break;
        }

        batch.n_tokens = 1;
        batch.token[0] = tok;
        batch.pos[0] = n_cur;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        n_cur += 1;

        int32_t dec = llama_decode(sess->ctx, batch);
        if (dec != 0) {
            rc_code = (dec == 2 || atomic_load_explicit(&sess->abort_flag, memory_order_relaxed) != 0) ? 1 : -4;
            if (rc_code < 0) {
                emit_error_msg(env, callback, on_error_mid, "Token decode failed");
            }
            break;
        }
    }

    if (utf8_len > 0 && rc_code == 0) {
        emit_delta_bytes(env, callback, on_delta_mid, utf8_buf, utf8_len);
    }

    llama_sampler_free(smpl);
    llama_batch_free(batch);
#pragma clang diagnostic pop

    pthread_mutex_unlock(&sess->lock);
    return rc_code;
}

JNIEXPORT void JNICALL
Java_app_offlinetranslator_engine_LlamaLoraBridge_nativeFreeModel(
    JNIEnv * env,
    jobject thiz,
    jlong handle
) {
    (void)env;
    (void)thiz;
    LlamaLoraSession * sess = (LlamaLoraSession *)(intptr_t)handle;
    if (!sess) return;
    atomic_store_explicit(&sess->abort_flag, 1, memory_order_relaxed);
    pthread_mutex_lock(&sess->lock);
    if (sess->lora) {
        if (sess->ctx) {
            llama_set_adapters_lora(sess->ctx, NULL, 0, NULL);
        }
        llama_adapter_lora_free(sess->lora);
        sess->lora = NULL;
    }
    if (sess->ctx) {
        llama_free(sess->ctx);
        sess->ctx = NULL;
    }
    if (sess->model) {
        llama_model_free(sess->model);
        sess->model = NULL;
    }
    pthread_mutex_unlock(&sess->lock);
    pthread_mutex_destroy(&sess->lock);
    free(sess);
    LOGI("LlamaLoraSession freed cleanly");
}
