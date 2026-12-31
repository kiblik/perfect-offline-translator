#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>
#include <android/log.h>
#include "tinyasr.h"
#include "tinylid.h"

#define LOG_TAG "TinyAsrJNI"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

#define TINYLID_MAX_DECOMPRESSED_BYTES (16U * 1024U * 1024U)
#define TINYASR_MAX_RAW_FILE_BYTES (200U * 1024U * 1024U)

static uint8_t *read_entire_file(const char *path, size_t max_bytes, size_t *out_len) {
    if (!path || !out_len) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || (size_t)sz > max_bytes) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_len = got;
    return buf;
}

/**
 * Read a file that may be gzip-compressed (magic 1f 8b) or raw bytes, enforcing a strict
 * upper bound on decompressed output size to guard against corrupted/malicious archives.
 */
static uint8_t *read_file_or_gunzip_bounded(const char *path, size_t max_bytes, size_t *out_len) {
    if (!path || !out_len) return NULL;
    FILE *probe = fopen(path, "rb");
    if (!probe) return NULL;
    uint8_t magic[2] = {0, 0};
    size_t n_magic = fread(magic, 1, 2, probe);
    fclose(probe);
    if (n_magic < 2) return NULL;

    if (magic[0] != 0x1F || magic[1] != 0x8B) {
        return read_entire_file(path, max_bytes, out_len);
    }

    gzFile gz = gzopen(path, "rb");
    if (!gz) return NULL;

    size_t cap = 4U * 1024U * 1024U;
    if (cap > max_bytes) cap = max_bytes;
    uint8_t *buf = (uint8_t *)malloc(cap);
    if (!buf) {
        gzclose(gz);
        return NULL;
    }

    size_t len = 0;
    uint8_t chunk[32768];
    while (1) {
        int n = gzread(gz, chunk, (unsigned int)sizeof(chunk));
        if (n < 0) {
            LOGE("gunzip read error on %s", path);
            free(buf);
            gzclose(gz);
            return NULL;
        }
        if (n == 0) break;
        if (len + (size_t)n > max_bytes) {
            LOGE("gunzip exceeded bounded limit (%zu bytes) on %s", max_bytes, path);
            free(buf);
            gzclose(gz);
            return NULL;
        }
        if (len + (size_t)n > cap) {
            size_t next_cap = cap * 2;
            if (next_cap < len + (size_t)n) next_cap = len + (size_t)n;
            if (next_cap > max_bytes) next_cap = max_bytes;
            uint8_t *grown = (uint8_t *)realloc(buf, next_cap);
            if (!grown) {
                free(buf);
                gzclose(gz);
                return NULL;
            }
            buf = grown;
            cap = next_cap;
        }
        memcpy(buf + len, chunk, (size_t)n);
        len += (size_t)n;
    }

    int eof_ok = gzeof(gz);
    int close_rc = gzclose(gz);
    if (!eof_ok || close_rc != Z_OK || len == 0) {
        LOGE("gunzip failed integrity/EOF check on %s (eof=%d rc=%d)", path, eof_ok, close_rc);
        free(buf);
        return NULL;
    }
    *out_len = len;
    return buf;
}

JNIEXPORT jlong JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeLoadModel(
    JNIEnv *env, jclass clazz, jstring jAsrPath, jstring jVadPath, jint threads
) {
    (void)clazz;
    if (!jAsrPath || !jVadPath) return 0;
    const char *asrPath = (*env)->GetStringUTFChars(env, jAsrPath, NULL);
    const char *vadPath = (*env)->GetStringUTFChars(env, jVadPath, NULL);
    char err[512];
    err[0] = '\0';
    tinyasr_models *m = tinyasr_load_file(asrPath, vadPath, err, sizeof(err));
    (*env)->ReleaseStringUTFChars(env, jAsrPath, asrPath);
    (*env)->ReleaseStringUTFChars(env, jVadPath, vadPath);
    if (!m) {
        LOGE("tinyasr_load_file failed: %s", err);
        return 0;
    }
    uint32_t t = (threads > 1) ? (uint32_t)threads : 1U;
    tinyasr_set_threads(m, t);
    LOGI("Loaded TinyASR v%u (langs=%u, threads=%u)", tinyasr_version(), tinyasr_lang_count(m), t);
    return (jlong)(intptr_t)m;
}

JNIEXPORT void JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeFreeModel(
    JNIEnv *env, jclass clazz, jlong handle
) {
    (void)env;
    (void)clazz;
    if (handle != 0) {
        tinyasr_free((tinyasr_models *)(intptr_t)handle);
    }
}

JNIEXPORT jstring JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeGetLanguages(
    JNIEnv *env, jclass clazz, jlong handle
) {
    (void)clazz;
    tinyasr_models *m = (tinyasr_models *)(intptr_t)handle;
    if (!m) return (*env)->NewStringUTF(env, "");
    uint32_t cnt = tinyasr_lang_count(m);
    char buf[1024];
    buf[0] = '\0';
    size_t pos = 0;
    for (uint32_t i = 0; i < cnt; i++) {
        const char *code = tinyasr_lang(m, i);
        if (!code) continue;
        size_t clen = strlen(code);
        if (pos + clen + 2 >= sizeof(buf)) break;
        if (pos > 0) buf[pos++] = ',';
        memcpy(buf + pos, code, clen);
        pos += clen;
        buf[pos] = '\0';
    }
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT jstring JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeTranscribe(
    JNIEnv *env, jclass clazz, jlong handle, jstring jLang, jfloatArray jSamples, jint beam, jstring jVocabulary
) {
    (void)clazz;
    tinyasr_models *m = (tinyasr_models *)(intptr_t)handle;
    if (!m || !jLang || !jSamples) return (*env)->NewStringUTF(env, "");

    const char *lang = (*env)->GetStringUTFChars(env, jLang, NULL);
    char err[512];
    err[0] = '\0';
    tinyasr_file *f = tinyasr_file_new(m, lang, (uint32_t)(beam > 0 ? beam : 4), err, sizeof(err));
    (*env)->ReleaseStringUTFChars(env, jLang, lang);
    if (!f) {
        LOGE("tinyasr_file_new failed: %s", err);
        return (*env)->NewStringUTF(env, "");
    }

    if (jVocabulary) {
        const char *vocab = (*env)->GetStringUTFChars(env, jVocabulary, NULL);
        if (vocab && vocab[0] != '\0') {
            tinyasr_file_set_context(f, vocab, NULL, NULL, 0.0f);
        }
        if (vocab) (*env)->ReleaseStringUTFChars(env, jVocabulary, vocab);
    }

    jsize total = (*env)->GetArrayLength(env, jSamples);
    jfloat *samples = (*env)->GetFloatArrayElements(env, jSamples, NULL);
    if (!samples) {
        tinyasr_file_free(f);
        return (*env)->NewStringUTF(env, "");
    }

    size_t out_cap = 4096;
    size_t out_len = 0;
    char *out = (char *)malloc(out_cap);
    if (!out) {
        (*env)->ReleaseFloatArrayElements(env, jSamples, samples, JNI_ABORT);
        tinyasr_file_free(f);
        return (*env)->NewStringUTF(env, "");
    }
    out[out_len++] = '[';

    int chunk_count = 0;
    const size_t step = 16000;
    for (size_t off = 0; off < (size_t)total; off += step) {
        size_t n = ((size_t)total - off < step) ? ((size_t)total - off) : step;
        tinyasr_file_push(f, samples + off, n);
        const char *piece;
        while ((piece = tinyasr_file_next(f)) != NULL) {
            size_t plen = strlen(piece);
            if (plen == 0) continue;
            if (out_len + plen + 4 > out_cap) {
                while (out_len + plen + 4 > out_cap) out_cap *= 2;
                char *grown = (char *)realloc(out, out_cap);
                if (!grown) break;
                out = grown;
            }
            if (chunk_count > 0) out[out_len++] = ',';
            memcpy(out + out_len, piece, plen);
            out_len += plen;
            chunk_count++;
        }
    }
    (*env)->ReleaseFloatArrayElements(env, jSamples, samples, JNI_ABORT);

    tinyasr_file_finish(f);
    const char *piece;
    while ((piece = tinyasr_file_next(f)) != NULL) {
        size_t plen = strlen(piece);
        if (plen == 0) continue;
        if (out_len + plen + 4 > out_cap) {
            while (out_len + plen + 4 > out_cap) out_cap *= 2;
            char *grown = (char *)realloc(out, out_cap);
            if (!grown) break;
            out = grown;
        }
        if (chunk_count > 0) out[out_len++] = ',';
        memcpy(out + out_len, piece, plen);
        out_len += plen;
        chunk_count++;
    }
    tinyasr_file_free(f);

    out[out_len++] = ']';
    out[out_len] = '\0';
    jstring result = (*env)->NewStringUTF(env, out);
    free(out);
    return result;
}

/**
 * Loads tinylid.bin.gz (or raw tinylid.bin) with a bounded 16 MB gunzip limit, configures threads & optional VAD.
 */
JNIEXPORT jlong JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeLoadLid(
    JNIEnv *env, jclass clazz, jstring jLidPath, jstring jVadPath, jint threads
) {
    (void)clazz;
    if (!jLidPath) return 0;
    const char *lidPath = (*env)->GetStringUTFChars(env, jLidPath, NULL);
    size_t lid_len = 0;
    uint8_t *lid_buf = read_file_or_gunzip_bounded(lidPath, TINYLID_MAX_DECOMPRESSED_BYTES, &lid_len);
    (*env)->ReleaseStringUTFChars(env, jLidPath, lidPath);
    if (!lid_buf) return 0;

    TinylidModel *m = tinylid_load(lid_buf, lid_len);
    free(lid_buf);
    if (!m) {
        LOGE("tinylid_load failed (corrupt or unsupported tinylid binary)");
        return 0;
    }

    if (jVadPath) {
        const char *vadPath = (*env)->GetStringUTFChars(env, jVadPath, NULL);
        if (vadPath && vadPath[0] != '\0') {
            size_t vad_len = 0;
            uint8_t *vad_buf = read_entire_file(vadPath, TINYASR_MAX_RAW_FILE_BYTES, &vad_len);
            if (vad_buf) {
                tinylid_set_vad(m, vad_buf, vad_len);
                free(vad_buf);
            }
        }
        if (vadPath) (*env)->ReleaseStringUTFChars(env, jVadPath, vadPath);
    }
    uint32_t t = (threads > 1) ? (uint32_t)threads : 1U;
    tinylid_set_threads(m, t);
    LOGI("Loaded TinyLID (langs=%u, threads=%u)", tinylid_num_languages(m), t);
    return (jlong)(intptr_t)m;
}

JNIEXPORT void JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeFreeLid(
    JNIEnv *env, jclass clazz, jlong handle
) {
    (void)env;
    (void)clazz;
    if (handle != 0) {
        tinylid_free((TinylidModel *)(intptr_t)handle);
    }
}

JNIEXPORT jstring JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeGetLidLanguages(
    JNIEnv *env, jclass clazz, jlong handle
) {
    (void)clazz;
    TinylidModel *m = (TinylidModel *)(intptr_t)handle;
    if (!m) return (*env)->NewStringUTF(env, "");
    uint32_t cnt = tinylid_num_languages(m);
    size_t cap = (size_t)cnt * 16U + 64U;
    char *buf = (char *)malloc(cap);
    if (!buf) return (*env)->NewStringUTF(env, "");
    buf[0] = '\0';
    size_t pos = 0;
    for (uint32_t i = 0; i < cnt; i++) {
        const char *code = tinylid_language(m, i);
        if (!code) continue;
        size_t clen = strlen(code);
        if (pos + clen + 2 >= cap) break;
        if (pos > 0) buf[pos++] = ',';
        memcpy(buf + pos, code, clen);
        pos += clen;
        buf[pos] = '\0';
    }
    jstring res = (*env)->NewStringUTF(env, buf);
    free(buf);
    return res;
}

/**
 * Restricted language detection with minimum trimmed speech length guard (minSpeechSamples, e.g. 4800 = 300ms @ 16kHz).
 * Returns "lang:prob" strictly from `candidates`, or "" if speech is too short or detection returns none.
 */
JNIEXPORT jstring JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeDetectLang(
    JNIEnv *env, jclass clazz, jlong handle, jfloatArray jSamples, jstring jCandidates, jint minSpeechSamples
) {
    (void)clazz;
    TinylidModel *m = (TinylidModel *)(intptr_t)handle;
    if (!m || !jSamples || !jCandidates) return (*env)->NewStringUTF(env, "");

    const char *cands = (*env)->GetStringUTFChars(env, jCandidates, NULL);
    if (!cands || cands[0] == '\0') {
        if (cands) (*env)->ReleaseStringUTFChars(env, jCandidates, cands);
        return (*env)->NewStringUTF(env, "");
    }
    jsize total = (*env)->GetArrayLength(env, jSamples);
    if (total <= 0 || (minSpeechSamples > 0 && total < minSpeechSamples)) {
        (*env)->ReleaseStringUTFChars(env, jCandidates, cands);
        return (*env)->NewStringUTF(env, "");
    }
    jfloat *samples = (*env)->GetFloatArrayElements(env, jSamples, NULL);
    if (!samples) {
        (*env)->ReleaseStringUTFChars(env, jCandidates, cands);
        return (*env)->NewStringUTF(env, "");
    }

    // If VAD is attached, verify trimmed speech duration >= minSpeechSamples (300 ms = 4800 samples)
    int speech_ok = 1;
    if (minSpeechSamples > 0) {
        float *speech_tmp = (float *)malloc((size_t)total * sizeof(float));
        if (speech_tmp) {
            int64_t speech_n = tinylid_speech(m, samples, (size_t)total, speech_tmp);
            free(speech_tmp);
            if (speech_n >= 0 && speech_n < (int64_t)minSpeechSamples) {
                speech_ok = 0;
            }
        }
    }

    char lang_out[64];
    lang_out[0] = '\0';
    float prob = 0.0f;
    int32_t rc = 0;
    if (speech_ok) {
        rc = tinylid_detect(m, samples, (size_t)total, cands, lang_out, sizeof(lang_out), &prob);
    }
    (*env)->ReleaseFloatArrayElements(env, jSamples, samples, JNI_ABORT);
    (*env)->ReleaseStringUTFChars(env, jCandidates, cands);

    if (rc != 1 || lang_out[0] == '\0') {
        return (*env)->NewStringUTF(env, "");
    }
    char out[96];
    snprintf(out, sizeof(out), "%s:%.4f", lang_out, prob);
    return (*env)->NewStringUTF(env, out);
}
