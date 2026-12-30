#include <jni.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <android/log.h>
#include "tinyasr.h"
#include "tinylid.h"

#define LOG_TAG "TinyAsrJNI"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    if (!path || !out_len) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > 200L * 1024L * 1024L) {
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
    if (threads > 1) {
        tinyasr_set_threads(m, (uint32_t)threads);
    }
    LOGI("Loaded TinyASR v%u (langs=%u, threads=%d)", tinyasr_version(), tinyasr_lang_count(m), threads);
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
    JNIEnv *env, jclass clazz, jlong handle, jstring jLang, jfloatArray jSamples, jint beam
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

JNIEXPORT jlong JNICALL
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeLoadLid(
    JNIEnv *env, jclass clazz, jstring jLidPath, jstring jVadPath, jint threads
) {
    (void)clazz;
    if (!jLidPath) return 0;
    const char *lidPath = (*env)->GetStringUTFChars(env, jLidPath, NULL);
    size_t lid_len = 0;
    uint8_t *lid_buf = read_entire_file(lidPath, &lid_len);
    (*env)->ReleaseStringUTFChars(env, jLidPath, lidPath);
    if (!lid_buf) return 0;

    TinylidModel *m = tinylid_load(lid_buf, lid_len);
    free(lid_buf);
    if (!m) return 0;

    if (jVadPath) {
        const char *vadPath = (*env)->GetStringUTFChars(env, jVadPath, NULL);
        size_t vad_len = 0;
        uint8_t *vad_buf = read_entire_file(vadPath, &vad_len);
        (*env)->ReleaseStringUTFChars(env, jVadPath, vadPath);
        if (vad_buf) {
            tinylid_set_vad(m, vad_buf, vad_len);
            free(vad_buf);
        }
    }
    if (threads > 1) {
        tinylid_set_threads(m, (uint32_t)threads);
    }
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
Java_app_offlinetranslator_engine_TinyAsrBridge_nativeDetectLang(
    JNIEnv *env, jclass clazz, jlong handle, jfloatArray jSamples, jstring jCandidates
) {
    (void)clazz;
    TinylidModel *m = (TinylidModel *)(intptr_t)handle;
    if (!m || !jSamples) return (*env)->NewStringUTF(env, "");

    const char *cands = jCandidates ? (*env)->GetStringUTFChars(env, jCandidates, NULL) : NULL;
    jsize total = (*env)->GetArrayLength(env, jSamples);
    jfloat *samples = (*env)->GetFloatArrayElements(env, jSamples, NULL);
    char lang_out[64];
    lang_out[0] = '\0';
    float prob = 0.0f;
    int32_t rc = 0;
    if (samples) {
        rc = tinylid_detect(m, samples, (size_t)total, cands, lang_out, sizeof(lang_out), &prob);
        (*env)->ReleaseFloatArrayElements(env, jSamples, samples, JNI_ABORT);
    }
    if (cands) {
        (*env)->ReleaseStringUTFChars(env, jCandidates, cands);
    }
    if (rc != 1 || lang_out[0] == '\0') {
        return (*env)->NewStringUTF(env, "");
    }
    char out[96];
    snprintf(out, sizeof(out), "%s:%.4f", lang_out, prob);
    return (*env)->NewStringUTF(env, out);
}
