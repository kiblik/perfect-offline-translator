import java.net.URI
import java.security.MessageDigest

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "app.offlinetranslator"
    compileSdk {
        version = release(37) {
            minorApiLevel = 0
        }
    }

    defaultConfig {
        applicationId = "app.offlinetranslator"
        minSdk = 26
        targetSdk = 35
        versionCode = 20
        versionName = "1.6.2"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    splits {
        abi {
            isEnable = true
            reset()
            include("arm64-v8a", "x86_64")
            isUniversalApk = true
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        aidl = true
    }

    androidResources {
        noCompress += listOf("bin")
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.05.00")
    implementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    // On-device offline llama.cpp GGUF inference engine (ARM64 + x86_64)
    implementation("com.llamatik:core:2.6.0")

    // On-device offline Google LiteRT-LM engine + Google Tensor NPU runtime (Apache-2.0, zero Play Services)
    // Unlocks hardware-accelerated Google Tensor G5/G6 EdgeTPU NPU & GPU (ML Drift) for .litertlm models!
    // Exclude optional Play AI Delivery & Play Services transitive deps — we download .litertlm directly via HTTPS!
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1") {
        exclude(group = "com.google.android.play")
        exclude(group = "com.google.android.gms")
    }
    implementation("com.google.ai.edge.litert:litert-npu-runtime-google-tensor:2.4.1")

    // On-device offline neural TTS runtime (Sherpa-ONNX v1.13.8: Kokoro-82M + Piper VITS + MMS + espeak-ng)
    implementation(files("libs/sherpa-onnx-static-1.13.8.aar"))

    // Pure-Java tar.bz2 extraction for on-demand offline neural voice & ASR packs
    implementation("org.apache.commons:commons-compress:1.27.1")

    // Pure-Android offline PDF text extraction (supports large PDFs up to 150 MB)
    implementation("com.tom-roush:pdfbox-android:2.0.27.0")

    // 100% open-source offline Tesseract 5 OCR for scanned image-only PDFs & photos (works on GrapheneOS, zero Play Services)
    implementation("cz.adaptech.tesseract4android:tesseract4android-openmp:4.9.0")

    // Pure-Java offline QR code matrix encoder for Donate modal (zero network)
    implementation("com.google.zxing:core:3.5.3")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}

val sherpaAarFile = layout.projectDirectory.file("libs/sherpa-onnx-static-1.13.8.aar").asFile
val sherpaAarUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.8/sherpa-onnx-static-link-onnxruntime-1.13.8.aar"
val sherpaAarSha256 = "b22c3fc1b6a45666d28892bb2f7694beeb77a8362d7ebd77c1a5431ec9435471"

val ensureSherpaOnnxAar by tasks.registering {
    outputs.file(sherpaAarFile)
    doLast {
        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { inp ->
                val buf = ByteArray(65536)
                while (true) {
                    val n = inp.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
        if (sherpaAarFile.exists() && sha256(sherpaAarFile) == sherpaAarSha256) return@doLast
        sherpaAarFile.parentFile.mkdirs()
        val tmp = File(sherpaAarFile.parentFile, "${sherpaAarFile.name}.tmp")
        URI(sherpaAarUrl).toURL().openStream().use { inp ->
            tmp.outputStream().use { out -> inp.copyTo(out) }
        }
        val actual = sha256(tmp)
        if (actual != sherpaAarSha256) {
            tmp.delete()
            error("Sherpa-ONNX AAR SHA-256 mismatch: expected $sherpaAarSha256, got $actual")
        }
        tmp.renameTo(sherpaAarFile)
    }
}

val bundledTessdataSpecs = listOf(
    Triple(
        "eng.traineddata",
        "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/eng.traineddata",
        "7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2",
    ),
    Triple(
        "slk.traineddata",
        "https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/slk.traineddata",
        "fbcc400a9c74c6a13d922fcb1211b655d1b165387b675ed75cd2dbd756b974a5",
    ),
)

val ensureBundledOcrTessdata by tasks.registering {
    val tessDir = layout.projectDirectory.dir("src/main/assets/tessdata").asFile
    outputs.files(bundledTessdataSpecs.map { File(tessDir, it.first) })
    doLast {
        fun sha256(f: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            f.inputStream().use { inp ->
                val buf = ByteArray(65536)
                while (true) {
                    val n = inp.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }
        tessDir.mkdirs()
        for ((name, url, expectedSha) in bundledTessdataSpecs) {
            val dest = File(tessDir, name)
            if (dest.exists() && sha256(dest) == expectedSha) continue
            val tmp = File(tessDir, "$name.tmp")
            URI(url).toURL().openStream().use { inp ->
                tmp.outputStream().use { out -> inp.copyTo(out) }
            }
            val actual = sha256(tmp)
            if (actual != expectedSha) {
                tmp.delete()
                error("Bundled OCR $name SHA-256 mismatch: expected $expectedSha, got $actual")
            }
            tmp.renameTo(dest)
        }
    }
}

tasks.named("preBuild") {
    dependsOn(ensureSherpaOnnxAar, ensureBundledOcrTessdata)
}
