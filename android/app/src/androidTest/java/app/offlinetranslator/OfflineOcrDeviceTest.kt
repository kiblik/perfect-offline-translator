package app.offlinetranslator

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.net.Uri
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.offlinetranslator.engine.NetworkGuard
import app.offlinetranslator.engine.OfflineOcrEngine
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.FileOutputStream

@RunWith(AndroidJUnit4::class)
class OfflineOcrDeviceTest {

    private fun saveJpeg(bmp: Bitmap, file: File): Uri {
        FileOutputStream(file).use { out ->
            bmp.compress(Bitmap.CompressFormat.JPEG, 92, out)
        }
        return Uri.fromFile(file)
    }

    @Test
    fun offlineCameraPhotoOcrWorksAirGappedOnRealHardware() = runBlocking {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val prevLockdown = NetworkGuard.isLockedDown()
        NetworkGuard.setLockedDown(ctx, true) // Enforce 100% air-gapped zero-network execution
        try {
            val engine = OfflineOcrEngine(ctx)
            val installed = engine.listInstalledTessCodes()
            assertTrue("Expected bundled eng in $installed", "eng" in installed)
            assertTrue("Expected bundled slk in $installed", "slk" in installed)

            // 1. Gift voucher card ("Darčekový poukaz") resting on a dark desk with colorful accents
            val voucherBmp = Bitmap.createBitmap(1200, 1500, Bitmap.Config.ARGB_8888)
            Canvas(voucherBmp).apply {
                drawColor(Color.rgb(42, 36, 32))
                val cardPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    shader = LinearGradient(
                        240f, 380f, 960f, 1100f,
                        Color.rgb(240, 226, 206),
                        Color.rgb(214, 190, 166),
                        Shader.TileMode.CLAMP,
                    )
                }
                drawRoundRect(RectF(240f, 380f, 960f, 1100f), 28f, 28f, cardPaint)
                // Decorative pastel splashes on card corners (like a real gift voucher)
                val accent1 = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(160, 196, 212) }
                drawCircle(290f, 440f, 90f, accent1)
                val accent2 = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(236, 152, 112) }
                drawCircle(900f, 1020f, 120f, accent2)

                val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(48, 38, 34)
                    textSize = 96f
                    typeface = Typeface.SERIF
                    textAlign = Paint.Align.CENTER
                }
                drawText("Darčekový", 600f, 700f, textPaint)
                drawText("poukaz", 600f, 820f, textPaint)
            }
            val voucherFile = File(ctx.cacheDir, "test_voucher.jpg")
            val resVoucher = engine.ocrAndDetectImageUri(saveJpeg(voucherBmp, voucherFile), langHint = "auto", targetLang = "sk")
            voucherBmp.recycle()
            voucherFile.delete()
            assertTrue("Voucher OCR missed 'Darčekový': ${resVoucher.text}", resVoucher.text.contains("Darčekový", ignoreCase = true))
            assertTrue("Voucher OCR missed 'poukaz': ${resVoucher.text}", resVoucher.text.contains("poukaz", ignoreCase = true))
            assertEquals("Expected auto-detected Slovak", "sk", resVoucher.detectedLang)

            // 2. Heavily shadowed page photo (60% shadow gradient across right half)
            val shadowBmp = Bitmap.createBitmap(1200, 520, Bitmap.Config.ARGB_8888)
            Canvas(shadowBmp).apply {
                val bgPaint = Paint().apply {
                    shader = LinearGradient(
                        0f, 0f, 1200f, 0f,
                        Color.rgb(236, 226, 205),
                        Color.rgb(92, 86, 76),
                        Shader.TileMode.CLAMP,
                    )
                }
                drawRect(0f, 0f, 1200f, 520f, bgPaint)
                val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(24, 22, 20)
                    textSize = 48f
                    typeface = Typeface.SANS_SERIF
                }
                drawText("Zmluva o poskytovaní služieb", 60f, 180f, tp)
                drawText("Táto zmluva nadobúda platnosť dňom podpisu.", 60f, 280f, tp)
            }
            val shadowFile = File(ctx.cacheDir, "test_shadow.jpg")
            val resShadow = engine.ocrAndDetectImageUri(saveJpeg(shadowBmp, shadowFile), langHint = "auto", targetLang = "en")
            shadowBmp.recycle()
            shadowFile.delete()
            assertTrue("Shadow OCR missed start: ${resShadow.text}", resShadow.text.contains("Zmluva", ignoreCase = true))
            assertTrue("Shadow OCR missed shadowed right half: ${resShadow.text}", resShadow.text.contains("podpisu", ignoreCase = true))

            // 3. Dark-mode screen photo (light text on dark background)
            val darkBmp = Bitmap.createBitmap(1050, 360, Bitmap.Config.ARGB_8888)
            Canvas(darkBmp).apply {
                drawColor(Color.rgb(18, 24, 36))
                val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(235, 242, 250)
                    textSize = 46f
                    typeface = Typeface.SANS_SERIF
                }
                drawText("Privacy works 100% offline on device.", 60f, 160f, tp)
                drawText("No cloud APIs and zero tracking.", 60f, 240f, tp)
            }
            val darkFile = File(ctx.cacheDir, "test_dark.jpg")
            val resDark = engine.ocrAndDetectImageUri(saveJpeg(darkBmp, darkFile), langHint = "auto", targetLang = "sk")
            darkBmp.recycle()
            darkFile.delete()
            assertTrue("Dark-mode OCR failed: ${resDark.text}", resDark.text.contains("Privacy", ignoreCase = true))
            assertTrue("Dark-mode OCR failed line 2: ${resDark.text}", resDark.text.contains("tracking", ignoreCase = true))
            assertEquals("Expected auto-detected English", "en", resDark.detectedLang)
        } finally {
            NetworkGuard.setLockedDown(ctx, prevLockdown)
        }
    }
}
