package app.offlinetranslator

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Matrix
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

            // 1. Tilted (-6 deg) FRONT gift voucher ("Darčekový poukaz") on dark desk with watercolor accents
            val card1 = Bitmap.createBitmap(780, 780, Bitmap.Config.ARGB_8888)
            Canvas(card1).apply {
                drawColor(Color.rgb(236, 220, 204))
                drawCircle(90f, 90f, 130f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(160, 196, 212) })
                drawCircle(700f, 680f, 160f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(232, 132, 82) })
                val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(48, 38, 34)
                    textSize = 96f
                    typeface = Typeface.SERIF
                    textAlign = Paint.Align.CENTER
                }
                drawText("Darčekový", 390f, 360f, tp)
                drawText("poukaz", 390f, 475f, tp)
            }
            val voucherBmp = Bitmap.createBitmap(1200, 1400, Bitmap.Config.ARGB_8888)
            Canvas(voucherBmp).apply {
                drawColor(Color.rgb(42, 36, 32))
                val m = Matrix().apply {
                    postRotate(-6f, 390f, 390f)
                    postTranslate(210f, 310f)
                }
                drawBitmap(card1, m, Paint(Paint.FILTER_BITMAP_FLAG))
            }
            card1.recycle()
            val voucherFile = File(ctx.cacheDir, "test_voucher_front.jpg")
            val resVoucher = engine.ocrAndDetectImageUri(saveJpeg(voucherBmp, voucherFile), langHint = "auto", targetLang = "sk")
            voucherBmp.recycle()
            voucherFile.delete()
            assertEquals("Expected PP-OCRv5 engine", "PP-OCRv5", resVoucher.tessLangs)
            assertTrue("Front voucher OCR missed 'Darčekový': ${resVoucher.text}", resVoucher.text.contains("Darčekový", ignoreCase = true))
            assertTrue("Front voucher OCR missed 'poukaz': ${resVoucher.text}", resVoucher.text.contains("poukaz", ignoreCase = true))

            // 2. Tilted (+7 deg) BACK gift voucher with italic serif Slovak text over orange watercolor flower
            val card2 = Bitmap.createBitmap(860, 860, Bitmap.Config.ARGB_8888)
            Canvas(card2).apply {
                drawColor(Color.rgb(234, 214, 200))
                drawCircle(80f, 700f, 220f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(224, 118, 62) })
                drawCircle(780f, 100f, 160f, Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(158, 196, 210) })
                val tp = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(55, 44, 38)
                    textSize = 52f
                    typeface = Typeface.create(Typeface.SERIF, Typeface.ITALIC)
                    textAlign = Paint.Align.CENTER
                }
                drawText("na zvukovú masáž", 430f, 360f, tp)
                drawText("spievajúcimi misami", 430f, 435f, tp)
                drawText("Petra Hessa", 430f, 510f, tp)
            }
            val backBmp = Bitmap.createBitmap(1280, 1440, Bitmap.Config.ARGB_8888)
            Canvas(backBmp).apply {
                drawColor(Color.rgb(42, 36, 32))
                val m = Matrix().apply {
                    postRotate(7f, 430f, 430f)
                    postTranslate(210f, 290f)
                }
                drawBitmap(card2, m, Paint(Paint.FILTER_BITMAP_FLAG))
            }
            card2.recycle()
            val backFile = File(ctx.cacheDir, "test_voucher_back.jpg")
            val resBack = engine.ocrAndDetectImageUri(saveJpeg(backBmp, backFile), langHint = "auto", targetLang = "en")
            backBmp.recycle()
            backFile.delete()
            assertEquals("Expected PP-OCRv5 engine", "PP-OCRv5", resBack.tessLangs)
            assertTrue("Back voucher OCR missed 'zvukovú masáž': ${resBack.text}", resBack.text.contains("zvukovú masáž", ignoreCase = true))
            assertTrue("Back voucher OCR missed 'spievajúcimi misami': ${resBack.text}", resBack.text.contains("spievajúcimi misami", ignoreCase = true))
            assertTrue("Back voucher OCR missed 'Petra Hessa': ${resBack.text}", resBack.text.contains("Petra Hessa", ignoreCase = true))

            // 3. Heavily shadowed page photo (60% shadow gradient across right half)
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

            // 4. Dark-mode screen photo (light text on dark background)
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
