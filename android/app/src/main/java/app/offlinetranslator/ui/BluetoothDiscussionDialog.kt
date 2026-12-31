package app.offlinetranslator.ui

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.automirrored.filled.VolumeUp
import androidx.compose.material.icons.filled.Bluetooth
import androidx.compose.material.icons.filled.BluetoothConnected
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Delete
import androidx.compose.material.icons.filled.Mic
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.core.content.ContextCompat
import app.offlinetranslator.BtDiscussionEntry
import app.offlinetranslator.TranslatorUiState
import app.offlinetranslator.TranslatorViewModel
import app.offlinetranslator.engine.LanguageCatalog

/**
 * Full-screen 100% Offline Multi-Device Bluetooth Discussion Dialog.
 * Supports 2–8+ Android phones around a table with zero internet, zero Wi-Fi, zero SIM,
 * zero Play Services — BitChat Dual-Role BLE GATT Mesh + AES-256-GCM room encryption + Hold-to-Talk + live
 * per-device offline translation & TTS!
 */
@Composable
fun BluetoothDiscussionDialog(
    state: TranslatorUiState,
    s: UiStrings,
    vm: TranslatorViewModel,
    onDismiss: () -> Unit,
) {
    val context = LocalContext.current
    val extras = LocalAppThemeExtras.current
    val mesh = state.btMeshState
    val listState = rememberLazyListState()

    var roomCodeInput by remember(state.btSavedRoomCode) { mutableStateOf(state.btSavedRoomCode) }
    var nameInput by remember(state.btUserDisplayName) { mutableStateOf(state.btUserDisplayName) }
    var draftMessage by remember { mutableStateOf("") }
    var langPickerExpanded by remember { mutableStateOf(false) }

    val requiredBtPermissions = remember {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            arrayOf(
                Manifest.permission.BLUETOOTH_SCAN,
                Manifest.permission.BLUETOOTH_ADVERTISE,
                Manifest.permission.BLUETOOTH_CONNECT,
            )
        } else {
            arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
        }
    }

    var pendingStartRoom by remember { mutableStateOf(false) }
    val btPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        val allOk = grants.values.all { it }
        val shouldStart = pendingStartRoom
        pendingStartRoom = false
        if (allOk && shouldStart) {
            vm.startBtDiscussionRoom(roomCodeInput, nameInput)
        } else if (!allOk) {
            Toast.makeText(context, s.btPermNeeded, Toast.LENGTH_LONG).show()
        }
    }

    val micPermLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (!granted) {
            Toast.makeText(context, s.micPermissionNeeded, Toast.LENGTH_LONG).show()
        }
    }

    fun startRoomWithPermissions() {
        val missing = requiredBtPermissions.filter {
            ContextCompat.checkSelfPermission(context, it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            vm.startBtDiscussionRoom(roomCodeInput, nameInput)
        } else {
            pendingStartRoom = true
            btPermLauncher.launch(missing.toTypedArray())
        }
    }

    fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    LaunchedEffect(state.btMessages.size) {
        if (state.btMessages.isNotEmpty()) {
            listState.animateScrollToItem(state.btMessages.lastIndex)
        }
    }

    Dialog(
        onDismissRequest = onDismiss,
        properties = DialogProperties(usePlatformDefaultWidth = false),
    ) {
        Surface(
            modifier = Modifier
                .fillMaxWidth()
                .fillMaxHeight(0.94f)
                .padding(horizontal = 10.dp, vertical = 12.dp),
            shape = RoundedCornerShape(extras.cardRadiusDp.dp),
            color = MaterialTheme.colorScheme.background,
            border = BorderStroke(1.25.dp, extras.accentBorder.copy(alpha = 0.55f)),
            tonalElevation = 8.dp,
        ) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(14.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                // Header
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.weight(1f),
                    ) {
                        Icon(
                            imageVector = if (mesh.active) Icons.Default.BluetoothConnected else Icons.Default.Bluetooth,
                            contentDescription = null,
                            tint = if (mesh.active) extras.statusGreen else MaterialTheme.colorScheme.primary,
                        )
                        Column {
                            Text(
                                text = s.btGroupTitle,
                                style = MaterialTheme.typography.titleMedium,
                                fontWeight = FontWeight.Bold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                            Text(
                                text = if (mesh.active) {
                                    "PIN ${mesh.roomCode} • ${mesh.peers.size} ${s.btPeersConnected} • ${mesh.transportLabel}"
                                } else {
                                    "100% Offline • BitChat BLE Mesh • AES-256-GCM"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                color = if (mesh.active) extras.statusGreen else MaterialTheme.colorScheme.onSurfaceVariant,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                            )
                        }
                    }
                    IconButton(onClick = onDismiss) {
                        Icon(Icons.Default.Close, contentDescription = s.closeBtn)
                    }
                }

                // My target display language picker & Auto-Speak toggle
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Box(modifier = Modifier.weight(1f)) {
                        val myLangInfo = LanguageCatalog.find(state.targetLang)
                        OutlinedButton(
                            onClick = { langPickerExpanded = true },
                            modifier = Modifier.fillMaxWidth(),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                        ) {
                            Text(
                                text = "→ ${LanguageCatalog.displayName(myLangInfo, s.code)}",
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                        DropdownMenu(
                            expanded = langPickerExpanded,
                            onDismissRequest = { langPickerExpanded = false },
                        ) {
                            LanguageCatalog.targetLanguages(state.vulgarModeEnabled).forEach { lang ->
                                DropdownMenuItem(
                                    text = { Text("${LanguageCatalog.displayName(lang, s.code)} (${lang.code})") },
                                    onClick = {
                                        langPickerExpanded = false
                                        vm.setTargetLang(lang.code)
                                    },
                                )
                            }
                        }
                    }
                    FilterChip(
                        selected = state.btAutoSpeak,
                        onClick = vm::toggleBtAutoSpeak,
                        label = { Text("🔊 ${s.btAutoSpeakLabel}", maxLines = 1) },
                    )
                }

                mesh.errorText?.let { err ->
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer),
                        shape = RoundedCornerShape(10.dp),
                    ) {
                        Text(
                            text = err,
                            color = MaterialTheme.colorScheme.onErrorContainer,
                            style = MaterialTheme.typography.bodySmall,
                            modifier = Modifier.padding(10.dp),
                        )
                    }
                }

                if (!mesh.active) {
                    // Join / Create Room Setup Card
                    Card(
                        shape = RoundedCornerShape(14.dp),
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                        border = BorderStroke(1.dp, extras.cardBorder),
                    ) {
                        Column(
                            modifier = Modifier.fillMaxWidth().padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Text(
                                text = s.btGroupSubtitle,
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                OutlinedTextField(
                                    value = roomCodeInput,
                                    onValueChange = { roomCodeInput = it.uppercase().take(8) },
                                    label = { Text(s.btRoomCodeLabel) },
                                    singleLine = true,
                                    modifier = Modifier.weight(1f),
                                )
                                OutlinedButton(
                                    onClick = { roomCodeInput = vm.generateNewBtRoomCode() },
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 14.dp),
                                ) {
                                    Icon(Icons.Default.Refresh, contentDescription = s.btCreateRoomBtn, modifier = Modifier.size(18.dp))
                                }
                            }
                            OutlinedTextField(
                                value = nameInput,
                                onValueChange = { nameInput = it.take(24) },
                                label = { Text(s.btYourNameLabel) },
                                singleLine = true,
                                modifier = Modifier.fillMaxWidth(),
                            )
                            Button(
                                onClick = { startRoomWithPermissions() },
                                modifier = Modifier.fillMaxWidth().height(48.dp),
                                shape = RoundedCornerShape(12.dp),
                            ) {
                                Icon(Icons.Default.Bluetooth, contentDescription = null, modifier = Modifier.size(18.dp))
                                Spacer(Modifier.width(8.dp))
                                Text(s.btJoinRoomBtn, fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                    Spacer(Modifier.weight(1f))
                } else {
                    // Active Mesh Status & Connected Peers Pill Strip
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = extras.subtleSurface,
                        border = BorderStroke(1.dp, extras.cardBorder),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Column(
                            modifier = Modifier.padding(10.dp),
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = mesh.statusText.ifBlank { "Room ${mesh.roomCode}" },
                                    style = MaterialTheme.typography.labelSmall,
                                    color = extras.statusGreen,
                                    fontWeight = FontWeight.Bold,
                                    modifier = Modifier.weight(1f),
                                )
                                if (state.btMessages.isNotEmpty()) {
                                    IconButton(onClick = vm::clearBtMessages, modifier = Modifier.size(26.dp)) {
                                        Icon(Icons.Default.Delete, contentDescription = s.clearDesc, modifier = Modifier.size(16.dp))
                                    }
                                }
                                TextButton(
                                    onClick = vm::stopBtDiscussionRoom,
                                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                                ) {
                                    Text(s.btLeaveRoomBtn, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.labelMedium)
                                }
                            }
                            if (mesh.peers.isEmpty()) {
                                Text(
                                    text = s.btNoPeersHint,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            } else {
                                Row(
                                    modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                ) {
                                    mesh.peers.forEach { peer ->
                                        Surface(
                                            shape = RoundedCornerShape(999.dp),
                                            color = MaterialTheme.colorScheme.primaryContainer,
                                        ) {
                                            Text(
                                                text = "● ${peer.displayName} (${peer.languageCode.uppercase()})",
                                                style = MaterialTheme.typography.labelSmall,
                                                fontWeight = FontWeight.SemiBold,
                                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Live Bilingual Chat Transcript
                    LazyColumn(
                        state = listState,
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f),
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        items(state.btMessages, key = { it.id }) { item ->
                            BtMessageBubble(
                                item = item,
                                s = s,
                                onSpeak = {
                                    vm.speakText(
                                        item.translatedText.ifBlank { item.originalText },
                                        item.targetLang,
                                        "bt_${item.id}",
                                    )
                                },
                                onCopy = {
                                    val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                                    cm.setPrimaryClip(
                                        ClipData.newPlainText("BT Translation", item.translatedText.ifBlank { item.originalText })
                                    )
                                    Toast.makeText(context, s.copiedToast, Toast.LENGTH_SHORT).show()
                                },
                            )
                        }
                    }

                    HorizontalDivider(color = extras.cardBorder)

                    // Optional Text Input Fallback (works even without mic/ASR)
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        OutlinedTextField(
                            value = draftMessage,
                            onValueChange = { draftMessage = it },
                            placeholder = { Text(s.btTypePlaceholder, style = MaterialTheme.typography.bodySmall) },
                            singleLine = true,
                            modifier = Modifier.weight(1f),
                        )
                        IconButton(
                            onClick = {
                                if (draftMessage.isNotBlank()) {
                                    vm.sendBtTextMessage(draftMessage)
                                    draftMessage = ""
                                }
                            },
                            enabled = draftMessage.isNotBlank(),
                        ) {
                            Icon(Icons.AutoMirrored.Filled.Send, contentDescription = s.btSendBtn, tint = MaterialTheme.colorScheme.primary)
                        }
                    }

                    // Mic level bar while recording
                    if (state.btPttRecording) {
                        LinearProgressIndicator(
                            progress = { state.btPttMicLevel.coerceIn(0.08f, 1f) },
                            modifier = Modifier.fillMaxWidth().height(6.dp),
                            color = Color(0xFF16A34A),
                        )
                    }

                    // Giant Ergonomic Hold-to-Talk Button (inspired by zero-cutoff PTT live translators)
                    val pttBg = when {
                        state.btPttRecording -> Color(0xFFDC2626)
                        state.btPttTranscribing -> MaterialTheme.colorScheme.secondary
                        else -> MaterialTheme.colorScheme.primary
                    }
                    Surface(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(64.dp)
                            .clip(RoundedCornerShape(16.dp))
                            .pointerInput(mesh.active, state.btPttTranscribing) {
                                detectTapGestures(
                                    onPress = {
                                        if (!hasMicPermission()) {
                                            micPermLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                            return@detectTapGestures
                                        }
                                        vm.startBtPushToTalk()
                                        try {
                                            tryAwaitRelease()
                                        } finally {
                                            vm.stopBtPushToTalk()
                                        }
                                    }
                                )
                            },
                        shape = RoundedCornerShape(16.dp),
                        color = pttBg,
                    ) {
                        Row(
                            modifier = Modifier.fillMaxSize(),
                            horizontalArrangement = Arrangement.Center,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            if (state.btPttTranscribing) {
                                CircularProgressIndicator(
                                    modifier = Modifier.size(20.dp),
                                    strokeWidth = 2.dp,
                                    color = MaterialTheme.colorScheme.onPrimary,
                                )
                                Spacer(Modifier.width(10.dp))
                                Text(
                                    text = s.btTranscribing,
                                    color = MaterialTheme.colorScheme.onPrimary,
                                    fontWeight = FontWeight.Bold,
                                )
                            } else {
                                Box(
                                    modifier = Modifier
                                        .size(32.dp)
                                        .clip(CircleShape)
                                        .background(Color.White.copy(alpha = 0.2f)),
                                    contentAlignment = Alignment.Center,
                                ) {
                                    Icon(
                                        Icons.Default.Mic,
                                        contentDescription = null,
                                        tint = Color.White,
                                        modifier = Modifier.size(20.dp),
                                    )
                                }
                                Spacer(Modifier.width(10.dp))
                                Text(
                                    text = if (state.btPttRecording) s.btReleaseToSend else s.btHoldToTalk,
                                    color = Color.White,
                                    fontWeight = FontWeight.ExtraBold,
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun BtMessageBubble(
    item: BtDiscussionEntry,
    s: UiStrings,
    onSpeak: () -> Unit,
    onCopy: () -> Unit,
) {
    val bg = if (item.isSelf) {
        MaterialTheme.colorScheme.primaryContainer
    } else {
        MaterialTheme.colorScheme.surfaceVariant
    }
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = bg,
        modifier = Modifier.fillMaxWidth(),
    ) {
        Column(
            modifier = Modifier.padding(10.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "${item.senderName} • ${item.sourceLang.uppercase()} → ${item.targetLang.uppercase()}",
                    style = MaterialTheme.typography.labelSmall,
                    fontWeight = FontWeight.Bold,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.weight(1f),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
                Row {
                    IconButton(onClick = onSpeak, modifier = Modifier.size(26.dp)) {
                        Icon(
                            Icons.AutoMirrored.Filled.VolumeUp,
                            contentDescription = s.speakBtn,
                            modifier = Modifier.size(16.dp),
                            tint = MaterialTheme.colorScheme.primary,
                        )
                    }
                    IconButton(onClick = onCopy, modifier = Modifier.size(26.dp)) {
                        Icon(
                            Icons.Default.ContentCopy,
                            contentDescription = s.copyDesc,
                            modifier = Modifier.size(16.dp),
                            tint = MaterialTheme.colorScheme.primary,
                        )
                    }
                }
            }
            if (!item.isSelf && item.originalText != item.translatedText) {
                Text(
                    text = item.originalText,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (item.isTranslating) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    CircularProgressIndicator(modifier = Modifier.size(14.dp), strokeWidth = 2.dp)
                    Text(s.translatingLocal, style = MaterialTheme.typography.labelSmall)
                }
            } else {
                Text(
                    text = item.translatedText.ifBlank { item.originalText },
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = MaterialTheme.colorScheme.onSurface,
                )
            }
        }
    }
}
