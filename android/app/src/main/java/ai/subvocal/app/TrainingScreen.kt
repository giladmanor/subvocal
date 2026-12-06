package ai.subvocal.app

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import java.util.Locale

/**
 * The training screen: the progress line, the card, the recording sign, and the buttons.
 * The screen starts the recording when it opens, and stops it when it closes.
 */
@Composable
fun TrainingScreen(vm: TrainingViewModel, ptt: PttViewModel) {
    val context = LocalContext.current
    val view = LocalView.current
    var hasMic by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val askMic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { hasMic = it }

    // The screen stays on while the training screen shows.
    DisposableEffect(Unit) {
        view.keepScreenOn = true
        onDispose {
            view.keepScreenOn = false
            vm.close()
        }
    }
    LaunchedEffect(hasMic) {
        if (!hasMic) {
            askMic.launch(Manifest.permission.RECORD_AUDIO)
        } else {
            // The TTS voice must not go into the recording.
            ptt.stopSpeech()
            vm.open()
        }
    }

    val recording = vm.phase == TrainingViewModel.Phase.RECORDING
    Column(
        modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        HebrewText("הוקלטו ${vm.recordedCards} מתוך ${vm.totalCards} כרטיסים · ${vm.totalTakes} הקלטות", 16, StatusColor)
        RecordSign(recording, vm.seconds, vm.level)
        Box(
            modifier = Modifier.weight(1f).fillMaxWidth().verticalScroll(rememberScrollState()),
            contentAlignment = Alignment.Center,
        ) {
            val card = vm.card
            Column(Modifier.fillMaxWidth().padding(vertical = 24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                when {
                    !hasMic -> HebrewText("אין הרשאה למיקרופון. אשרו את ההרשאה בהגדרות של האפליקציה.", 22, Amber)
                    vm.phase == TrainingViewModel.Phase.LOADING -> HebrewText("טוען…", 22, StatusColor)
                    card == null -> HebrewText(vm.message, 22, Amber)
                    card.isWord -> {
                        CardText(TrainingCard.CARRIER, 34, FontWeight.Normal)
                        CardText(card.text, 60, FontWeight.Bold)
                    }
                    else -> CardText(card.text, 38, FontWeight.Bold)
                }
            }
        }
        if (vm.message.isNotEmpty() && vm.card != null) {
            HebrewText(vm.message, 18, if (vm.phase == TrainingViewModel.Phase.PAUSED) Amber else StatusColor)
        }
        Spacer(Modifier.height(8.dp))
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            if (vm.phase == TrainingViewModel.Phase.PAUSED) {
                BigButton("המשך", enabled = hasMic, color = Red, modifier = Modifier.weight(1f)) { vm.resume() }
            }
            BigButton(
                "הבא", enabled = hasMic && vm.card != null &&
                    (recording || vm.phase == TrainingViewModel.Phase.PAUSED),
                color = Blue, modifier = Modifier.weight(1f),
            ) { vm.next() }
        }
        Spacer(Modifier.height(8.dp))
    }
}

@Composable
private fun CardText(text: String, size: Int, weight: FontWeight) {
    Text(
        text = text,
        modifier = Modifier.fillMaxWidth().padding(vertical = 6.dp),
        color = Color.White,
        fontSize = size.sp,
        lineHeight = (size * 1.35f).sp,
        fontWeight = weight,
        textAlign = TextAlign.Center,
        style = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.ContentOrRtl),
    )
}

/** A red dot that pulses, the word "מקליט", the clock, and a level bar. Grey when the microphone is off. */
@Composable
private fun RecordSign(recording: Boolean, seconds: Int, level: Float) {
    val pulse by rememberInfiniteTransition(label = "pulse").animateFloat(
        initialValue = 1f, targetValue = 0.3f,
        animationSpec = infiniteRepeatable(tween(600), RepeatMode.Reverse), label = "dot",
    )
    val shape = RoundedCornerShape(16.dp)
    Row(
        modifier = Modifier.fillMaxWidth().padding(top = 8.dp).height(56.dp).clip(shape)
            .background(if (recording) Color(0xFF3A1416) else Surface).padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(
            Modifier.size(24.dp).alpha(if (recording) pulse else 1f).clip(CircleShape)
                .background(if (recording) Red else Disabled),
        )
        Spacer(Modifier.width(12.dp))
        Text(
            if (recording) "מקליט" else "המיקרופון כבוי",
            color = if (recording) Color.White else Grey, fontSize = 22.sp, fontWeight = FontWeight.Bold,
        )
        Spacer(Modifier.width(12.dp))
        // The level bar: the RMS level on a scale of -60..0 dBFS.
        val db = if (level > 0f) 20 * kotlin.math.log10(level) else -60f
        val part = ((db + 60f) / 60f).coerceIn(0f, 1f)
        Box(Modifier.weight(1f).height(12.dp).clip(RoundedCornerShape(6.dp)).background(Disabled)) {
            if (recording) Box(Modifier.fillMaxHeight().fillMaxWidth(part).background(Red))
        }
        Spacer(Modifier.width(12.dp))
        Text(
            if (recording) String.format(Locale.US, "%d / %d", seconds, EndOfSpeech.MAX_SAMPLES / EndOfSpeech.RATE) else "",
            color = Grey, fontSize = 18.sp,
        )
    }
}
