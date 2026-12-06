package ai.subvocal.app

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.util.Log
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * The voice settings screen. The small round button at the top-left corner opens it.
 * The user selects the voice, the rate, the pitch, and the engine.
 * A tap on a voice or the release of a slider plays the sample sentence.
 */
@Composable
fun VoiceScreen(vm: PttViewModel) {
    val context = LocalContext.current
    val s = vm.voiceSettings
    val ltr = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.Ltr)

    LazyColumn(
        modifier = Modifier.fillMaxSize().padding(horizontal = 16.dp).imePadding(),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        item { Spacer(Modifier.height(4.dp)) }
        if (vm.voiceNotice.isNotEmpty()) {
            item { HebrewText(vm.voiceNotice, 18, Amber) }
        }
        if (vm.speakerState == Speaker.State.MISSING_HEBREW || vm.speakerState == Speaker.State.FAILED) {
            item { HebrewText("למנוע הזה אין קול עברי. בחרו מנוע אחר או התקינו את נתוני הקול.", 18, Amber) }
        }

        // The sample sentence and the play button.
        item {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                OutlinedTextField(
                    value = vm.sample,
                    onValueChange = { vm.sample = it.replace('\n', ' ') },
                    modifier = Modifier.weight(1f),
                    textStyle = TextStyle(fontSize = 20.sp, textDirection = TextDirection.ContentOrRtl, color = Color.White),
                    label = { Text("משפט לדוגמה", fontSize = 16.sp) },
                    singleLine = true,
                )
                BigButton(
                    label = "השמעה",
                    enabled = vm.speakerState == Speaker.State.READY,
                    color = Blue,
                    modifier = Modifier,
                    onClick = { vm.playSample() },
                )
            }
        }

        item { SectionTitle("קול") }
        item {
            ChoiceRow(
                title = "ברירת מחדל",
                marks = "הקול הרגיל של המנוע",
                technical = null,
                selected = s.voice == null,
                onClick = { vm.selectVoice(null) },
            )
        }
        if (vm.voices.isEmpty() && vm.speakerState == Speaker.State.LOADING) {
            item { HebrewText("טוען את רשימת הקולות…", 18, StatusColor) }
        } else if (vm.voices.isEmpty()) {
            item { HebrewText("למנוע הזה אין קולות בעברית.", 18, StatusColor) }
        }
        items(vm.voices, key = { "voice:" + it.info.name }) { v ->
            ChoiceRow(
                title = v.label,
                marks = v.marks.joinToString(" · "),
                technical = v.info.name,
                selected = s.voice == v.info.name,
                onClick = { vm.selectVoice(v.info.name) },
            )
        }

        item { SectionTitle("מהירות דיבור: ${VoiceSettings.format(s.rate)}") }
        item {
            ValueSlider(
                value = s.rate,
                onChange = { vm.setRate(it, save = false) },
                onDone = {
                    vm.setRate(vm.voiceSettings.rate, save = true)
                    vm.playSample()
                },
            )
        }
        item { SectionTitle("גובה הקול: ${VoiceSettings.format(s.pitch)}") }
        item {
            ValueSlider(
                value = s.pitch,
                onChange = { vm.setPitch(it, save = false) },
                onDone = {
                    vm.setPitch(vm.voiceSettings.pitch, save = true)
                    vm.playSample()
                },
            )
        }

        item { SectionTitle("מנוע הקול") }
        items(vm.engines, key = { "engine:" + it.name }) { e ->
            val hebrew = when {
                !e.usable -> "לא זמין לאפליקציה"
                e.hebrew == true -> "תומך בעברית"
                e.hebrew == false -> "אין עברית"
                else -> "בודק עברית…"
            }
            val google = if (e.name == VoiceSettings.GOOGLE_ENGINE) " · מומלץ" else ""
            ChoiceRow(
                title = e.label,
                marks = hebrew + google,
                technical = e.name,
                selected = vm.engine == e.name,
                onClick = { if (e.usable) vm.selectEngine(e.name) },
            )
        }

        // The on-off switch of the LLM correction (v4). A tap changes the value.
        item { SectionTitle("תיקון התמלול (LLM)") }
        item {
            val state = when (vm.llmState) {
                PttViewModel.LlmState.NO_FILE -> "אין קובץ מודל: ${vm.llmPaths.first().absolutePath}"
                PttViewModel.LlmState.LOADING -> "טוען את המודל…"
                PttViewModel.LlmState.FAILED -> "טעינת המודל נכשלה"
                PttViewModel.LlmState.READY -> "המודל מוכן"
            }
            ChoiceRow(
                title = if (s.llm) "תיקון פעיל" else "תיקון כבוי",
                marks = "מודל השפה בודק את המשפט ומתקן אותו · $state",
                technical = null,
                selected = s.llm,
                onClick = { vm.setLlmEnabled(!s.llm) },
            )
        }

        item {
            BigButton(
                label = "איפוס",
                enabled = true,
                color = Red,
                modifier = Modifier.fillMaxWidth(),
                onClick = { vm.resetVoice() },
            )
        }
        item {
            BigButton(
                label = "הגדרות הקול של המערכת",
                enabled = true,
                color = Surface,
                modifier = Modifier.fillMaxWidth(),
                onClick = { openTtsSettings(context) },
            )
        }
        item {
            Text(
                "מנוע: ${vm.engine ?: "-"} · קול: ${s.voice ?: "default"}",
                modifier = Modifier.fillMaxWidth(),
                color = Grey,
                fontSize = 12.sp,
                textAlign = TextAlign.Center,
                style = ltr,
            )
        }
        item { Spacer(Modifier.height(8.dp)) }
    }
}

@Composable
private fun SectionTitle(text: String) {
    Text(
        text,
        modifier = Modifier.fillMaxWidth().padding(top = 8.dp),
        color = Color.White,
        fontSize = 22.sp,
        fontWeight = FontWeight.Bold,
        style = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.ContentOrRtl),
    )
}

/** One row of a list that the user can select. The selected row is blue and has a check mark. */
@Composable
private fun ChoiceRow(title: String, marks: String, technical: String?, selected: Boolean, onClick: () -> Unit) {
    val shape = RoundedCornerShape(16.dp)
    val source = remember { MutableInteractionSource() }
    val rtl = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.ContentOrRtl)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 88.dp)
            .clip(shape)
            .background(if (selected) Blue else Surface)
            .then(if (selected) Modifier.border(3.dp, Color.White, shape) else Modifier)
            .liquidPress(if (selected) Blue else SurfaceLiquid, shape, source)
            .clickable(interactionSource = source, indication = null, role = Role.RadioButton, onClick = onClick)
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalArrangement = Arrangement.Center,
    ) {
        Text(
            if (selected) "$title ✓" else title,
            color = Color.White,
            fontSize = 26.sp,
            fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal,
            style = rtl,
        )
        Text(marks, color = Color.White, fontSize = 18.sp, style = rtl)
        if (technical != null) {
            // The technical name is in Latin letters. It goes from left to right.
            Text(
                technical,
                color = if (selected) Color(0xFFE3F2FD) else Grey,
                fontSize = 13.sp,
                style = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.Ltr),
                modifier = Modifier.fillMaxWidth(),
                textAlign = TextAlign.End,
            )
        }
    }
}

@Composable
private fun ValueSlider(value: Float, onChange: (Float) -> Unit, onDone: () -> Unit) {
    // 30 intervals of 0.05 from 0.5 to 2.0: 29 steps between the ends.
    Slider(
        value = value,
        onValueChange = onChange,
        onValueChangeFinished = onDone,
        valueRange = VoiceSettings.MIN_VALUE..VoiceSettings.MAX_VALUE,
        steps = 29,
        modifier = Modifier.fillMaxWidth().heightIn(min = 56.dp),
        colors = SliderDefaults.colors(
            thumbColor = Blue, activeTrackColor = Blue, inactiveTrackColor = Disabled,
            activeTickColor = Color.White, inactiveTickColor = Grey,
        ),
    )
}

/** Open the TTS settings of the system. If the phone does not have them, open the Google TTS app. */
private fun openTtsSettings(context: Context) {
    val intents = listOf(
        Intent("com.android.settings.TTS_SETTINGS"),
        Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + VoiceSettings.GOOGLE_ENGINE)),
        Intent(TextToSpeech.Engine.ACTION_INSTALL_TTS_DATA),
    )
    for (intent in intents) {
        try {
            context.startActivity(intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
            return
        } catch (e: ActivityNotFoundException) {
            Log.w("Subvocal", "cannot open ${intent.action}: $e")
        }
    }
}
