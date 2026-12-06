package ai.subvocal.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.speech.tts.TextToSpeech
import android.view.HapticFeedbackConstants
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.defaultMinSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.RectangleShape
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextDirection
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.gestures.PressGestureScope
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.absoluteOffset
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.layout.width
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.Edit
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.Icon
import androidx.compose.ui.AbsoluteAlignment
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.disabled
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp

// The colors of the screens. All text has a high contrast on the dark background.
internal val Background = Color(0xFF101418)
internal val Surface = Color(0xFF1E262E)
internal val Grey = Color(0xFF9E9E9E)
internal val StatusColor = Color(0xFFB0BEC5)
internal val Blue = Color(0xFF1E88E5)
internal val Red = Color(0xFFE53935)
internal val Amber = Color(0xFFFFA000)
internal val Disabled = Color(0xFF37474F)
// The liquid press color of a Surface button. A lighter blue tint is more visible than grey.
internal val SurfaceLiquid = Color(0xFF3D6A96)

class MainActivity : ComponentActivity() {
    private val vm: PttViewModel by viewModels()
    private val training: TrainingViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                // The UI is Hebrew. The rows go from right to left.
                CompositionLocalProvider(LocalLayoutDirection provides LayoutDirection.Rtl) {
                    AppScreen(vm, training)
                }
            }
        }
        llmTest(intent)
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        llmTest(intent)
    }

    /**
     * A test of the LLM correction without speech, only in the debug build:
     *   adb shell am start -n ai.subvocal.app/.MainActivity --es llm_test "הבגל הזה מלוח מדי"
     * The app shows the text as a final transcript, corrects it, and speaks it.
     */
    private fun llmTest(intent: android.content.Intent?) {
        val debuggable = (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0
        val text = intent?.getStringExtra("llm_test") ?: return
        intent.removeExtra("llm_test")
        if (debuggable) vm.testLlm(text)
    }

    override fun onResume() {
        super.onResume()
        // The user can push the model while the app shows the "model is missing" message.
        if (vm.phase == PttViewModel.Phase.NO_MODEL) vm.loadModel()
        // The user can install voice data in the system settings. Then read the voices again.
        vm.reloadVoices()
    }

    override fun onStop() {
        super.onStop()
        // The training screen must not record when the app is not visible.
        training.close()
    }
}

/**
 * The two tab screens and the bottom bar with two large tabs. A small round button at the
 * top-left corner opens the voice settings as a full screen. The large "אימון" button above the
 * tabs opens the training screen as a full screen.
 */
@Composable
fun AppScreen(vm: PttViewModel, training: TrainingViewModel) {
    var tab by rememberSaveable { mutableStateOf(0) }
    var voiceOpen by rememberSaveable { mutableStateOf(false) }
    var trainingOpen by rememberSaveable { mutableStateOf(false) }
    // The system Back key closes the voice settings or the training screen, and shows the last tab again.
    BackHandler(enabled = voiceOpen) { voiceOpen = false }
    BackHandler(enabled = trainingOpen) { trainingOpen = false }
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(Background)
            .safeDrawingPadding(),
    ) {
        // A TTS error shows on all screens, so that a voice that does not work is never silent.
        if (vm.ttsError.isNotEmpty()) {
            Box(Modifier.fillMaxWidth().background(Red).padding(horizontal = 16.dp, vertical = 8.dp)) {
                HebrewText(vm.ttsError, 18, Color.White)
            }
        }
        if (voiceOpen) {
            BackBar("הגדרות קול") { voiceOpen = false }
            Box(modifier = Modifier.weight(1f).fillMaxWidth()) { VoiceScreen(vm) }
        } else if (trainingOpen) {
            BackBar("אימון") { trainingOpen = false }
            Box(modifier = Modifier.weight(1f).fillMaxWidth()) { TrainingScreen(training, vm) }
        } else {
            Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                when (tab) {
                    0 -> PttScreen(vm)
                    else -> PresetsScreen(vm)
                }
                // AbsoluteAlignment: the button stays on the physical left, also in the RTL layout.
                VoiceSettingsButton(Modifier.align(AbsoluteAlignment.TopLeft).padding(4.dp)) { voiceOpen = true }
            }
            // The training screen and the push-to-talk share the microphone. Thus the button does
            // not work while the push-to-talk records.
            BigButton(
                label = "אימון", enabled = !vm.micBusy, color = SurfaceLiquid,
                modifier = Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 8.dp),
            ) { trainingOpen = true }
            Row(modifier = Modifier.fillMaxWidth().height(72.dp)) {
                TabButton("דיבור", tab == 0, Modifier.weight(1f)) { tab = 0 }
                TabButton("משפטים", tab == 1, Modifier.weight(1f)) { tab = 1 }
            }
        }
    }
}

/** The small round button that opens the voice settings. The touch target is 48 dp. */
@Composable
private fun VoiceSettingsButton(modifier: Modifier, onClick: () -> Unit) {
    val source = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .size(48.dp)
            .clip(CircleShape)
            .background(Surface)
            .liquidPress(SurfaceLiquid, CircleShape, source)
            .clickable(interactionSource = source, indication = null, role = Role.Button, onClick = onClick)
            .semantics { contentDescription = "הגדרות קול" },
        contentAlignment = Alignment.Center,
    ) {
        Icon(Icons.Filled.Settings, contentDescription = null, tint = Color.White, modifier = Modifier.size(26.dp))
    }
}

/** The bar at the top of the voice settings: the back control ("חזרה") and the title. */
@Composable
private fun BackBar(title: String, onBack: () -> Unit) {
    val source = remember { MutableInteractionSource() }
    val shape = RoundedCornerShape(12.dp)
    Row(
        modifier = Modifier.fillMaxWidth().height(64.dp).background(Surface).padding(horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Row(
            modifier = Modifier
                .height(52.dp)
                .clip(shape)
                .liquidPress(SurfaceLiquid, shape, source)
                .clickable(interactionSource = source, indication = null, role = Role.Button, onClick = onBack)
                .padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            // The auto-mirrored arrow points to the right in the RTL layout.
            Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = null, tint = Color.White, modifier = Modifier.size(28.dp))
            Spacer(Modifier.width(8.dp))
            Text("חזרה", color = Color.White, fontSize = 22.sp, fontWeight = FontWeight.Bold)
        }
        Text(
            title,
            modifier = Modifier.weight(1f).padding(end = 8.dp),
            color = StatusColor,
            fontSize = 20.sp,
            textAlign = TextAlign.End,
        )
    }
}

@Composable
private fun TabButton(label: String, selected: Boolean, modifier: Modifier, onClick: () -> Unit) {
    val source = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .fillMaxSize()
            .background(if (selected) Blue else Surface)
            .liquidPress(if (selected) Blue else SurfaceLiquid, RectangleShape, source)
            .clickable(interactionSource = source, indication = null, role = Role.Tab, onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(label, color = Color.White, fontSize = 24.sp, fontWeight = if (selected) FontWeight.Bold else FontWeight.Normal)
    }
}

@Composable
fun PttScreen(vm: PttViewModel) {
    val context = LocalContext.current
    val view = LocalView.current
    var hasMic by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) ==
                PackageManager.PERMISSION_GRANTED,
        )
    }
    val askMic = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { hasMic = it }
    LaunchedEffect(Unit) { if (!hasMic) askMic.launch(Manifest.permission.RECORD_AUDIO) }

    Column(
        modifier = Modifier.fillMaxSize().padding(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        // The side padding keeps the status line away from the voice settings button.
        // The minimum height of two lines keeps the circles at one position when the status changes.
        Box(Modifier.padding(horizontal = 40.dp).heightIn(min = 68.dp), contentAlignment = Alignment.Center) {
            StatusText(vm, hasMic)
        }
        if (vm.speakerState == Speaker.State.MISSING_HEBREW || vm.speakerState == Speaker.State.FAILED) {
            MissingVoice()
        }

        BoxWithConstraints(modifier = Modifier.weight(1f).fillMaxWidth()) {
            // The text area below the circles has a fixed height. Thus the circles do not move when
            // the length of the text changes. A long text scrolls in its area.
            val textArea = 150.dp
            val slot = (maxHeight - textArea).coerceAtLeast(0.dp)
            // The three circles must fit in the free width and height. 240 dp is the largest size.
            val big = minOf(240.dp, maxWidth / TalkLayout.WIDTH_RATIO, slot / TalkLayout.HEIGHT_RATIO)
            Box(Modifier.fillMaxWidth().height(slot), contentAlignment = Alignment.Center) {
                TalkButtons(
                    big = big,
                    talkEnabled = vm.phase == PttViewModel.Phase.READY || vm.phase == PttViewModel.Phase.RECORDING,
                    active = vm.phase == PttViewModel.Phase.RECORDING,
                    correction = vm.correctionMode,
                    canRepeat = vm.canRepeat,
                    canCorrect = vm.canCorrect || vm.correctionMode,
                    onPress = {
                        if (!hasMic) {
                            askMic.launch(Manifest.permission.RECORD_AUDIO)
                        } else if (vm.onPress()) {
                            view.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
                        }
                    },
                    onRelease = { if (vm.onRelease()) view.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY) },
                    onRepeat = { vm.repeat() },
                    onCorrect = { vm.toggleCorrection() },
                )
            }
            Column(
                modifier = Modifier.align(Alignment.BottomCenter).fillMaxWidth().height(textArea)
                    .verticalScroll(rememberScrollState()),
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Spacer(Modifier.height(8.dp))
                val shown = if (vm.phase == PttViewModel.Phase.RECORDING && !vm.correctionMode) vm.partial else vm.shownText
                HebrewText(shown, 28, if (vm.phase == PttViewModel.Phase.RECORDING && !vm.correctionMode) Grey else Color.White)
                if (vm.phase == PttViewModel.Phase.RECORDING && vm.correctionMode && vm.partial.isNotEmpty()) {
                    HebrewText(vm.partial, 20, Grey)
                }
                // The LLM changed the text: show the raw transcript small below it.
                if (vm.phase != PttViewModel.Phase.RECORDING && vm.corrected.isNotEmpty()) {
                    HebrewText("תמלול: ${vm.text}", 16, Grey)
                }
                Spacer(Modifier.height(4.dp))
                if (vm.timing.isNotEmpty()) HebrewText(vm.timing, 14, Grey)
                if (vm.llmState == PttViewModel.LlmState.NO_FILE && vm.phase == PttViewModel.Phase.READY) HebrewText("תיקון LLM: אין קובץ מודל", 12, Grey)
                Spacer(Modifier.height(8.dp))
            }
        }
    }
}

@Composable
private fun MissingVoice() {
    val context = LocalContext.current
    HebrewText("הקול העברי של המערכת חסר. התקינו את הקול העברי (he-IL) של Google: הגדרות ← מערכת ← שפות ← פלט טקסט לדיבור.", 16, Color(0xFFFFB74D))
    BigButton(label = "התקנת קול", enabled = true, color = Blue, modifier = Modifier, onClick = {
        context.startActivity(
            Intent(TextToSpeech.Engine.ACTION_INSTALL_TTS_DATA).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        )
    })
}

@Composable
private fun StatusText(vm: PttViewModel, hasMic: Boolean) {
    val msg = when {
        !hasMic -> "אין הרשאה למיקרופון. אשרו את ההרשאה בהגדרות של האפליקציה."
        vm.phase == PttViewModel.Phase.NO_MODEL ->
            "קובץ המודל חסר. העבירו אותו מהמחשב:\nandroid/deploy.sh\n\n" +
                vm.modelPaths.joinToString("\n") { it.absolutePath }
        vm.phase == PttViewModel.Phase.LOAD_FAILED -> "טעינת המודל נכשלה: ${vm.modelPaths.first().absolutePath}"
        vm.phase == PttViewModel.Phase.LOADING -> "טוען את המודל…"
        vm.phase == PttViewModel.Phase.RECORDING && vm.correctionMode -> "מקליט את התיקון…"
        vm.phase == PttViewModel.Phase.RECORDING -> "מקליט…"
        vm.phase == PttViewModel.Phase.TRANSCRIBING -> "מתמלל…"
        vm.phase == PttViewModel.Phase.COMBINING -> "משלב את שתי ההקלטות…"
        vm.correcting -> "מתקן…"
        vm.correctionMode && vm.notice.isNotEmpty() -> vm.notice + "\nהחזיקו את הכפתור ואמרו את המשפט שוב"
        vm.correctionMode -> "מצב תיקון: החזיקו את הכפתור ואמרו את המשפט שוב"
        vm.notice.isNotEmpty() -> vm.notice
        else -> "החזיקו את הכפתור ודברו"
    }
    HebrewText(msg, 18, if (vm.correctionMode) Amber else StatusColor)
}

@Composable
internal fun HebrewText(text: String, size: Int, color: Color) {
    Text(
        text = text,
        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
        color = color,
        fontSize = size.sp,
        textAlign = TextAlign.Center,
        style = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.ContentOrRtl),
    )
}

@Composable
internal fun BigButton(
    label: String, enabled: Boolean, color: Color, modifier: Modifier,
    textColor: Color = Color.White, onClick: () -> Unit,
) {
    // A Box and not a Material Button: the liquid press animation replaces the ripple.
    val shape = RoundedCornerShape(16.dp)
    val source = remember { MutableInteractionSource() }
    Box(
        modifier = modifier
            .height(72.dp)
            .defaultMinSize(minWidth = 72.dp)
            .clip(shape)
            .background(if (enabled) color else Disabled)
            .liquidPress(color, shape, source)
            .clickable(
                interactionSource = source, indication = null, enabled = enabled,
                role = Role.Button, onClick = onClick,
            )
            .padding(horizontal = 24.dp),
        contentAlignment = Alignment.Center,
    ) {
        Text(label, color = if (enabled) textColor else Grey, fontSize = 24.sp, fontWeight = FontWeight.Bold)
    }
}

/**
 * The big "דברו" circle with the two small circles "חזרה" (physical right) and "תיקון" (physical
 * left). See [TalkLayout] for the geometry. The big circle is drawn last, so it is on top.
 *
 * One gesture handler on the box gets all the touches and selects the circle with [TalkLayout.hit].
 * A touch in the overlap thus goes to "דברו". The circles have no own handlers: the hit area of a
 * Compose node is its rectangle, not its circle.
 */
@Composable
private fun TalkButtons(
    big: Dp, talkEnabled: Boolean, active: Boolean, correction: Boolean,
    canRepeat: Boolean, canCorrect: Boolean,
    onPress: () -> Unit, onRelease: () -> Unit, onRepeat: () -> Unit, onCorrect: () -> Unit,
) {
    // The gesture code below starts one time. These references give it the newest values.
    val press by rememberUpdatedState(onPress)
    val release by rememberUpdatedState(onRelease)
    val repeat by rememberUpdatedState(onRepeat)
    val correct by rememberUpdatedState(onCorrect)
    val talkOn by rememberUpdatedState(talkEnabled)
    val repeatOn by rememberUpdatedState(canRepeat)
    val correctOn by rememberUpdatedState(canCorrect)
    // The gesture code sends the presses to these sources. The liquid animation reads them.
    val talkSource = remember { MutableInteractionSource() }
    val repeatSource = remember { MutableInteractionSource() }
    val correctSource = remember { MutableInteractionSource() }
    val g = TalkLayout(big.value)

    Box(
        modifier = Modifier
            .size(g.width.dp, g.height.dp)
            .pointerInput(Unit) {
                detectTapGestures(onPress = { position ->
                    val px = TalkLayout(size.width / TalkLayout.WIDTH_RATIO)
                    when (px.hit(position.x, position.y)) {
                        TalkLayout.Target.TALK -> if (talkOn) {
                            val down = PressInteraction.Press(Offset(position.x - px.bigLeft, position.y))
                            talkSource.tryEmit(down)
                            var released = false
                            try {
                                press()
                                released = tryAwaitRelease()
                            } finally {
                                // Also stop the animation if the gesture code stops before the release.
                                talkSource.tryEmit(if (released) PressInteraction.Release(down) else PressInteraction.Cancel(down))
                            }
                            release()
                        }
                        TalkLayout.Target.REPEAT -> if (repeatOn) {
                            tapCircle(repeatSource, Offset(position.x - px.repeatLeft, position.y - px.smallTop)) { repeat() }
                        }
                        TalkLayout.Target.CORRECT -> if (correctOn) {
                            tapCircle(correctSource, Offset(position.x - px.correctLeft, position.y - px.smallTop)) { correct() }
                        }
                        null -> Unit
                    }
                })
            },
        contentAlignment = AbsoluteAlignment.TopLeft,
    ) {
        // The content of a small circle moves away from the big circle, to the outer-lower part.
        // Thus the big circle does not cover the icon and the label.
        val shiftX = (g.small * CONTENT_SHIFT * g.awayX).dp
        val shiftY = (g.small * CONTENT_SHIFT * g.awayY).dp
        SmallCircle(
            label = if (correction) "ביטול\nתיקון" else "תיקון",
            icon = if (correction) Icons.Filled.Close else Icons.Filled.Edit,
            enabled = canCorrect,
            color = Amber,
            textColor = Color.Black,
            source = correctSource,
            diameter = g.small.dp,
            modifier = Modifier.absoluteOffset(g.correctLeft.dp, g.smallTop.dp),
            contentModifier = Modifier.absoluteOffset(-shiftX, shiftY),
            onTap = onCorrect,
        )
        SmallCircle(
            label = "חזרה",
            icon = Icons.Filled.Refresh,
            enabled = canRepeat,
            color = Blue,
            textColor = Color.White,
            source = repeatSource,
            diameter = g.small.dp,
            modifier = Modifier.absoluteOffset(g.repeatLeft.dp, g.smallTop.dp),
            contentModifier = Modifier.absoluteOffset(shiftX, shiftY),
            onTap = onRepeat,
        )
        TalkCircle(
            enabled = talkEnabled, active = active, correction = correction, source = talkSource, diameter = big,
            modifier = Modifier.absoluteOffset(g.bigLeft.dp, 0.dp).size(big),
        )
    }
}

/** The distance that the content of a small circle moves out of the overlap, as a part of the small diameter. */
private const val CONTENT_SHIFT = 0.09f

/** A tap on a small circle: show the liquid while the finger is down, and click on the release. */
private suspend fun PressGestureScope.tapCircle(source: MutableInteractionSource, position: Offset, onClick: () -> Unit) {
    val down = PressInteraction.Press(position)
    source.tryEmit(down)
    var released = false
    try {
        released = tryAwaitRelease()
    } finally {
        source.tryEmit(if (released) PressInteraction.Release(down) else PressInteraction.Cancel(down))
    }
    if (released) onClick()
}

/** The big PTT circle. It draws only. [TalkButtons] gets the touches. */
@Composable
private fun TalkCircle(
    enabled: Boolean, active: Boolean, correction: Boolean, source: MutableInteractionSource,
    diameter: Dp, modifier: Modifier,
) {
    val color = when {
        !enabled -> Disabled
        active -> Red
        correction -> Amber
        else -> Blue
    }
    val density = LocalDensity.current
    Box(
        modifier = modifier
            .shadow(10.dp, CircleShape)
            .clip(CircleShape)
            .background(color)
            .liquidPress(if (correction) Amber else color, CircleShape, source, sustained = true)
            // A ring in the color of the background separates the big circle from the small circles.
            .border(if (correction) 6.dp else 4.dp, if (correction) Color.White else Background, CircleShape),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            if (correction) "תיקון" else "דברו",
            color = if (correction && !active) Color.Black else Color.White,
            // The text size follows the circle size. 240 dp gives 56 sp at the default font scale.
            fontSize = with(density) { (diameter * 0.233f).toSp() },
            fontWeight = FontWeight.Bold,
        )
    }
}

/**
 * A small round button ("חזרה" or "תיקון"): an icon above the label. It draws only.
 * [TalkButtons] gets the touches. [contentModifier] moves the content out of the overlap.
 */
@Composable
private fun SmallCircle(
    label: String, icon: ImageVector, enabled: Boolean, color: Color, textColor: Color,
    source: MutableInteractionSource, diameter: Dp, modifier: Modifier, contentModifier: Modifier,
    onTap: () -> Unit,
) {
    val density = LocalDensity.current
    // Two lines need a smaller text.
    val twoLines = label.contains('\n')
    val textSize = with(density) { (diameter * if (twoLines) 0.15f else 0.17f).toSp() }
    val contentColor = if (enabled) textColor else Grey
    Box(
        modifier = modifier
            .size(diameter)
            .clip(CircleShape)
            .background(if (enabled) color else Disabled)
            .liquidPress(color, CircleShape, source)
            .semantics(mergeDescendants = true) {
                role = Role.Button
                onClick(label = label.replace('\n', ' ')) { onTap(); true }
                if (!enabled) disabled()
            },
        contentAlignment = Alignment.Center,
    ) {
        Column(modifier = contentModifier, horizontalAlignment = Alignment.CenterHorizontally) {
            Icon(icon, contentDescription = null, tint = contentColor, modifier = Modifier.size(diameter * 0.24f))
            Text(
                label,
                color = contentColor,
                fontSize = textSize,
                lineHeight = textSize * 1.1f,
                fontWeight = FontWeight.Bold,
                textAlign = TextAlign.Center,
                maxLines = 2,
            )
        }
    }
}

/**
 * The preset sentences as a tree of words (see [SentenceTree]). A tap on a word shows the next
 * words. If no branch is below the word, the screen shows the full sentence. A tap on the sentence
 * speaks it, and a long press asks to delete it. The "לא" button goes back one level.
 * The form to add a sentence is at the bottom.
 */
@OptIn(ExperimentalFoundationApi::class)
@Composable
fun PresetsScreen(vm: PttViewModel) {
    var input by rememberSaveable { mutableStateOf("") }
    var toDelete by remember { mutableStateOf<Int?>(null) }
    // The keys from the root of the tree to the level that the screen shows.
    var path by rememberSaveable(stateSaver = listSaver<List<String>, String>({ it }, { it })) {
        mutableStateOf(emptyList())
    }
    val textStyle = TextStyle(fontSize = 22.sp, textDirection = TextDirection.ContentOrRtl, color = Color.White)
    val rtlStyle = MaterialTheme.typography.bodyLarge.copy(textDirection = TextDirection.ContentOrRtl)

    // Make the tree again after each change of the sentences.
    val tree = remember(vm.presets) { SentenceTree(vm.presets) }
    val view = tree.view(path) ?: tree.view(emptyList())!!
    val sentenceSource = remember { MutableInteractionSource() }
    // If the path is not in the new tree, go back to the root.
    LaunchedEffect(tree, path) { if (tree.view(path) == null) path = emptyList() }

    fun add() {
        if (vm.addPreset(input)) input = ""
    }

    // The top padding keeps the content below the voice settings button.
    Column(modifier = Modifier.fillMaxSize().padding(start = 16.dp, end = 16.dp, bottom = 16.dp, top = 60.dp).imePadding()) {
        if (vm.speakerState == Speaker.State.MISSING_HEBREW || vm.speakerState == Speaker.State.FAILED) {
            MissingVoice()
        }
        Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
            when (view) {
                is SentenceTree.Sentence -> Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .clip(RoundedCornerShape(16.dp))
                        .background(Surface)
                        .liquidPress(SurfaceLiquid, RoundedCornerShape(16.dp), sentenceSource)
                        .combinedClickable(
                            interactionSource = sentenceSource,
                            indication = null,
                            // Speak the sentence and go back to the root at once, so that the
                            // user can start the next sentence while the speech plays.
                            onClick = {
                                vm.speakPreset(view.text)
                                path = emptyList()
                            },
                            onLongClick = {
                                val i = vm.presets.indexOfFirst { it.trim() == view.text }
                                if (i >= 0) toDelete = i
                            },
                        )
                        .padding(24.dp),
                    contentAlignment = Alignment.Center,
                ) {
                    Text(
                        view.text,
                        color = Color.White,
                        fontSize = 40.sp,
                        fontWeight = FontWeight.Bold,
                        textAlign = TextAlign.Center,
                        lineHeight = 52.sp,
                        style = rtlStyle,
                    )
                }
                is SentenceTree.Choices -> Column {
                    if (vm.presets.isEmpty()) {
                        HebrewText("אין משפטים עדיין. כתבו משפט למטה ולחצו על \"+\".", 20, StatusColor)
                    }
                    if (view.words.isNotEmpty()) {
                        // The words that the user selected.
                        HebrewText(view.words.joinToString(" ") + " …", 28, StatusColor)
                        Spacer(Modifier.height(8.dp))
                    }
                    LazyColumn(verticalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxSize()) {
                        items(view.options, key = { it.key }) { option ->
                            // A sentence that stops here has a different color and a check mark.
                            val ends = option is SentenceTree.Ends
                            val color = if (ends) Blue else Surface
                            val source = remember { MutableInteractionSource() }
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .heightIn(min = 88.dp)
                                    .clip(RoundedCornerShape(16.dp))
                                    .background(color)
                                    .liquidPress(if (ends) Blue else SurfaceLiquid, RoundedCornerShape(16.dp), source)
                                    .clickable(interactionSource = source, indication = null) {
                                        when (option) {
                                            // A sentence with "✓": speak it and go back to the root.
                                            is SentenceTree.Ends -> {
                                                vm.speakPreset(option.text)
                                                path = emptyList()
                                            }
                                            is SentenceTree.Word -> path = path + option.key
                                        }
                                    }
                                    .padding(horizontal = 16.dp, vertical = 12.dp),
                                contentAlignment = Alignment.Center,
                            ) {
                                Text(
                                    when (option) {
                                        is SentenceTree.Ends -> option.text + " ✓"
                                        is SentenceTree.Word -> option.label
                                    },
                                    color = Color.White,
                                    fontSize = 30.sp,
                                    fontWeight = if (ends) FontWeight.Bold else FontWeight.Normal,
                                    textAlign = TextAlign.Center,
                                    style = rtlStyle,
                                )
                            }
                        }
                    }
                }
            }
        }
        if (path.isNotEmpty()) {
            Spacer(Modifier.height(12.dp))
            BigButton(
                label = "לא",
                enabled = true,
                color = Red,
                modifier = Modifier.fillMaxWidth(),
                onClick = { path = path.dropLast(1) },
            )
        }
        Spacer(Modifier.height(12.dp))
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            OutlinedTextField(
                value = input,
                onValueChange = { input = it.replace('\n', ' ') },
                modifier = Modifier.weight(1f),
                textStyle = textStyle,
                placeholder = { Text("כתבו משפט", fontSize = 20.sp) },
                singleLine = true,
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done),
                keyboardActions = KeyboardActions(onDone = { add() }),
            )
            BigButton(
                label = "+",
                enabled = input.isNotBlank(),
                color = Blue,
                modifier = Modifier,
                onClick = { add() },
            )
        }
    }

    val index = toDelete
    if (index != null && index in vm.presets.indices) {
        AlertDialog(
            onDismissRequest = { toDelete = null },
            title = { Text("למחוק את המשפט?", fontSize = 22.sp) },
            text = { Text(vm.presets[index], fontSize = 20.sp) },
            confirmButton = {
                TextButton(onClick = {
                    vm.removePreset(index)
                    toDelete = null
                }) { Text("מחיקה", fontSize = 20.sp, color = Red) }
            },
            dismissButton = {
                TextButton(onClick = { toDelete = null }) { Text("ביטול", fontSize = 20.sp) }
            },
        )
    }
}
