package ai.subvocal.app

import android.graphics.Paint
import android.graphics.RuntimeShader
import android.os.Build
import android.provider.Settings
import androidx.annotation.RequiresApi
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.CubicBezierEasing
import androidx.compose.animation.core.LinearOutSlowInEasing
import androidx.compose.animation.core.tween
import androidx.compose.foundation.interaction.InteractionSource
import androidx.compose.foundation.interaction.PressInteraction
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Outline
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.Shape
import androidx.compose.ui.graphics.drawscope.ContentDrawScope
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.node.CompositionLocalConsumerModifierNode
import androidx.compose.ui.node.DrawModifierNode
import androidx.compose.ui.node.ModifierNodeElement
import androidx.compose.ui.node.currentValueOf
import androidx.compose.ui.node.invalidateDraw
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * The press animation "liquid color diffusion".
 *
 * When the user presses the element, a blob of a lighter tint of [color] grows from the touch
 * point. The edge of the blob moves like a liquid. The blob stays inside [shape]. On release,
 * the blob settles and fades out. The modifier reads the presses from [interactionSource].
 * Use `indication = null` on the clickable, so that the Material ripple does not also show.
 *
 * Put the modifier after the background and before the content. Then the liquid is on the
 * background and below the text.
 *
 * @param sustained true for a button that the user holds for a long time (the PTT circle).
 *   The blob grows more slowly, and the liquid flows for all of the hold.
 */
fun Modifier.liquidPress(
    color: Color,
    shape: Shape,
    interactionSource: InteractionSource,
    sustained: Boolean = false,
): Modifier = this then LiquidPressElement(color, shape, interactionSource, sustained)

private data class LiquidPressElement(
    val color: Color,
    val shape: Shape,
    val interactionSource: InteractionSource,
    val sustained: Boolean,
) : ModifierNodeElement<LiquidPressNode>() {
    override fun create() = LiquidPressNode(color, shape, interactionSource, sustained)
    override fun update(node: LiquidPressNode) = node.update(color, shape, interactionSource, sustained)
}

/**
 * The AGSL shader of the liquid (Android 13 and later). Value noise with 3 octaves (fbm) moves
 * the edge of the blob. A fourth noise sample moves the color inside the blob. The output is
 * premultiplied.
 */
private const val LIQUID_AGSL = """
uniform float2 uCenter;
uniform float uRadius;
uniform float uAmp;
uniform float uFeather;
uniform float uTime;
uniform float uScale;
uniform float3 uTint;
uniform float3 uGlow;
uniform float uAlpha;

float hash(float2 p) {
    p = fract(p * float2(127.1, 311.7));
    p += dot(p, p + 19.19);
    return fract(p.x * p.y);
}

float noise(float2 p) {
    float2 i = floor(p);
    float2 f = fract(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = hash(i);
    float b = hash(i + float2(1.0, 0.0));
    float c = hash(i + float2(0.0, 1.0));
    float d = hash(i + float2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbm(float2 p) {
    float v = 0.5 * noise(p);
    p = p * 2.02 + float2(5.3, 1.7);
    v += 0.25 * noise(p);
    p = p * 2.03 + float2(2.1, 7.9);
    v += 0.125 * noise(p);
    return v / 0.875;
}

float4 main(float2 xy) {
    float2 d = xy - uCenter;
    float dist = length(d);
    float2 dir = d / max(dist, 1.0);
    float2 p = xy * uScale;
    float t = uTime;
    // The lobes of the edge: noise on a circle around the touch point, plus noise in space.
    float lobe = fbm(dir * 1.6 + float2(t * 0.35, -t * 0.27));
    float ripple = noise(p + float2(-t * 0.30, t * 0.22));
    float r = uRadius + (lobe - 0.5) * 2.0 * uAmp + (ripple - 0.5) * 0.7 * uAmp;
    float m = 1.0 - smoothstep(r - uFeather, r, dist);
    if (m <= 0.0) {
        return float4(0.0);
    }
    // The slow flow inside the liquid: noise with a warped domain, as ink in water.
    float drift = noise(p * 1.1 + float2(4.7, -t * 0.25));
    float swirl = noise(p * 0.9 + float2(ripple, drift) * 1.4 + float2(t * 0.10, -t * 0.08));
    float core = 1.0 - smoothstep(0.0, max(r, 1.0), dist);
    float rim = smoothstep(r - uFeather * 3.0, r - uFeather * 0.6, dist) * m;
    float g = clamp(0.35 * core + 0.75 * swirl * swirl + 0.5 * rim, 0.0, 1.0);
    float3 col = mix(uTint, uGlow, g);
    float a = m * uAlpha * (0.28 + 0.17 * core + 0.35 * swirl + 0.15 * rim);
    return float4(col * a, a);
}
"""

private class LiquidPressNode(
    private var color: Color,
    private var shape: Shape,
    private var source: InteractionSource,
    private var sustained: Boolean,
) : Modifier.Node(), DrawModifierNode, CompositionLocalConsumerModifierNode {

    // 0 = no liquid, 1 = the liquid fills the shape.
    private val progress = Animatable(0f)
    // The opacity of the liquid. 0 = the effect is off.
    private val alpha = Animatable(0f)
    // The time of the noise in seconds. It changes only while the liquid is visible.
    private var time by mutableFloatStateOf(0f)

    private var center = Offset.Unspecified
    private var pressed = false
    private var pressNanos = 0L
    // The color at the release. The button can change its color after the release.
    private var releaseColor: Color? = null
    // True if the system animations are off. Then the effect is a static color.
    private var reduced = false

    private var collectJob: Job? = null
    private var clockJob: Job? = null

    private var shader: Any? = null // RuntimeShader on API 33 and later.
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val blob = Path()

    private var clip: Path? = null
    private var clipSize = Size.Unspecified
    private var clipDirection: LayoutDirection? = null
    private var clipShape: Shape? = null

    override fun onAttach() {
        // A list can attach the node again. Remove the liquid of an old press.
        if (alpha.value > 0f) coroutineScope.launch { alpha.snapTo(0f) }
        collect()
    }

    override fun onDetach() {
        collectJob = null
        clockJob = null
        pressed = false
        center = Offset.Unspecified
    }

    fun update(color: Color, shape: Shape, source: InteractionSource, sustained: Boolean) {
        this.color = color
        this.shape = shape
        this.sustained = sustained
        if (source != this.source) {
            this.source = source
            collectJob?.cancel()
            if (isAttached) collect()
        }
        invalidateDraw()
    }

    private fun collect() {
        collectJob = coroutineScope.launch {
            val presses = mutableListOf<PressInteraction.Press>()
            source.interactions.collect { interaction ->
                when (interaction) {
                    is PressInteraction.Press -> {
                        presses += interaction
                        onPress(interaction.pressPosition)
                    }
                    is PressInteraction.Release -> {
                        presses -= interaction.press
                        if (presses.isEmpty()) onRelease()
                    }
                    is PressInteraction.Cancel -> {
                        presses -= interaction.press
                        if (presses.isEmpty()) onRelease()
                    }
                }
            }
        }
    }

    private fun onPress(position: Offset) {
        pressed = true
        pressNanos = System.nanoTime()
        releaseColor = null
        center = position
        reduced = animationsOff()
        coroutineScope.launch {
            alpha.snapTo(1f)
            if (reduced) {
                progress.snapTo(1f)
            } else {
                progress.snapTo(0f)
                progress.animateTo(
                    1f,
                    if (sustained) tween(1700, easing = HOLD_EASING) else tween(520, easing = TAP_EASING),
                )
            }
        }
        startClock()
    }

    private fun onRelease() {
        if (!pressed) return
        pressed = false
        releaseColor = color
        if (reduced) {
            coroutineScope.launch { alpha.snapTo(0f) }
            return
        }
        val fade = if (sustained) 550 else 450
        // A quick tap gets a short delay, so that the user can see the liquid.
        val heldMs = (System.nanoTime() - pressNanos) / 1_000_000
        val delay = if (heldMs < 120) 120 else 0
        // The liquid settles: it spreads to the full shape while it fades.
        coroutineScope.launch { progress.animateTo(1f, tween(fade + delay, easing = LinearOutSlowInEasing)) }
        coroutineScope.launch { alpha.animateTo(0f, tween(fade, delayMillis = delay, easing = LinearOutSlowInEasing)) }
    }

    /** Move the noise time one step for each frame. Stop when the liquid is not visible. */
    private fun startClock() {
        if (reduced || clockJob?.isActive == true) return
        clockJob = coroutineScope.launch {
            var last = -1L
            while (pressed || alpha.value > 0f) {
                withFrameNanos { now ->
                    if (last >= 0) time += (now - last) / 1e9f
                    last = now
                }
            }
        }
    }

    private fun animationsOff(): Boolean {
        val context = currentValueOf(LocalContext)
        val scale = Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        return scale == 0f
    }

    override fun ContentDrawScope.draw() {
        val a = alpha.value
        if (a > 0f && center.isSpecified) {
            val base = releaseColor ?: color
            val tint = lerp(base, Color.White, 0.3f)
            val glow = lerp(base, Color.White, 0.7f)
            clipPath(clipPath()) {
                if (reduced) {
                    drawRect(tint, alpha = 0.45f * a)
                } else if (Build.VERSION.SDK_INT >= 33) {
                    drawShader(tint, glow, a)
                } else {
                    drawWobble(tint, glow, a)
                }
            }
        }
        drawContent()
    }

    private fun DrawScope.clipPath(): Path {
        val cached = clip
        if (cached != null && clipSize == size && clipDirection == layoutDirection && clipShape == shape) return cached
        val path = Path()
        when (val outline = shape.createOutline(size, layoutDirection, this)) {
            is Outline.Rectangle -> path.addRect(outline.rect)
            is Outline.Rounded -> path.addRoundRect(outline.roundRect)
            is Outline.Generic -> path.addPath(outline.path)
        }
        clip = path
        clipSize = size
        clipDirection = layoutDirection
        clipShape = shape
        return path
    }

    /** The radius from the touch point to the far corner of the element. */
    private fun DrawScope.farRadius(): Float = max(
        max(hypot(center.x, center.y), hypot(size.width - center.x, center.y)),
        max(hypot(center.x, size.height - center.y), hypot(size.width - center.x, size.height - center.y)),
    )

    @RequiresApi(33)
    private fun DrawScope.drawShader(tint: Color, glow: Color, a: Float) {
        val s = (shader as RuntimeShader?) ?: RuntimeShader(LIQUID_AGSL).also { shader = it }
        val far = farRadius()
        val amp = min(far * 0.22f, 32.dp.toPx())
        val feather = 6.dp.toPx()
        // At progress 1, the smallest lobe is out of the shape. Thus the liquid fills the shape.
        val radius = (0.06f + 0.94f * progress.value) * (far + amp * 1.4f + feather)
        s.setFloatUniform("uCenter", center.x, center.y)
        s.setFloatUniform("uRadius", radius)
        s.setFloatUniform("uAmp", amp)
        s.setFloatUniform("uFeather", feather)
        s.setFloatUniform("uTime", time)
        s.setFloatUniform("uScale", 1f / 56.dp.toPx())
        s.setFloatUniform("uTint", tint.red, tint.green, tint.blue)
        s.setFloatUniform("uGlow", glow.red, glow.green, glow.blue)
        s.setFloatUniform("uAlpha", a)
        paint.shader = s
        drawIntoCanvas { it.nativeCanvas.drawRect(0f, 0f, size.width, size.height, paint) }
    }

    /** The fallback for API 29 to 32: a gradient blob with an edge of sine waves. */
    private fun DrawScope.drawWobble(tint: Color, glow: Color, a: Float) {
        val far = farRadius()
        val radius = (0.06f + 0.94f * progress.value) * far * 1.2f
        val t = time
        blob.reset()
        val steps = 48
        for (i in 0..steps) {
            val th = (2 * PI * i / steps).toFloat()
            val k = 1f + 0.06f * sin(3 * th + 1.3f * t) + 0.04f * sin(5 * th - 1.9f * t + 1f) +
                0.025f * sin(8 * th + 2.7f * t + 2f)
            val x = center.x + radius * k * cos(th)
            val y = center.y + radius * k * sin(th)
            if (i == 0) blob.moveTo(x, y) else blob.lineTo(x, y)
        }
        blob.close()
        drawPath(
            blob,
            Brush.radialGradient(
                0f to glow.copy(alpha = 0.75f),
                0.7f to tint.copy(alpha = 0.6f),
                1f to tint.copy(alpha = 0.5f),
                center = center,
                radius = max(radius, 1f),
            ),
            alpha = a,
        )
    }

    private companion object {
        // A fast start, so that a short press also shows the liquid.
        val TAP_EASING = CubicBezierEasing(0.2f, 0.6f, 0.3f, 1f)
        val HOLD_EASING = CubicBezierEasing(0.2f, 0.55f, 0.35f, 1f)
    }
}
