package ai.subvocal.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.hypot

class TalkLayoutTest {
    private val g = TalkLayout(200f)

    @Test
    fun sizes() {
        assertEquals(150f, g.small, 0.001f)
        assertEquals(27f, g.overlap, 0.001f)
        // The small centers are at the lowest point of the big circle.
        assertEquals(g.bigY + g.big / 2, g.smallY, 0.001f)
        assertEquals(200f * 1.375f, g.height, 0.001f)
        assertEquals(2 * g.side + g.small, g.width, 0.001f)
        // The two small circles are symmetric about the center line of the big circle.
        assertEquals(g.bigX - g.correctX, g.repeatX - g.bigX, 0.001f)
        assertTrue(g.repeatX > g.bigX)
    }

    @Test
    fun theOverlapIs18PercentOfTheSmallDiameter() {
        val d = hypot(g.repeatX - g.bigX, g.smallY - g.bigY)
        assertEquals(0.18f * g.small, g.big / 2 + g.small / 2 - d, 0.01f)
    }

    @Test
    fun theSmallCirclesDoNotTouch() {
        val gap = (g.repeatX - g.correctX) - g.small
        assertTrue("gap $gap", gap > 0.1f * g.small)
    }

    @Test
    fun allCirclesAreInsideTheBox() {
        assertEquals(0f, g.correctLeft, 0.001f)
        assertEquals(g.width, g.repeatLeft + g.small, 0.001f)
        assertEquals(g.height, g.smallTop + g.small, 0.001f)
        assertTrue(g.bigLeft > 0f && g.bigLeft + g.big < g.width)
    }

    @Test
    fun theBoxFitsOnTheA53() {
        // About 380 dp of free width: the big circle is about 206 dp.
        val big = minOf(240f, 380f / TalkLayout.WIDTH_RATIO)
        assertEquals(206f, big, 1f)
        val a53 = TalkLayout(big)
        assertTrue(a53.width <= 380.01f)
    }

    @Test
    fun theBigCircleIsOnTopInTheOverlap() {
        // A point on the line between the centers, inside the two circles.
        val d = hypot(g.repeatX - g.bigX, g.smallY - g.bigY)
        val t = (g.big / 2 - g.overlap / 2) / d
        assertEquals(TalkLayout.Target.TALK, g.hit(g.bigX + t * (g.repeatX - g.bigX), g.bigY + t * (g.smallY - g.bigY)))
        assertEquals(TalkLayout.Target.TALK, g.hit(g.bigX - t * (g.repeatX - g.bigX), g.bigY + t * (g.smallY - g.bigY)))
    }

    @Test
    fun theSmallCircles() {
        assertEquals(TalkLayout.Target.REPEAT, g.hit(g.repeatX, g.smallY))
        assertEquals(TalkLayout.Target.CORRECT, g.hit(g.correctX, g.smallY))
        assertEquals(TalkLayout.Target.REPEAT, g.hit(g.width - 5f, g.smallY))
        assertEquals(TalkLayout.Target.CORRECT, g.hit(5f, g.smallY))
        assertEquals(TalkLayout.Target.TALK, g.hit(g.bigX, g.bigY))
        assertEquals(TalkLayout.Target.TALK, g.hit(g.bigX, g.big - 2f))
    }

    @Test
    fun theCornersAndTheGapHitNothing() {
        assertNull(g.hit(1f, 1f))
        assertNull(g.hit(g.width - 1f, 1f))
        assertNull(g.hit(1f, g.height - 1f))
        assertNull(g.hit(g.width - 1f, g.height - 1f))
        // Below the big circle, between the two small circles.
        assertNull(g.hit(g.bigX, g.height - 5f))
    }
}
