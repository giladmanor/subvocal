package ai.subvocal.app

import kotlin.math.sqrt

/**
 * The geometry of the three circles on the main screen: the big "דברו" circle at the top in the
 * middle, "חזרה" on the physical right, and "תיקון" on the physical left.
 *
 * The diameter of a small circle is [SMALL_RATIO] of the big diameter. The centers of the small
 * circles are at the height of the lowest point of the big circle. The two small circles are
 * symmetric about the vertical center line of the big circle. Each small circle goes into the big
 * circle by [OVERLAP] of its diameter, along the line between the two centers. All values have the
 * unit of [big] (dp or px). The origin is the top-left corner of the box. The box is [width] wide
 * and [height] high.
 */
class TalkLayout(val big: Float) {
    enum class Target { TALK, REPEAT, CORRECT }

    val small = big * SMALL_RATIO
    /** The overlap of a small circle and the big circle, along the line between the centers. */
    val overlap = small * OVERLAP
    val width = big * WIDTH_RATIO
    val height = big * HEIGHT_RATIO
    val bigLeft = (width - big) / 2

    /** The center of the big circle. */
    val bigX = width / 2
    val bigY = big / 2

    /** The horizontal distance from the big center to each small center. */
    val side = big * SIDE_RATIO

    /** The centers of the small circles. "חזרה" is on the right, "תיקון" is on the left. */
    val smallY = big
    val repeatX = bigX + side
    val correctX = bigX - side
    val smallTop = smallY - small / 2
    val repeatLeft = repeatX - small / 2
    val correctLeft = correctX - small / 2

    /**
     * The unit vector from the big center to the center of "חזרה". The vector to "תיקון" is the
     * same with the opposite x.
     */
    val awayX = side / (big * DISTANCE_RATIO)
    val awayY = (smallY - bigY) / (big * DISTANCE_RATIO)

    /**
     * The circle that gets a touch at ([x], [y]), or null. The big circle is on top. Thus a touch
     * in the overlap goes to "דברו".
     */
    fun hit(x: Float, y: Float): Target? = when {
        inside(x, y, bigX, bigY, big / 2) -> Target.TALK
        inside(x, y, repeatX, smallY, small / 2) -> Target.REPEAT
        inside(x, y, correctX, smallY, small / 2) -> Target.CORRECT
        else -> null
    }

    private fun inside(x: Float, y: Float, cx: Float, cy: Float, r: Float): Boolean {
        val dx = x - cx
        val dy = y - cy
        return dx * dx + dy * dy <= r * r
    }

    companion object {
        /** The small diameter divided by the big diameter. */
        const val SMALL_RATIO = 0.75f
        /** The part of the small diameter that is inside the big circle, along the line between the centers. */
        const val OVERLAP = 0.18f
        /** The distance from the big center down to the small centers, as a part of the big diameter. */
        const val DROP = 0.5f
        /** The distance between the big center and a small center, divided by the big diameter. */
        val DISTANCE_RATIO = 0.5f + SMALL_RATIO / 2 - SMALL_RATIO * OVERLAP
        /** The horizontal distance between the big center and a small center, divided by the big diameter. */
        val SIDE_RATIO = sqrt(DISTANCE_RATIO * DISTANCE_RATIO - DROP * DROP)
        /** The width of the box divided by the big diameter. */
        val WIDTH_RATIO = 2 * SIDE_RATIO + SMALL_RATIO
        /** The height of the box divided by the big diameter. */
        val HEIGHT_RATIO = 0.5f + DROP + SMALL_RATIO / 2
    }
}
