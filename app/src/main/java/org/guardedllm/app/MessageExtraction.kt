package org.guardedllm.app

/**
 * Plain snapshot of one accessibility node. The service converts Android's AccessibilityNodeInfo
 * into this form so the extraction rules can be unit-tested on the JVM, without a phone.
 */
data class UiNode(
    val resourceId: String? = null,   // short, lower-case id after the last '/', e.g. "message_content"
    val text: String? = null,
    val hint: String? = null,
    val editable: Boolean = false,
    val sensitive: Boolean = false,   // password field or password-like input type
    val visible: Boolean = true,
    val left: Int = 0,
    val right: Int = 0,
    val children: List<UiNode> = emptyList(),
)

enum class Direction { SENT, RECEIVED, UNKNOWN }

data class CapturedMessage(val text: String, val direction: Direction)

data class Extraction(val isChatScreen: Boolean, val messages: List<CapturedMessage>)

object MessageExtraction {
    /** Ids that carry message text directly (older Instagram versions, per the original prototype). */
    private val messageTextIds = setOf("message_text", "direct_message_text")

    /**
     * Bubble containers. On Instagram 457 (tested 2 Dec 2026) `message_content` has no text itself;
     * the message text sits in unlabelled child nodes, so text is read from inside the container.
     */
    private val containerIds = setOf("message_content")

    /**
     * Message lists. In the Compose-based chat screen seen on 21 Dec 2026 there is no `message_content`:
     * every message is an unlabelled TextView inside `direct_thread_lazy_column_host`, next to
     * timestamps and status lines, so all non-interface text inside the list is read.
     */
    private val listIds = setOf("direct_thread_lazy_column_host")

    /** Status lines and timestamps that can appear inside a bubble container but are not message text. */
    private val interfacePatterns = listOf(
        Regex("""\d{1,2}[:.]\d{2}(\s?[ap]\.?m\.?)?"""),
        Regex("""(today|yesterday|oggi|ieri|bugün|dün)(,| at| alle| ore)?\s+\d{1,2}[:.]\d{2}.*"""),
        Regex("""(mon|tue|wed|thu|fri|sat|sun)[a-z]*(,| at)?\s+\d{1,2}[:.]\d{2}.*"""),
        Regex("""[a-z]{3,9}\.? \d{1,2}(, \d{4})?(,| at)?\s+\d{1,2}[:.]\d{2}.*"""),
        Regex("""(seen|delivered|sent|sending\.*|edited|typing\.*|active now)"""),
        Regex("""seen (by .*|just now|\d+.*ago)"""),
        Regex("""active \d+\s?\w* ago"""),
        Regex("""(visualizzato|inviato|consegnato|modificato|sta scrivendo\.*)"""),
        Regex("""(görüldü|gönderildi|iletildi|düzenlendi|yazıyor\.*)"""),
        // Day-first dates such as "14 ARA 02:12" (Turkish interface, 21 Dec 2026) or "3 dic 00:21".
        Regex("""\d{1,2} [a-zçğıöşü]{3,9}\.?( \d{4})?,? \d{1,2}[:.]\d{2}"""),
        // Short delivery lines: "Az önce gönderildi", "Cumartesi gönderildi", "Sent just now", "Seen yesterday".
        Regex("""([a-zçğıöşü]+ ){0,2}(gönderildi|görüldü)"""),
        Regex("""(sent|seen|inviato|visualizzato) (just now|now|ora|yesterday|ieri|today|oggi|\d+\s?\w+ ago|on \w+|[a-z]+day)"""),
    )

    fun isInterfaceText(text: String): Boolean {
        val normalized = text.trim().lowercase().replace('\u00a0', ' ')
        return interfacePatterns.any { it.matches(normalized) }
    }

    /**
     * Walks the tree in screen order. Returns whether the screen looks like a chat (an editable
     * message composer is present) and the visible message texts, with a sender-direction guess
     * from the bubble's horizontal position (sent bubbles are right-aligned in Instagram).
     * Editable, password and invisible nodes are never read.
     */
    fun extract(root: UiNode, screenWidth: Int, maxNodes: Int = 1500): Extraction {
        val messages = mutableListOf<CapturedMessage>()
        var chat = false
        var visited = 0

        /**
         * Sent bubbles end at the right edge of the screen; received ones start near the left edge
         * (after the sender's avatar). Falls back to the bubble's centre for anything in between.
         */
        fun direction(box: UiNode?): Direction {
            if (box == null || screenWidth <= 0 || box.right <= box.left) return Direction.UNKNOWN
            val left = box.left.toDouble() / screenWidth
            val right = box.right.toDouble() / screenWidth
            val centre = (left + right) / 2
            return when {
                right >= 0.95 && left > 0.10 -> Direction.SENT
                left < 0.20 && right < 0.95 -> Direction.RECEIVED
                centre > 0.55 -> Direction.SENT
                centre < 0.45 -> Direction.RECEIVED
                else -> Direction.UNKNOWN
            }
        }

        // container: the bubble (direction from its bounds); inList: inside a message list (direction from the text node).
        fun walk(node: UiNode, container: UiNode?, inList: Boolean) {
            if (++visited > maxNodes || !node.visible || node.sensitive) return
            val id = node.resourceId.orEmpty()
            val hint = node.hint.orEmpty().lowercase()
            if (node.editable && (id.contains("composer") || id.contains("message") || hint.contains("message"))) chat = true
            val text = node.text?.trim().orEmpty()
            val messageNode = id in messageTextIds || id in containerIds || container != null || inList
            if (!node.editable && text.isNotEmpty() && messageNode && !isInterfaceText(text)) {
                messages += CapturedMessage(text, direction(container ?: node))
            }
            val inner = if (id in containerIds) node else container
            node.children.forEach { walk(it, inner, inList || id in listIds) }
        }

        walk(root, null, false)
        return Extraction(chat, messages)
    }
}

/** One piece of on-screen text with its horizontal bounds, as stored by the AWARE-Light screen-text sensor. */
data class ScreenPhrase(val text: String, val left: Int, val right: Int)

/**
 * Re-implementation, for comparison only, of the screen-text method of AWARE-Light
 * (Teng, D'Alfonso & Kostakos, CHI '24; aware-light-client, Applications.textTree, Apache-2.0):
 * walk the tree from the event's source node and keep every non-empty text that is not a password
 * field or a password-like view id, in tree order, with its bounds. Unlike [MessageExtraction] it
 * does not check visibility, read only message bubbles or skip editable fields, so it also records
 * composer text, titles, buttons and hidden text. Used only by the debug research log.
 */
object ScreenTextBaseline {
    fun phrases(root: UiNode, maxNodes: Int = 5000): List<ScreenPhrase> {
        val out = mutableListOf<ScreenPhrase>()
        var visited = 0
        fun walk(node: UiNode) {
            if (++visited > maxNodes) return
            val text = node.text.orEmpty()
            if (text.isNotEmpty() && !node.sensitive && !node.resourceId.orEmpty().contains("password")) {
                out += ScreenPhrase(text, node.left, node.right)
            }
            node.children.forEach(::walk)
        }
        walk(root)
        return out
    }
}
