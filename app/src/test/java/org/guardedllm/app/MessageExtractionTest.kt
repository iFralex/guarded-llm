package org.guardedllm.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Simplified trees modelled on the Instagram 457 chat screen dumped with uiautomator on 2 Dec 2026:
 * message_content containers have no text; the message text sits in unlabelled children.
 */
class MessageExtractionTest {
    private val width = 1080
    private val composer = UiNode(resourceId = "row_thread_composer_edittext", editable = true, text = "draft reply", left = 40, right = 1040)
    private fun bubble(text: String, sent: Boolean, vararg extra: UiNode) = UiNode(
        resourceId = "message_content",
        left = if (sent) 560 else 40, right = if (sent) 1040 else 520,
        children = listOf(UiNode(text = text, left = if (sent) 580 else 60, right = if (sent) 1020 else 500)) + extra,
    )
    private fun screen(vararg nodes: UiNode) = UiNode(children = listOf(UiNode(text = "test_account_b", resourceId = "thread_title")) + nodes + composer)

    @Test fun readsUnlabelledTextInsideMessageContainers() {
        val result = MessageExtraction.extract(screen(bubble("Are we still meeting after class?", sent = false), bubble("Yes, meet me by the library.", sent = true)), width)
        assertTrue(result.isChatScreen)
        assertEquals(listOf("Are we still meeting after class?", "Yes, meet me by the library."), result.messages.map { it.text })
    }

    @Test fun guessesDirectionFromBubblePosition() {
        val result = MessageExtraction.extract(screen(bubble("hi", sent = false), bubble("hello", sent = true)), width)
        assertEquals(listOf(Direction.RECEIVED, Direction.SENT), result.messages.map { it.direction })
    }

    @Test fun ignoresTimestampsAndStatusesInsideBubbles() {
        val noisy = bubble("Nobody wants you in our group.", sent = false, UiNode(text = "10:42"), UiNode(text = "Seen"), UiNode(text = "Yesterday 9:15 PM"), UiNode(text = "Visualizzato"))
        assertEquals(listOf("Nobody wants you in our group."), MessageExtraction.extract(screen(noisy), width).messages.map { it.text })
    }

    @Test fun keepsMessagesThatOnlyMentionATime() {
        assertEquals(listOf("See you at 10:30 then"), MessageExtraction.extract(screen(bubble("See you at 10:30 then", sent = true)), width).messages.map { it.text })
    }

    @Test fun neverReadsComposerTitlesOrTextOutsideBubbles() {
        val texts = MessageExtraction.extract(screen(bubble("ok", sent = true)), width).messages.map { it.text }
        assertFalse("draft reply" in texts)
        assertFalse("test_account_b" in texts)
    }

    @Test fun skipsInvisibleAndSensitiveNodes() {
        val hidden = UiNode(resourceId = "message_content", visible = false, children = listOf(UiNode(text = "hidden")))
        val secret = UiNode(resourceId = "message_content", sensitive = true, children = listOf(UiNode(text = "secret")))
        assertTrue(MessageExtraction.extract(screen(hidden, secret), width).messages.isEmpty())
    }

    @Test fun requiresAComposerToCountAsAChat() {
        val feed = UiNode(children = listOf(bubble("caption text", sent = false)))
        assertFalse(MessageExtraction.extract(feed, width).isChatScreen)
    }

    @Test fun stillSupportsTheOriginalMessageIds() {
        val old = UiNode(resourceId = "direct_message_text", text = "legacy layout", left = 40, right = 500)
        assertEquals(listOf(CapturedMessage("legacy layout", Direction.RECEIVED)), MessageExtraction.extract(screen(old), width).messages)
    }

    @Test fun stopsAfterTheNodeLimit() {
        val many = (1..50).map { bubble("message $it", sent = it % 2 == 0) }.toTypedArray()
        assertTrue(MessageExtraction.extract(screen(*many), width, maxNodes = 20).messages.size < 50)
    }

    @Test fun awareStyleBaselineKeepsAllNonPasswordTextInTreeOrder() {
        val tree = screen(bubble("hi", sent = false, UiNode(text = "10:42")), UiNode(resourceId = "user_password", text = "secret"), UiNode(text = "hidden title", visible = false))
        assertEquals(listOf("test_account_b", "hi", "10:42", "hidden title", "draft reply"), ScreenTextBaseline.phrases(tree).map { it.text })
    }

    /** Bounds and structure copied from the uiautomator dump of 21 Dec 2026 (Compose chat list, Turkish interface). */
    @Test fun readsTheComposeChatListFromTheDecember21Dump() {
        fun row(text: String, left: Int, right: Int) = UiNode(children = listOf(UiNode(text = text, left = left, right = right)))
        val list = UiNode(resourceId = "direct_thread_lazy_column_host", left = 0, right = 1080, children = listOf(UiNode(children = listOf(
            row("01:32", 21, 1059),
            row("Are we still meeting after class?", 378, 1059),
            row("Yes, meet me by the library.", 147, 744),
            row("I'll be there in five.", 644, 1059),
            row("OK, I'll wait.", 147, 433),
            row("Az önce gönderildi", 700, 1059),
        ))))
        val tree = UiNode(children = listOf(
            UiNode(resourceId = "header_title", text = "nicknameimyok", left = 304, right = 600),
            list,
            UiNode(resourceId = "row_thread_composer_edittext", editable = true, text = "Mesaj...", left = 158, right = 621),
        ))
        val result = MessageExtraction.extract(tree, width)
        assertTrue(result.isChatScreen)
        assertEquals(
            listOf(
                CapturedMessage("Are we still meeting after class?", Direction.SENT),
                CapturedMessage("Yes, meet me by the library.", Direction.RECEIVED),
                CapturedMessage("I'll be there in five.", Direction.SENT),
                CapturedMessage("OK, I'll wait.", Direction.RECEIVED),
            ),
            result.messages,
        )
    }

    @Test fun filtersTurkishDatesAndDeliveryLines() {
        listOf("14 ARA 02:12", "3 ARA 00:21", "Az önce gönderildi", "Cumartesi gönderildi", "Sent just now", "Seen yesterday")
            .forEach { assertTrue(it, MessageExtraction.isInterfaceText(it)) }
        listOf("Nobody wants you in our group.", "see you at 10:30 then", "the parcel was sent yesterday to your house")
            .forEach { assertFalse(it, MessageExtraction.isInterfaceText(it)) }
    }
}
