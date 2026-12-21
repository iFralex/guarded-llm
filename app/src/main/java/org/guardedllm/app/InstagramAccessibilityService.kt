package org.guardedllm.app

import android.accessibilityservice.AccessibilityService
import android.graphics.Rect
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.os.PowerManager
import android.text.InputType
import android.util.Log

/** Conservative opt-in extraction. Instagram may change or hide its accessibility tree. */
class InstagramAccessibilityService : AccessibilityService() {
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // GLCAPTURE debug lines: event types, conditions and counts only, never message text.
        if (event == null) { Log.d(TAG, "event null -> return"); return }
        val eventPackage = event.packageName?.toString()
        Log.d(TAG, "event ${AccessibilityEvent.eventTypeToString(event.eventType)} package=$eventPackage")
        val mode = Monitoring.mode.value
        if (mode != Monitoring.Mode.ACTIVE) { Log.d(TAG, "return: mode not ACTIVE (mode=$mode)"); return }
        if (eventPackage != INSTAGRAM) { Log.d(TAG, "return: wrong package ($eventPackage)"); return }
        if (event.isPassword) { Log.d(TAG, "return: password event"); return }
        if (!getSystemService(PowerManager::class.java).isInteractive) { Log.d(TAG, "return: screen off"); return }
        // Debug research log only: record what AWARE-Light's screen-text method would store for this event.
        // Done before the root lookup so the baseline is recorded even when no Instagram root is found.
        if (ResearchLog.enabled.value && ResearchLog.available(this)) {
            val source = event.source
            if (source == null) Log.d(TAG, "research screen record: not written (event source null)")
            else {
                val full = try { snapshot(source, intArrayOf(0), research = true) } finally { source.recycle() }
                val written = ResearchLog.recordScreen(applicationContext, ScreenTextBaseline.phrases(full))
                Log.d(TAG, "research screen record: " + if (written) "written" else "not written (empty, unchanged or write failed)")
            }
        } else Log.d(TAG, "research screen record: not written (research log off)")
        val root = findInstagramRoot(event) ?: run { Log.d(TAG, "return: no Instagram root found (active window, event source, windows)"); return }
        val snapshot = try { snapshot(root, intArrayOf(0)) } finally { root.recycle() }
        val extraction = MessageExtraction.extract(snapshot, resources.displayMetrics.widthPixels)
        Log.d(TAG, "extracted: isChatScreen=${extraction.isChatScreen} messages=${extraction.messages.size}" +
            if (extraction.isChatScreen) " submitted=${minOf(extraction.messages.size, 20)}" else " submitted=0 (not a chat screen)")
        if (extraction.isChatScreen) extraction.messages.takeLast(20).forEach { Monitoring.submitVisible(applicationContext, it.text, it.direction) }
    }

    /**
     * Finds the root node of Instagram's window. rootInActiveWindow can be null on some devices
     * (seen on a Samsung with Android 16), so fall back to the event source's top ancestor and then
     * to the interactive windows list (needs flagRetrieveInteractiveWindows). Returns null if all fail.
     * The caller must recycle the returned node.
     */
    private fun findInstagramRoot(event: AccessibilityEvent): AccessibilityNodeInfo? {
        // a. The active window's root.
        val active = rootInActiveWindow
        if (active != null) {
            if (active.packageName?.toString() == INSTAGRAM) { Log.d(TAG, "root via rootInActiveWindow"); return active }
            Log.d(TAG, "rootInActiveWindow package=${active.packageName}, trying event source")
            active.recycle()
        } else Log.d(TAG, "rootInActiveWindow is null, trying event source")

        // b. Climb from the event source to its top ancestor.
        val source = event.source
        if (source != null) {
            var top: AccessibilityNodeInfo = source
            var depth = 0
            while (depth < MAX_PARENT_DEPTH) {
                val parent = top.parent ?: break
                top.recycle()
                top = parent
                depth++
            }
            if (top.packageName?.toString() == INSTAGRAM) { Log.d(TAG, "root via event source top ancestor (climbed $depth)"); return top }
            Log.d(TAG, "event source top ancestor package=${top.packageName}, trying windows")
            top.recycle()
        } else Log.d(TAG, "event source is null, trying windows")

        // c. The first window whose root belongs to Instagram.
        val list = try { windows } catch (e: Exception) { Log.d(TAG, "windows unavailable: $e"); emptyList() }
        for (window in list) {
            val root = window.root ?: continue
            if (root.packageName?.toString() == INSTAGRAM) { Log.d(TAG, "root via windows (window id ${window.id}, type ${window.type})"); return root }
            root.recycle()
        }
        Log.d(TAG, "no Instagram root in ${list.size} windows")
        return null
    }

    /**
     * Copies the tree into plain objects; nodes are recycled as soon as they are read. Normally only the
     * visible, non-sensitive part is copied and editable text is never copied. With research = true (debug
     * research log, AWARE-Light baseline) invisible subtrees and editable text are included as AWARE-Light does;
     * password fields are still excluded.
     */
    private fun snapshot(node: AccessibilityNodeInfo, visited: IntArray, research: Boolean = false): UiNode {
        visited[0]++
        val variation = node.inputType and (InputType.TYPE_MASK_CLASS or InputType.TYPE_MASK_VARIATION)
        val sensitive = node.isPassword ||
            variation == (InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_PASSWORD) ||
            variation == (InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD) ||
            variation == (InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD) ||
            variation == (InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_VARIATION_PASSWORD)
        val visible = node.isVisibleToUser
        val bounds = Rect().also(node::getBoundsInScreen)
        val children = mutableListOf<UiNode>()
        // Do not descend into invisible or sensitive subtrees, and cap the walk like the original service.
        if ((visible || research) && !sensitive) {
            for (i in 0 until node.childCount) {
                if (visited[0] >= (if (research) MAX_RESEARCH_NODES else MAX_NODES)) break
                node.getChild(i)?.let { child -> try { children += snapshot(child, visited, research) } finally { child.recycle() } }
            }
        }
        return UiNode(
            resourceId = node.viewIdResourceName?.substringAfterLast('/')?.lowercase(),
            // Never copy text out of editable or sensitive fields.
            text = if (sensitive || (node.isEditable && !research)) null else node.text?.toString(),
            hint = node.hintText?.toString(),
            editable = node.isEditable,
            sensitive = sensitive,
            visible = visible,
            left = bounds.left,
            right = bounds.right,
            children = children,
        )
    }

    override fun onInterrupt() { Monitoring.setMode(Monitoring.Mode.PAUSED) }
    override fun onDestroy() { Monitoring.setMode(Monitoring.Mode.STOPPED); super.onDestroy() }

    private companion object { const val MAX_NODES = 1500; const val MAX_RESEARCH_NODES = 5000; const val TAG = "GLCAPTURE"; const val INSTAGRAM = "com.instagram.android"; const val MAX_PARENT_DEPTH = 200 }
}
