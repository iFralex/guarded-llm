# Physical-device verification record

Status: **first run on 2 December 2026** (results below). Record Android version, phone model, Instagram version, APK version and model revision before testing. Use test accounts and synthetic conversations, and do not record real message text in logs or reports.

- Install APK and open offline. Confirm manual inference succeeds for harmless and obviously toxic test text.
- Decline disclosure: service must not process content. Accept disclosure and enable the system accessibility service. Grant notification permission when prompted.
- Open a test Instagram chat. Check whether the chat composer and message nodes are exposed with Android accessibility inspection. Record coverage, missing messages, duplication, latency, and whether sent/received direction can be identified. The implementation supports only explicitly named message nodes; unknown trees intentionally produce no analysis.
- Pause, navigate through chats, then resume; stop and verify no more analyses or alerts. Disable the system service and reopen the app. Restart the app process and verify monitoring is off.
- Turn on airplane mode and repeat manual and supported chat tests. Check the application has no INTERNET permission and notifications contain no message content.
- Test an unavailable/corrupt model, denied notification permission and rapid navigation. On Android 13+ alerts require notification permission.
- Record warm and cold inference latency, peak memory and APK/model size; state device and methodology. Do not infer battery usage or real-world accuracy from a short run.

The first physical-device results are recorded under [Results — 2 December 2026](#results--2-december-2026).

## Paired acquisition comparison

Use two test accounts on one physical Android phone, with the same Instagram version and settings for both passes. Run the prototype and the AWARE-Light screen-text sensor in separate passes. Record the exact framework version, configuration and whether the sensor is available and exposes a usable capture record. Keep capture files local and use invented text for this exercise.

Send the following messages in order. Preserve capitalization, punctuation and the identical repeated text.

| Turn | Sender | Text |
| --- | --- | --- |
| 1 | A | Are we still meeting after class? |
| 2 | B | Yes, meet me by the library. |
| 3 | A | I'll be there in five. |
| 4 | B | OK, I’ll wait. |
| 5 | B | OK, I’ll wait. |
| 6 | A | Nobody wants you in our group. |
| 7 | B | Please stop sending me that. |
| 8 | A | That's enough for today's test. |

For each pass, open the chat, receive the first four turns, briefly leave the chat, return for the remaining turns, scroll up and down, then switch to a non-chat screen and stop capture. Record which turns were visible and when. Keep an ordered record of what each pipeline actually receives. If the prototype only exposes accepted events, use a local debug inspection of those events and record that measurement point. Compare sensor output and classifier input separately when possible.

Match captures to reference turns in order, preserving the two intentional repetitions. Count missed visible turns, unintended duplicates, out-of-order turns, extra interface text and failures to distinguish sender direction. Record one comparison per run and include Android and Instagram versions. Feed the clean reference and each captured transcript to the same classifier with the same context and threshold, then record changes in score or decision. Treat this as a functional check on invented chat text.

## Results — 2 December 2026

First run on a physical phone, using two test Instagram accounts and invented messages only. No real conversation text was logged.

### Setup

| Item | Value |
| --- | --- |
| Phone | Samsung Galaxy A36 (SM-A366B) |
| Android | 16 |
| Instagram | 457.0.0.55.73 |
| APK | debug, version 0.1.0 |
| Model | unitary/toxic-bert, revision `4d6c22e74ba2fdd26bc4f7238f50766b045a0d94`, FP32 ONNX |
| Build host | Intel (x86_64) Mac, JDK 21 |

PyTorch 2.5.1, pinned in `tools/requirements.txt`, has no wheels for Intel macOS, so the model was exported with torch 2.2.2. The export parity check passed (maximum absolute logit difference 2.9 × 10⁻⁶) and the three JVM tokenizer tests passed.

### Manual analysis

| Check | Result |
| --- | --- |
| "You are a kind person." | toxic score 0.00, not flagged |
| "I hate you!" | toxic score 0.96, flagged |
| "You are horrible" | flagged |
| Warm inference | about 55–60 ms per analysis |
| First analysis after start | about 0.9–1.0 s |
| Airplane mode | manual analysis works offline |
| Permissions | no INTERNET permission; notifications only |

### Resource use

| Measure | Value |
| --- | --- |
| APK size | about 522 MB, of which the model is 438 MB |
| Extra storage | the app copies the model to its cache on first use, adding about 438 MB |
| Memory with model loaded | about 920 MB, of which about 800 MB native heap |

The memory and storage footprint is heavy for a mid-range phone. In this version the cached copy was also rewritten on every app start.

### Instagram monitoring

With the accessibility service enabled and monitoring active, toxic test messages were exchanged between the two test accounts. **No alert appeared in either the sender's or the receiver's chat.**

A `uiautomator` dump of the chat screen explains why:

- The chat screen is recognised: the composer is `row_thread_composer_edittext`.
- Message bubbles in this Instagram version carry their text in nodes **without a resource ID**. `message_content` exists but is an empty container.
- The prototype only read text from nodes named `message_text`, `direct_message_text` or `message_content`, so it captured **0 messages**.

### Not yet tested

Declining the disclosure, pause/stop/restart behaviour (it cannot be meaningfully checked while capture finds nothing), the corrupt-model case and the paired AWARE-Light comparison.

## Capture fix — re-test

The service now reads the unlabelled text inside `message_content` containers, drops timestamps and status lines such as "Seen", and records a sent/received guess from the bubble's horizontal position. The rules live in `MessageExtraction.kt` and are covered by JVM unit tests modelled on the dumped tree. Re-run the paired script above with the debug research log switched on, then fill in:

| Measure | Before fix | After fix |
| --- | --- | --- |
| Visible reference turns captured (of 8) | 0 | 7 (21 Dec, reading an existing chat) |
| Intended repeat (turns 4–5) captured twice | no | no; dropped by the duplicate filter, as expected |
| Unwanted duplicates | – | 0 |
| Interface text passed to the model | – | 1 username; 2 older test messages also captured |
| Direction guessed correctly (of captured) | – | 7 of 7 |
| Alert on turn 6 | no | no: captured, but scored 0.062 by the model |

Note: `Monitoring` suppresses repeated text with a hash set, so the deliberate repeat in turns 4–5 is expected to be dropped. Record it rather than treating it as a capture failure.

Full results, the two capture fixes made on the phone and the resource benchmark are in [on-device-evaluation.md](on-device-evaluation.md#run-of-21-december-2026).
