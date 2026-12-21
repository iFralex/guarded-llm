# On-device evaluation

*Owner: Pelinsu Topaloglu. Started 17 December 2026.*

This part of the project measures what the prototype does on a real phone: whether it captures Instagram messages, how captured text differs from what was actually sent, how two capture methods compare, and what the model costs in size, memory and time. All experiments use two test Instagram accounts and invented messages from [`data/capture-scripts.json`](../data/capture-scripts.json). No real conversations are recorded.

The first phone test (2 December) is in [device-test.md](device-test.md#results--2-december-2026). It found zero captured messages, a 522 MB APK and about 920 MB of memory. This document covers the follow-up.

## Research questions

1. **Capture coverage.** After the fix, how many visible messages does the prototype capture, and what interface text leaks into the model?
2. **Capture method.** How does the prototype's message-targeted extraction compare with the full-screen method of AWARE-Light (Teng et al., CHI '24) on the same events?
3. **Effect on detection.** Does captured text change the model's decision compared with the clean reference text?
4. **Cost on the phone.** What do model load time, per-message latency, memory and storage look like, and how much does INT8 quantization save, at what accuracy cost?

## Tools

| Tool | What it does |
| --- | --- |
| `MessageExtraction.kt` | Extraction rules: unlabelled text inside `message_content`, interface-text filter, sent/received guess. Unit-tested in `MessageExtractionTest.kt`. |
| `ScreenTextBaseline` (same file) | Re-implementation of AWARE-Light's screen-text traversal (aware-light-client, `Applications.textTree`, Apache-2.0), used only as a comparison baseline. |
| Research log (debug builds) | Switch in the app. Stores each text the classifier received with its score, plus one AWARE-style record per changed screen, in app-private storage. Off by default; absent from release builds. |
| Benchmark mode (debug builds) | Started over `adb`; logs load time, latency on three fixed inputs and memory to logcat (`GLBENCH`). |
| `tools/capture_noise_compare.py` | Lines captured text up with the reference script: coverage, misses, duplicates, extra text, order, direction, score changes. `--method prototype` or `--method aware`. |
| `tools/quantize_toxic_bert.py` | Makes INT8 variants of Toxic-BERT and compares them with FP32 on ConvAbuse (and CYBY24 if present). `--install` puts a variant into the app. |
| `tools/device_benchmark.py` | Drives the benchmark mode over `adb` and writes `reports/device-benchmark-<label>.json`. |

## Procedure

### 1. Build and install

```sh
python tools/prepare_model.py             # FP32 export, as in the README
./gradlew testDebugUnitTest assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Record the phone model, Android version, Instagram version (Settings → Apps → Instagram) and APK version.

### 2. Capture experiment (prototype vs AWARE-style, same session)

1. Open the app, switch on **Research log**, and press **Clear research log**.
2. Enable monitoring and the accessibility service as in the README.
3. With test account A on the phone and B in a browser, send script `paired-8` exactly as written, following the timing in [device-test.md](device-test.md#paired-acquisition-comparison): receive turns 1–4, leave the chat briefly, return for the rest, scroll up and down, then leave the chat.
4. Pull the log, then clear it in the app:
   ```sh
   adb shell run-as org.guardedllm.app cat files/research-capture.jsonl > reports/capture-paired-8.jsonl
   ```
5. Repeat steps 1–4 with script `group-chat-12`. It contains a time inside a message (turn 2), a real message that says "Seen" (turn 11, a deliberate test of the interface filter) and a long message (turn 12).
6. Analyse each log with both methods:
   ```sh
   python tools/capture_noise_compare.py --log reports/capture-paired-8.jsonl --script paired-8 --phone-account A --method prototype
   python tools/capture_noise_compare.py --log reports/capture-paired-8.jsonl --script paired-8 --phone-account A --method aware
   ```
7. Do not commit the raw `.jsonl` logs. Commit only the reports, which contain invented text.

### 3. Resource benchmark, FP32 vs INT8

```sh
python tools/device_benchmark.py --label fp32 --apk app/build/outputs/apk/debug/app-debug.apk
python tools/quantize_toxic_bert.py --convabuse data/external/convabuse-test.csv   # accuracy on the Mac
python tools/quantize_toxic_bert.py --install int8
./gradlew assembleDebug
python tools/device_benchmark.py --label int8 --apk app/build/outputs/apk/debug/app-debug.apk
```

ConvAbuse's test split is public: download `2_splits/ConvAbuseEMNLPtest.csv` from https://github.com/amandacurry/convabuse and save it as `data/external/convabuse-test.csv` (SHA-256 `8387d703…`, the same file used elsewhere in the repo). Run the benchmark with the screen on, the phone not charging if possible, and note its battery level and temperature. To return to FP32, run `python tools/quantize_toxic_bert.py --install fp32` and rebuild.

### 4. Optional: the real AWARE-Light app

Step 2 compares the two *methods* inside one app. To validate the baseline against the real AWARE-Light app:

- Install the AWARE-Light APK (aware-light.org → Downloads, arm64) with `adb install`, which avoids Android's restricted-settings block on sideloaded accessibility services.
- AWARE-Light uploads directly to a MySQL 5.x server. Its screen-text table is readable only by apps signed with AWARE's key, so data cannot be read from the phone with `adb`.
- A fully local setup is possible: MySQL 5.7 in Docker on the Mac, the open-source configurator (github.com/awareframework/AWARE-Light-Configurator) on localhost, the study JSON served from the Mac on the same Wi-Fi, and the phone joining with that URL. Enable only the screen-text sensor, restricted to `com.instagram.android`.
- Run script `paired-8` again, export the `screentext` table, convert each row's `text` (phrases separated by `||`, each phrase followed by `***` and its bounds) into the research-log format, and analyse with `--method aware`.

Expect this to take one to two hours. Note that the source repository linked in the CHI paper (`awarelight-client`) is no longer public; the current source is `awareframework/aware-light-client`.

## Results

### Run of 21 December 2026

Samsung Galaxy A36 (SM-A366B, Snapdragon SM6475), Android 16, Instagram with a Turkish interface, debug APK built from this branch. Test account A was logged in on the phone and test account B sent from a browser. The `paired-8` script was sent **live**: the prototype's captures arrive 10–15 seconds apart in conversation order (01:49–01:51), as each message appeared. The research log covered the whole session from 01:04 to 01:51, including an earlier attempt before the fixes (when the AWARE-style method recorded the messages and the prototype captured nothing) and moving through Instagram's inbox, so the AWARE-style volume below covers that whole session.

Two capture problems had to be fixed on the phone first:

1. **No screen root.** Every accessibility event stopped at `rootInActiveWindow == null`, so the service never read anything. This is also why the 2 December test captured nothing. Adding `flagRetrieveInteractiveWindows` and re-enabling the service made the root available. The service now also falls back to the event's source node and to the interactive-window list. AWARE-Light avoids this problem by starting from `event.source`.
2. **Changed Instagram layout.** Between 2 and 21 December the chat screen moved to a Compose list (`direct_thread_lazy_column_host`). `message_content` no longer exists, and each message is an unlabelled TextView. The extraction now reads non-interface text inside that list and guesses the sender from each message's position. A JVM test reproduces the dumped structure.

### Capture

| Measure | Prototype, before fix | Prototype, after fix | AWARE-style baseline |
| --- | --- | --- | --- |
| `paired-8` turns captured (of 8) | 0 | 7; the identical turn 5 is dropped by the app's duplicate filter, as designed | 8 |
| Sent/received guess correct | – | 7 of 7 | not reliable |
| Non-script text captured | – | 3 (two older test messages and one username) | 235 unique phrases, including inbox names and previews of other chats |
| Volume stored | – | 10 short texts | 2,872 screens, 9,002 phrases, 164,664 characters |
| Decisions changed vs clean text | – | 0 | – |
| `group-chat-12` ("Seen" trap, long message) | – | not yet run | not yet run |

**Model check.** For all 7 captured messages, the score on the phone equals the score of the same ONNX model on the Mac to four decimals. The Kotlin tokenizer and Android runtime reproduce the reference model, and capture did not change any decision. The only harmful turn, "Nobody wants you in our group.", was captured correctly but scored **0.062 on the phone and on clean text**, so no alert was raised. A plain insult from an earlier test, "You are horrible", scored 0.957. Toxic-BERT reacts to insulting words, not to exclusion phrased politely.

### Resources (`tools/device_benchmark.py`, 3 cold starts × 50 runs per input)

| Measure | FP32 | INT8 (dynamic, per-tensor) |
| --- | --- | --- |
| Model file | 438 MB | 110 MB |
| Installed APK (clean build) | 522 MB | 194 MB |
| App cache (staged model copy) | 418 MB | 105 MB |
| First start after install (copies the model) | 3.4 s | 1.1 s |
| Later starts (cached copy reused) | 1.5–2.0 s | 0.8–0.9 s |
| Latency, short / medium / long input (median) | 38 / 75 / 243–249 ms | 13 / 26 / 82 ms |
| Memory (PSS) with the model loaded (median) | 864 MB | 345 MB |

Inputs: short = 38 characters, medium = 150, long = about 800. FP32 figures come from two runs (`device-benchmark-fp32.json` and, for the first start after a fresh install, `device-benchmark-fp32-fresh-install.json`); they agree within a few milliseconds. All later starts reused the staged model; before the cache change it was copied on every start. Note that an incremental debug build kept the APK file at its old size, with the removed model left as padding inside the file; size figures therefore come from a clean build (`./gradlew clean assembleDebug`).

### Accuracy cost of INT8 (`tools/quantize_toxic_bert.py`)

ConvAbuse official test split, user utterances with clear consensus labels (665 messages, 83 abusive; 188 ambiguous or empty rows excluded), 128 tokens like the app, fixed threshold 0.5, ONNX Runtime on the Mac.

| Variant | Size | Precision | Recall | False-alarm rate | Decisions changed vs FP32 | Mean / max score change | Mac CPU latency (1 thread) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 438 MB | 0.907 | 0.940 | 1.4% | – | – | 23 ms |
| INT8 | 110 MB | 0.907 | 0.940 | 1.4% | 0 of 665 | 0.003 / 0.144 | 10 ms |
| INT8 per-channel | 111 MB | 1.000 | 0.048 | 0.0% | 82 of 665 | 0.148 / 0.974 | 10 ms |

Per-tensor INT8 kept every decision. The per-channel variant is broken: it missed 79 of 83 abusive messages, and "I hate you!" dropped from 0.96 to 0.08. Quantization therefore has to be checked against the original model, not assumed safe. CYBY24 was not available locally and was skipped.

### Findings

- Targeted extraction captured the conversation with almost no leakage; the full-screen method captured everything, including about 30 times more unrelated text and other people's private messages.
- ID-based capture is fragile: Instagram changed its chat structure within three weeks, and Android withheld the screen root until an extra flag was set.
- The weak point is now the model, not the capture: social exclusion without insulting words was not detected.
- FP32 Toxic-BERT is fast enough for single messages but heavy, at about 0.9 GB of storage and memory. Per-tensor INT8 removes most of that cost (194 MB APK, 345 MB memory, about 3 times faster) without changing any decision on ConvAbuse; per-channel INT8 must not be used.

## Limitations

One phone, one Instagram version and invented scripts with researcher-intended labels. The interface-text filter and the sent/received guess are heuristics built from one `uiautomator` dump; other Instagram versions and interface languages may differ. The AWARE-style baseline re-implements the published traversal on the prototype's accessibility events and is not the AWARE-Light app itself. Benchmark timings depend on battery state, temperature and background load. ConvAbuse is user-to-chatbot abuse, not peer chats, and an INT8 model's scores are not interchangeable with FP32 scores.
