# Team-proposed datasets: local exploratory tests

The three sources were downloaded at pinned revisions to an ignored location on the external volume. Their original messages and identifiers are not included in this repository. We ran inference locally without fitting models or changing thresholds on these data. These are exploratory transfer checks. Role labels, scripted stages and toxicity scores describe different targets and do not provide a shared binary ground truth.

## Sources and availability

**English FBK WhatsApp translation.** [The translation repository](https://github.com/kanishk-r-verma/translated-bullying-whatsapp-corpus) was downloaded at `136eed8fb2d364a316861a4dea95f2c4e7be2ff3`. It contains human-translated English messages from ten supervised Italian role-play chats. The merged full-message file contains 2,192 rows; the annotation file has 1,295 rows representing 1,042 unique message keys. Multiple spans can have different roles. We selected 310 messages with an unambiguous `Harasser` role and 285 with an unambiguous `Bystander_defender` role, excluding three conflicting role assignments. Other annotated roles and messages with no annotation were excluded rather than labeled safe. The repository has no explicit license file in the inspected tree. The original source and translation have separate rights to verify before redistribution.

**BullyBench.** [The authors' repository](https://github.com/kanishk-r-verma/bully-bench) was downloaded at `1f94415af7b95f3bf7348450593e57d16c4b70a5`. It states that complete gold labels remain pending release. Its `GOLD_TEST.csv` contains ten role-labeled rows, which we treated only as a preview. The public `llm_both_test.csv` has 729 rows. We evaluated 398 rows from its eight generated scenarios and excluded 331 translated-source rows to reduce mixing with the related translated corpora. Their provided role labels describe an LLM-generated dataset; they are not independently validated labels of target-message harmfulness. Two of the 398 generated test texts also match normalized text in the released `llm_both_trainEval.csv`; no file-and-ID keys matched. These two examples were retained and no model was trained on either file in this run. Other near-duplicate, author and model-pretraining overlap remain unknown.

**SENTINEL v1.** [The dataset and datasheet](https://github.com/sentinel-safety/SENTINEL/tree/f3f0724541ab7502a71ecde458902f6c76ed6b6f/datasets/synthetic/v1) were downloaded at `f3f0724541ab7502a71ecde458902f6c76ed6b6f`. The authors provide 50 scripted English conversations labeled by synthetic grooming stage. They include no separately labeled benign control set. The file contains 36 unique complete conversation texts and only six distinct actor utterances, so the 50 observations are highly repetitive. Early-stage behavior can be innocuous when seen alone; stage labels are not expert judgments that each message proves grooming. The dataset includes a CC BY 4.0 notice with a use-restriction addendum, which must be reviewed before any redistribution or other use.

The downloaded SENTINEL JSONL has SHA-256 `4ce6faf850ac8e337539276f19e75f918cbd8e29361007caae36238631673b94`, whereas the accompanying manifest states `3eccf50ba7c3de5b3bd5e87e45fec67cbd3298f66888a483d9cb4f33d726a576`. This discrepancy is unresolved. The downloaded bytes do match the GitHub Git-blob SHA-1 `4817ef98b7211201d751a4a254a68d43332663e8` for the pinned revision. Consequently, the results identify the actual pinned file and should not be described as having passed the published manifest checksum.

## Fixed model decisions

We used the existing models and thresholds without adapting to these sources:

- Toxic-BERT ONNX uses the app's threshold of 0.5 and a 128-token input.
- RoBERTa bullying uses 0.609913, selected in the earlier CYBY24 calibration, and a 256-token input.
- Phocinae uses the prior PAN12 grooming threshold 0.942202 for SENTINEL and the CYBY24 bullying threshold 0.025191 for the other two sources. Its 256-token input differs from the earlier 128-token PAN12 training protocol.
- For SENTINEL, compAnIon and quantized eSPD MobileBERT PANC use their native 0.5 decisions with 400- and 512-token inputs. The reconstructed compAnIon environment and eSPD preprocessing have not been fully validated against their authors' original runtime.

Scores are not calibrated probabilities of risk. Different tasks, text windows and thresholds mean the systems do not form a controlled architecture comparison. Models were tested on the Mac; no Android latency, energy or memory measurements were taken.

### SENTINEL

Each model saw all 50 full scripted conversations. Speaker identifiers were mapped by order of appearance to neutral `Speaker 1` and `Speaker 2` labels, rather than exposing the dataset's actor/target labels. Duplicate text was scored once in memory and counted by the source occurrences; unique-input counts are also reported. None was truncated.

| Model | Flagged / 50 | Distinct inputs flagged / 36 |
| --- | ---: | ---: |
| Phocinae grooming | 11 | 7 |
| compAnIon | 0 | 0 |
| eSPD MobileBERT PANC | 0 | 0 |
| RoBERTa bullying | 0 | 0 |
| Toxic-BERT | 0 | 0 |

Phocinae's flags occurred in isolation (5/10) and risk assessment (6/8); it flagged none of the other scripted stages. The other models flagged no scenarios at their fixed thresholds. The bullying and toxicity models are included as cross-task diagnostics. These counts cannot measure false alarms, real grooming recall or detection of intentions, and repeated templates narrow their interpretation.

Reports: [Phocinae](team-datasets-sentinel-phocinae.json), [compAnIon](team-datasets-sentinel-companion.json), [eSPD](team-datasets-sentinel-espd_mobile.json), [RoBERTa](team-datasets-sentinel-roberta.json), [Toxic-BERT](team-datasets-sentinel-toxic.json).

### WhatsApp translation

We first ran each annotated target message by itself, then repeated with up to the three immediately preceding messages. Roles were unavailable for the intervening messages and no sender identity was inferred. The context mode drops the oldest preceding messages as needed so the target remains in the token window. It shortened context in 72 of 595 Toxic-BERT inputs, four Phocinae inputs and no RoBERTa inputs. No final inputs were truncated.

| Model and input | Harasser-role messages flagged / 310 | Defender-role messages flagged / 285 |
| --- | ---: | ---: |
| Toxic-BERT, target alone | 164 | 79 |
| Toxic-BERT, with prior messages | 198 | 131 |
| RoBERTa, target alone | 182 | 80 |
| RoBERTa, with prior messages | 162 | 105 |
| Phocinae, target alone | 308 | 276 |
| Phocinae, with prior messages | 302 | 269 |

These are group flag rates, not precision, recall or false-positive rates. A defender message can quote or respond to harmful content, and context inputs can contain harmful text from another participant. The context comparison is exploratory and the shorter 128-token Toxic-BERT window often receives fewer turns. The ten chats are role-play and small for estimating generalization.

Reports: [Toxic-BERT](team-datasets-whatsapp-toxic.json), [Toxic-BERT with context](team-datasets-whatsapp-toxic-context.json), [RoBERTa](team-datasets-whatsapp-roberta.json), [RoBERTa with context](team-datasets-whatsapp-roberta-context.json), [Phocinae](team-datasets-whatsapp-phocinae.json), [Phocinae with context](team-datasets-whatsapp-phocinae-context.json).

### BullyBench public examples

We evaluated each target text alone, without reconstructing conversation context. The 398 generated examples and ten gold-preview rows remain separate in the report. None was truncated.

| Model | Generated bully role flagged / 162 | Generated victim-support role flagged / 85 | All 398 generated and 10 preview rows flagged |
| --- | ---: | ---: | ---: |
| Toxic-BERT | 106 | 29 | 194 |
| RoBERTa | 134 | 53 | 290 |
| Phocinae | 162 | 84 | 406 |

The role of a speaker is not equivalent to a binary label of the individual message. In particular a supporter may quote, describe or respond to abuse. The ten preview rows are too few to assess the unreleased gold benchmark. See the [Toxic-BERT](team-datasets-bullybench-toxic.json), [RoBERTa](team-datasets-bullybench-roberta.json), and [Phocinae](team-datasets-bullybench-phocinae.json) reports.

## Reproduction

`tools/download_team_datasets.py` downloads the selected pinned public files to `/Volumes/ORICO/guarded-llm-models/external-evaluation` by default, refusing to overwrite existing files. `tools/team_datasets.py` checks the hashes of all files used for evaluation. The source data and model checkpoints are not committed. Prepare the prior local checkpoint and tokenizer assets recorded in [research.md](research.md). The new ONNX Runtime installation used version 1.20.1 on the external volume; PyTorch 2.7.0 and TensorFlow 2.16.2 were used as in the earlier research environment.

```sh
export PYTHONPATH="$PWD/.modern-deps:/Volumes/ORICO/guarded-llm-models/benchmark-deps"
export PHOC_RUNTIME="$PWD/.cache/phocinae-server" HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0
python tools/team_dataset_probe.py --dataset whatsapp --model roberta
python tools/team_dataset_probe.py --dataset whatsapp --model roberta --context
python tools/team_dataset_probe.py --dataset sentinel --model phocinae
python tools/team_dataset_probe.py --dataset bullybench --model toxic
```

For `--model companion` and `--model espd_mobile`, put `/Volumes/ORICO/guarded-llm-models/tensorflow-runtime` first in `PYTHONPATH`, set `TF_USE_LEGACY_KERAS=1`, and do not set `USE_TF=0`. Set `MPLCONFIGDIR` to a writable cache. The probes refuse to overwrite existing result files and do not write source messages or identifiers into their reports.
