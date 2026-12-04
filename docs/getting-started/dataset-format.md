# Dataset Format

`nssp` uses a simple, source-agnostic **JSON Lines (`.jsonl`)** format where each line represents one contiguous multi-sentence block:

```json
{"sentences": ["Dr. Eleanor Vance arrived at 8:30 a.m. yesterday.", "She presented the new benchmark results!"]}
{"sentences": ["First sentence of another block.", "Second sentence.", "Third sentence."]}
```

This format is easy to author, edit, and version by hand without ever computing character indices manually: `SentenceDataModule` concatenates each block with `" "` and computes exact token labels automatically.

---

## Path Resolution Rules (`SentenceDataModule`)

`SentenceDataModule` accepts either a **single `.jsonl` file** or a **directory of `.jsonl` files**:

| Input `--data` | Behavior |
| :--- | :--- |
| **Single `.jsonl` file** | Loads all blocks and performs a reproducible `80/20` train/validation split (controlled by `val_split` and `seed`). |
| **Directory containing `val(idation)?.jsonl`** | Files matching `val.jsonl`, `validation.jsonl`, `*_val.jsonl`, or `*-validation.jsonl` form the **validation set**; all other `.jsonl` files form the **training set**. |
| **Directory with no validation files** | Pools all `*.jsonl` files and performs a reproducible `80/20` split. |

A ready-to-use sample dataset is included in `dataset/tiny/` (`150` training blocks, `40` validation blocks).

---

## Short-Sentence Filtering (`min_sentence_words`)

Real-world corpora often contain noisy one-word fragments (captions, email signatures like `"SD"`, headings like `"Bush"`) without punctuation. Setting `min_sentence_words` (default `4` in `TrainingConfig`, `0` to disable) filters out sentences with fewer than `N` alphanumeric words at load time without modifying your `.jsonl` files on disk.

---

## Label Generation & Subword Alignment (`offset_mapping`)

For every block, `build_packed_sample()` enforces a deterministic character-to-token alignment invariant:

1. Strips each sentence and joins them with a single space `" "`, recording each sentence's exact end character index (`end_char`).
2. Tokenizes the joined block with a Fast Tokenizer (`return_offsets_mapping=True`, `add_special_tokens=True`).
3. Assigns token labels:
    - **`-100`**: special tokens (`[CLS]`, `[SEP]`, `[PAD]`, where `offset == (0, 0)`), ignored by `CrossEntropyLoss`.
    - **`1`**: any content token whose `offset_mapping[t][1] == end_char`.
    - **`0`**: all other content tokens.

### What happens when the final word splits into multiple subwords?

Only the **last subword** receives label `1`; all preceding subwords receive `0`. For example, if a sentence ends with `"Abuse"` (tokenized by `bert-base-cased` into `["Abu", "##se"]` at characters `53..58`):

| Token | `offset_mapping` | Text Slice | Label |
| :--- | :---: | :--- | :---: |
| `Abu` | `(53, 56)` | `"Abu"` | `0` |
| **`##se`** | **`(56, 58)`** | **`"se"`** | **`1`** |

At inference time, slicing at `offset_mapping[t][1]` (`58`) always recovers the full word cleanly.
