# kata — tokenizer

**Audience:** contributor, AI agent.
**Source of truth:** `src/tokenizer.cpp` (`Tokenizer::load:143-190`, `init_gpt2_tables:126-141`, `pretokenize_gpt2:56-122`, `bpe_word:192-240`, `encode_segment:242-260`, `encode:262-297`, `decode_token:304-348`, `format_chat:356-385`), `include/kata/tokenizer.h:18-61`, GGUF key reads in `src/gguf.cpp` — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

GGUF-backed BPE / SentencePiece tokenisation with special-token parsing and ChatML / Llama3 chat-template formatting. No external vocabulary files: everything comes from the GGUF metadata.

## Style selection — exactly one branch

```mermaid
flowchart TD
  A["tokenizer.ggml.model<br/>tokenizer.cpp:148"] --> B{"== \"llama\""}
  B -->|yes| C["Style::SentencePiece tokenizer.cpp:154"]
  B -->|no / key absent| D["Style::Gpt2Bpe tokenizer.cpp:154"]
  D --> E["tokenizer.ggml.merges present && model empty<br/>-> stays Gpt2Bpe tokenizer.cpp:188"]
```

There are two styles only (`tokenizer.h:40`). The comparison is the literal string `"llama"` (`tokenizer.cpp:154`), so `"gpt2"` and any other value select the GPT-2 path. SentencePiece here is **not** an Unigram decoder: it reuses the same BPE merge loop with a space-to-`▁` (U+2581) mapping (`tokenizer.cpp:251-258`) and falls back to `<0xNN>` byte pieces (`tokenizer.cpp:232-235`).

## GGUF keys read

| key | field | required | line |
|---|---|---|---|
| `tokenizer.ggml.tokens` | `vocab_` | yes — empty ⇒ throw | `tokenizer.cpp:145-146` |
| `tokenizer.ggml.model` | `model_type_` → style | no, default "" | `tokenizer.cpp:148` |
| `tokenizer.chat_template` | `chat_template_` | no | `tokenizer.cpp:149` |
| `tokenizer.ggml.bos_token_id` | `bos_id_`, default `UINT32_MAX` | no | `tokenizer.cpp:150` |
| `tokenizer.ggml.eos_token_id` | `eos_id_`, default `UINT32_MAX` | no | `tokenizer.cpp:151` |
| `tokenizer.ggml.token_type` | `token_types_` (3 = control, 4 = user-defined) | no, default 1 = normal | `tokenizer.cpp:152`, `tokenizer.cpp:165` |
| `tokenizer.ggml.merges` | `merge_ranks_["a b"] = rank` | no | `tokenizer.cpp:182-189` |

The only tokenizer-specific failure is `tokenizer: empty vocab in GGUF` (`tokenizer.cpp:146`). `bos_id_`/`eos_id_` stay `UINT32_MAX` when the keys are missing, and every use is guarded by `id < vocab_.size()` (`tokenizer.cpp:266`, `tokenizer.cpp:308`, `tokenizer.cpp:361`, `tokenizer.cpp:373-375`).

## Byte mapping

`init_gpt2_tables()` (`tokenizer.cpp:126-141`) builds the GPT-2 byte→codepoint map: bytes `!..~`, `0xA1..0xAC`, `0xAE..0xFF` map to themselves; everything else maps to codepoints starting at 256 via `codepoint_to_utf8` (`tokenizer.cpp:14-32`). `byte_to_gpt2_[b]` is the encoded-side string, `gpt2_to_byte_` the decode-side inverse. It runs on every `load()` (`tokenizer.cpp:144`), before the vocab check.

## Encode

```mermaid
flowchart TD
  A["encode(text, add_bos, parse_special) tokenizer.cpp:262"] --> B{"add_bos && bos_id &lt; vocab"}
  B -->|yes| C["push bos_id_ tokenizer.cpp:266-268"]
  B --> D{"parse_special && !special_tokens_.empty()"}
  D -->|no| E["encode_segment(text) tokenizer.cpp:269-272"]
  D -->|yes| F["scan for a literal &lt; , greedy longest special match tokenizer.cpp:276-292"]
  F --> G["encode_segment between matches tokenizer.cpp:282, 293-295"]
  E --> H{style}
  G --> H
  H -->|Gpt2Bpe| I["pretokenize_gpt2 -> byte map -> bpe_word tokenizer.cpp:244-250"]
  H -->|SentencePiece| J["space -> U+2581, then bpe_word tokenizer.cpp:251-259"]
```

Pre-tokenisation (`pretokenize_gpt2`, `tokenizer.cpp:56-122`) is a hand-written GPT-2-style splitter, not the regex: newline runs (`tokenizer.cpp:62-68`), optional single leading space before a word / up to 3 digits / a punctuation run (`tokenizer.cpp:70-88`), space+tab runs (`tokenizer.cpp:89-95`), word runs where `is_word_byte` = ASCII letters **or any byte >= 0x80** (`tokenizer.cpp:50-52`), digit runs capped at 3 digits (`tokenizer.cpp:103-110`), punctuation runs (`tokenizer.cpp:112-119`). The 3-digit cap is a real constraint on numbers: `1234567` splits into 3+3+1 symbols before merging (`tokenizer.cpp:76-77`, `tokenizer.cpp:106`).

`bpe_word` (`tokenizer.cpp:192-240`): whole-word dictionary hit short-circuits (`tokenizer.cpp:194-197`); otherwise symbols start as UTF-8 codepoints (`tokenizer.cpp:200-205`), and the loop repeatedly finds the lowest-rank adjacent pair, merges, and erases (`tokenizer.cpp:207-221`). Rank lookups are `"a b"` strings in `merge_ranks_` (`tokenizer.cpp:211-212`) — the GGUF merges are stored as strings (`tokenizer.cpp:185-187`). Unresolvable symbols fall back to per-byte pieces, GPT-2 mapped (`tokenizer.cpp:228-230`) or `<0xNN>` for SentencePiece (`tokenizer.cpp:232-235`); a byte with no vocabulary entry is **silently dropped** (`tokenizer.cpp:230`, `tokenizer.cpp:235` — no `else`).

`utf8_char_len` returns 1 for an invalid lead byte (`tokenizer.cpp:34-40`), and every call clamps to `size() - i` (`tokenizer.cpp:201-202`, `tokenizer.cpp:336-337`) so a truncated sequence cannot read past the buffer.

## Special tokens and end-of-generation

A token is special if `token_type` is 3 or 4, or it looks special: length >= 5, starts `<`, ends `>`, and the second char is `|` or the token is exactly `<s>`, `</s>`, `<unk>` (`tokenizer.cpp:166-169`). The list is sorted longest-first for greedy matching (`tokenizer.cpp:177-179`), and matching only starts at a literal `<` (`tokenizer.cpp:278`).

`eog_ids_` is the union of `eos_id_` and the literal names `<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `</s>` (`tokenizer.cpp:172-175`); `is_eog` is a linear scan (`tokenizer.cpp:299-302`). Generation stop depends on that list, not on `eos_id_` alone.

## Decode

`decode_token` (`tokenizer.cpp:304-348`) with `skip_special` drops `token_type == 3`, any `is_eog`, and `bos_id_` (`tokenizer.cpp:306-309`) — note the type-4 check is *not* part of the skip test. `<0xNN>` pieces decode to one raw byte (`tokenizer.cpp:311-316`). SentencePiece maps U+2581 back to a space (`tokenizer.cpp:317-331`); GPT-2 inverts the byte map per codepoint (`tokenizer.cpp:333-347`). `decode` concatenates with no post-processing (`tokenizer.cpp:350-354`), so whitespace fidelity is entirely the vocabulary's.

## Chat templates

`format_chat` (`tokenizer.h:30`, impl `tokenizer.cpp:356-385`) selects by **substring of the GGUF template string**, it never executes the template:

| condition | output |
|---|---|
| `chat_template_` contains `<\|start_header_id\|>` | BOS string + `<\|start_header_id\|>{role}<\|end_header_id\|>\n\n{content}<\|eot_id\|>` per message, then `<\|start_header_id\|>assistant<\|end_header_id\|>\n\n` (`tokenizer.cpp:359-368`) |
| template contains `<\|startoftext\|>` **or** `vocab_[bos_id_] == "<\|startoftext\|>"` | leading `<\|startoftext\|>` (`tokenizer.cpp:372-377`) |
| template contains `bos_token` | leading `vocab_[bos_id_]` (`tokenizer.cpp:375-376`) |
| always (ChatML / LFM2, the fallthrough) | `<\|im_start\|>{role}\n{content}<\|im_end\|>\n` per message, then `<\|im_start\|>assistant\n` (`tokenizer.cpp:378-383`) |

Message content is inserted verbatim — no escaping, no role validation.

## Performance shape

The BPE loop is `O(len^2)` per word: each merge rescans all adjacent pairs and `erase` shifts the vector (`tokenizer.cpp:210-220`). Whole-word hits bypass it (`tokenizer.cpp:194-197`), which is why the hot path in practice is short pre-tokens. `piece_to_id_` is pre-reserved at `2 * vocab_.size()` (`tokenizer.cpp:157`) and `merge_ranks_` at `2 * merges.size()` (`tokenizer.cpp:184`).

## Invariants

1. `vocab_` must be non-empty; the check at `tokenizer.cpp:146` is what turns a metadata-only GGUF into a clear error.
2. `init_gpt2_tables()` must run before any encode/decode; `load()` calls it first (`tokenizer.cpp:144`).
3. Style is fixed at load. Encoding the same text with the two styles gives different token ids — the `"llama"` comparison at `tokenizer.cpp:154` is the single switch.
4. `special_tokens_` must stay sorted longest-first (`tokenizer.cpp:177-179`); `encode` relies on it by taking the first match (`tokenizer.cpp:279-288`).
5. `merge_ranks_` keys are the GGUF merge strings verbatim (`tokenizer.cpp:185-187`), matched as `syms[i] + " " + syms[i+1]` (`tokenizer.cpp:211`) — a GGUF that uses a different separator matches nothing.
6. `encode(text, add_bos = true)` requires `bos_id_ < vocab_.size()`; a missing BOS id silently produces no BOS (`tokenizer.cpp:266`).
7. Missing byte pieces are dropped, not substituted (`tokenizer.cpp:230`, `tokenizer.cpp:235`) — lossless round-trip is not guaranteed for arbitrary bytes.

**What to update when you change this:** the style branch at `tokenizer.cpp:154`, the key table above, the special/eog predicates at `tokenizer.cpp:166-175`, `pretokenize_gpt2`'s splitter rules (`tokenizer.cpp:56-122`), and the template substring tests in `format_chat` (`tokenizer.cpp:359-377`).
