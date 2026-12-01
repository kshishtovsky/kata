# kata — sampler

**Audience:** contributor, AI agent.
**Source of truth:** `include/kata/sampler.h:11-47` (`SamplerConfig`, `Sampler`), `src/sampler.cpp` (`validate_config:13-23`, `get_unique_history:32-44`, `apply_penalty:46-54`, `sample:66-299`) — update this page when those change.
**Verified against commit:** `db9eb9f` (2026-12-01).

## Purpose

Turns a logit vector into a token. Without it the engine is pure argmax, which self-reinforces through the KV cache and degenerates into repeats (`sampler.h:1-2`). The implementation is zero-alloc in steady state: a bounded min-heap for top-k, single-pass streaming for top-p (EXP-0039), and reusable `pen_mask_`/`pen_val_` arrays.

## Configuration

| field | default | semantics | source |
|---|---|---|---|
| `temp` | 0.8 | `<= 0` ⇒ greedy | `sampler.h:12` |
| `top_k` | 40 | `<= 0` disables | `sampler.h:13` |
| `top_p` | 0.9 | `>= 1` disables | `sampler.h:14` |
| `repeat_penalty` | 1.0 | `== 1.0` disables | `sampler.h:15` |
| `repeat_last_n` | 64 | window considered | `sampler.h:16` |
| `seed` | 0 | `std::mt19937_64` seed, consumed at construction | `sampler.h:17`, `sampler.cpp:9` |

CLI: `--temp`, `--top-k`, `--top-p`, `--repeat-penalty`, `--seed`, `--repeat-last-n` (`run/kata_run.cpp:79-84`). The GGUF's own recommendations are read first from `general.sampling.top_k`, `general.sampling.temp`, `general.sampling.penalty_repeat`, `general.sampling.top_p` (`run/kata_run.cpp:66-70`) and are overridden by flags. The header comment notes the absence of a standard key for top-p (`run/kata_run.cpp:69`).

## Validation (throws, on construct and on every call)

| condition | message | line |
|---|---|---|
| `temp` NaN or Inf | `kata: sampler temperature must be a finite number` | `sampler.cpp:14-16` |
| `top_p` NaN, `<= 0`, or `> 1` | `kata: sampler top_p must be in (0, 1]` | `sampler.cpp:17-19` |
| `repeat_penalty` NaN or `<= 0` | `kata: sampler repeat_penalty must be positive` | `sampler.cpp:20-22` |
| `n_vocab == 0` | `kata: sampler needs a vocabulary` | `sampler.cpp:67` |
| `logits == nullptr` | `kata: sampler logits pointer is null` | `sampler.cpp:47`, `sampler.cpp:68` |
| any logit NaN | `kata: NaN in logits` | `sampler.cpp:80`, `sampler.cpp:84`, `sampler.cpp:102`, `sampler.cpp:106`, `sampler.cpp:131` |

`validate_config()` is called by the constructor (`sampler.cpp:10`) **and** by `sample()` (`sampler.cpp:69`) and `apply_penalty()` (`sampler.cpp:48`), so a config mutated after construction is re-checked on the hot path.

## Penalty

`get_unique_history` (`sampler.h:32-44`) returns `{}` immediately when `repeat_penalty == 1.0f` or history is empty, takes the last `min(history.size(), max(0, repeat_last_n))` tokens, drops `t >= n_vocab`, then sorts + uniques (`sampler.h:41-42`). Applied in place by `apply_penalty` (`sampler.cpp:50-53`) with the asymmetric rule `x > 0 ? x / p : x * p` (`sampler.cpp:52`).

In `sample()` the penalty is **not** applied in place — the logits array is read-only. Penalties go into `pen_val_` guarded by `pen_mask_` (`sampler.cpp:121-126`), read through `get_logit` (`sampler.cpp:129-134`) behind `__builtin_expect(..., 0)` (`sampler.cpp:107`, `sampler.cpp:132`), and `MaskGuard`'s destructor clears exactly the touched mask slots (`sampler.cpp:57-63`). The destructor-based clear is the invariant that keeps the persistent mask array correct across calls; `MaskGuard` is constructed before every early return (`sampler.cpp:99`, `sampler.cpp:127`).

## Selection paths

```mermaid
flowchart TD
  A["sample(logits, n_vocab, history) sampler.cpp:66"] --> B{"temp &lt;= 0"}
  B -->|yes| C{pen_tokens empty}
  C -->|yes| D["linear argmax sampler.cpp:79-90"]
  C -->|no| E["argmax over get_logit sampler.cpp:101-113"]
  B -->|no| F{top_k > 0}
  F -->|yes| G["min-heap of K = min(n_vocab, top_k)<br/>sampler.cpp:138-155"] --> H["softmax /temp, sorted desc sampler.cpp:157-163"]
  H --> I{"top_p &lt; 1: cumulative >= top_p<br/>keep = i+1 sampler.cpp:167-177"}
  I --> J["sample from keep, r = U(0,1) * sum sampler.cpp:179-185"]
  F -->|no| K{top_p >= 1}
  K -->|yes| L["2-pass full-vocab temp sampling<br/>filter diff >= -16 sampler.cpp:197-215"]
  K -->|no| M["heap of 512 + streaming sum<br/>sampler.cpp:219-269"]
  M --> N{keep == 0}
  N -->|yes| O["fallback: full-vocab cand_ + sort sampler.cpp:272-298"]
  N -->|no| P["sample from keep sampler.cpp:261-268"]
```

Heap comparator `min_cmp` is a **min**-heap ordered by `logit` with a lowest-id tie-break (`a.logit > b.logit || (a.logit == b.logit && a.id < b.id)`, `sampler.cpp:71-73`); `std::sort_heap` with the same comparator leaves the candidates descending (`sampler.cpp:155`, `sampler.cpp:245`). Replacement uses the same tie rule so an equal logit with a lower id evicts (`sampler.cpp:149`, `sampler.cpp:239`).

| path | complexity | allocations | notes |
|---|---|---|---|
| greedy, no penalty | O(n_vocab) | 0 | NaN check per element (`sampler.cpp:84`) |
| greedy + penalty | O(n_vocab) | 0 on the hot loop (mask arrays sized once) | `ensure_capacity` grows `pen_mask_`/`pen_val_` to `n_vocab` (`sampler.cpp:25-30`) |
| top-k | O(n_vocab + K log K) | 0 steady state (`heap_.clear()` + `reserve(K)`, `sampler.cpp:139-140`) | exp is computed on K rows only, shifted by `maxv` (`sampler.cpp:157-163`) |
| temp only (`top_k<=0`, `top_p>=1`) | O(2 n_vocab) | 0 | `exp` skipped when `diff < -16` (`sampler.cpp:201`, `sampler.cpp:210`) |
| nucleus, `top_k<=0` | O(n_vocab + 512 log 512) | 0 in the common case | `K_NUC = 512` (`sampler.cpp:219`) |
| nucleus fallback | O(n_vocab) + sort | `cand_` grows to survivors | only when the nucleus needs > 512 tokens (`sampler.cpp:271-298`) |

`get_logit` is called twice per element in the full-vocab paths (sum pass then sampling pass), so `diff >= -16.0f` must be evaluated identically in both (`sampler.cpp:201`/`sampler.cpp:210`, `sampler.cpp:229`/`sampler.cpp:236`) — divergence would bias the sample.

## Numerics

Exponent shift is `heap_[i].logit / cfg_.temp - maxv` with `maxv = max_logit / temp` (`sampler.cpp:157`, `sampler.cpp:160`, `sampler.cpp:194`, `sampler.cpp:200`, `sampler.cpp:228`, `sampler.cpp:252`); `temp` is never zero on these paths (`sampler.cpp:76` diverts `temp <= 0`). Probabilities accumulate in `double` (`sampler.cpp:158`, `sampler.cpp:223`) while `exp` is `float`. `sum <= 0.0` returns the top candidate (`sampler.cpp:164`); `total_sum <= 0.0` returns `0` in the pure-temp path (`sampler.cpp:203`) and the heap top in the nucleus path (`sampler.cpp:247`). The `-16.0f` cutoff drops probabilities below ~1e-7 of the max, so top-p can require more than 512 candidates, and that is the documented reason for the fallback (`sampler.cpp:271`).

The top-p cut uses `acc / sum >= top_p` inside the top-k path, where `sum` is the K-candidate total (`sampler.cpp:171`), while the nucleus path compares against the whole-vocab `total_sum` (`sampler.cpp:255`, `sampler.cpp:287`). Top-k normalises over K, not the vocabulary.

## Determinism

`rng_` is `std::mt19937_64` seeded from `cfg.seed` at construction (`sampler.h:9`, `sampler.h:36`); `dist_01_` is a shared `mutable` `uniform_real_distribution<double>(0,1)` (`sampler.h:37`). One `Sampler` is therefore **stateful and not thread-safe**: successive `sample()` calls advance the stream, so identical configs with the same seed replay only if the call sequence is identical. `seed = 0` is a valid (non-random) seed.

## Invariants

1. `apply_penalty` mutates the caller's logits; `sample` must not (`sampler.cpp:50-53` vs `sampler.cpp:121-134` plus `MaskGuard`).
2. Every `pen_mask_` slot set must be cleared: `MaskGuard` is the only owner (`sampler.cpp:57-63`), and its `tokens` reference must outlive it — `pen_tokens` is a local declared before the guard (`sampler.cpp:94`, `sampler.cpp:99`; `sampler.cpp:117`, `sampler.cpp:127`).
3. `pen_val_`/`pen_mask_` must be sized `>= n_vocab` before indexed use; `ensure_capacity` is called on both penalty paths (`sampler.cpp:93`, `sampler.cpp:120`).
4. The heap must be built with `min_cmp` and read in the same order; `sort_heap(min_cmp)` produces descending order, which the cumulative loops at `sampler.cpp:169-176`, `sampler.cpp:181-184`, `sampler.cpp:251-259` depend on.
5. `top_p == 1.0` must keep the pure-temperature branch (`sampler.cpp:197`) and skip the K-cumulative branch (`sampler.cpp:167`); `top_p` is validated to `(0, 1]` (`sampler.cpp:17`).
6. `temp <= 0` and `top_k == 0` are the greedy / full-nucleus boundaries — do not treat them as "unset".
7. `history` is the full token sequence, not a window; the window is applied inside `get_unique_history` (`sampler.h:23`, impl `sampler.cpp:32-44`).

**What to update when you change this:** the defaults in `sampler.h:11-18`, every row of the validation table (`sampler.cpp:13-23`, `sampler.h:47`, `sampler.cpp:67-68`), the branch layout of `sample()` (`sampler.cpp:66-299`), `K_NUC` (`sampler.cpp:219`), the `-16.0f` cutoff, and the CLI flag list at `run/kata_run.cpp:79-84`.
