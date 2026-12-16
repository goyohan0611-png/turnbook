# Librarian save redesign (round 5 direction)

Decided 2026-11-11 by the user and the coordinator. Applies from round 5 on. Round 4b finishes
under the old design and becomes the baseline.

## Why change

- Recall is in good shape (round 3: recall@1 93.3% unseen, 87.0% old_heldout). Keep the approach.
- Save has stalled: round 3 scored 99.3% on train but 59.5% on the real probe; round 4 gave no
  gain. More data of the same kind did not fix it. The causes are the task framing and the labels,
  not model size:
  1. The 4-way pair label mixes three different decisions.
  2. Structural labels ("same dialogue = same_task", "other topic = unrelated") teach the rule, not
     the meaning.
  3. `newer_value` is rare in real talk (7 found in ~70k Korean dialogues), so small error rates
     produce more false hits than true ones.
  4. Sweeping 3 candidates x 2 inits costs 12+ hours per round.

## New design

| Item | Before | From round 5 |
|---|---|---|
| Save decision | one 4-way label per pair | three separate decisions (below) |
| Labels | structural rules | meaning labels from a large model on real text; AI Hub stays local with rules |
| Test set | rule-made dev sets | one fixed, hand-checked EN+KO gold set reused every round |
| When wrong | threshold caution | never delete; mark `superseded`, reversible, only when confident |
| Success | 4-way accuracy | product metrics: LongMemEval answer accuracy, packet tokens, false-supersession rate |

### Three decisions

1. **Related?** (was same_task / unrelated) - reuse the recall relevance output `logits[0]`. No new
   head, no new training target. Pick a threshold on the gold set.
2. **Throwaway?** - a property of ONE unit, not a pair. Single-input binary output (greeting, ack,
   thanks, empty or refused reply, superseded error-retry).
3. **Supersedes?** (was newer_value) - binary, asked only for pairs that decision 1 calls related.
   Same entity AND same attribute, new value explicitly replaces the old one.

One model and one int8 ONNX file stay. Output layout may change (e.g. relevance, throwaway,
supersedes); record it in export.json and keep the product reader compatible or versioned.

### Labels

- Real text (WildChat, Taskmaster, coding traces): a large model reads the text and labels by
  meaning. Keep the Codex call budget per round (about 300 calls, batched).
- AI Hub: never leaves the PC. Local rules only; no Codex, no raw text in git.
- Synthetic round-3 data: replay share only, never the majority of a rare class.

### Gold set

- A few hundred items, English and Korean (and Korean with English terms), all three decisions,
  each item checked by a second independent pass (large model plus spot human-readable rationale).
- Built once from sources and time slices not used for training. Frozen. Used for selection
  thresholds only through a held-back half; the other half is report-only.
- LongMemEval, LoCoMo, HELD_OUT and probe stay evaluation-only, as before.

### Safety

- Supersession never deletes. It writes a reversible `superseded` mark; recall can still return the
  old value with its date.
- Threshold chosen for precision first (target: no false supersession on the gold selection half).

### Process

1. Build the gold set first.
2. Small pilot: split design vs the round 4b 4-way model, same data budget, compared on the gold
   set and the real held-outs. If the split design does not win, keep the 4-way design.
3. If it wins: full training with ONE recipe (the round 4b winner, unless the 4b test report says
   otherwise), not a 6-way sweep.
4. Overfitting check on a brand-new held-out (new source or time slice) every round.
5. Wire into the product, then LongMemEval 500 as the final check.

Loop after that: train -> find the weakest cell (decision x language x source) -> targeted real
data -> evaluate in three tiers -> fresh-data overfitting check -> repeat.

## Export (found after round4b)

Plain `quantize_dynamic(QInt8)` cost the round4b model 11 points on
selection dev (FP32 0.778 -> int8 0.666). Same model, same dev, other settings:

| int8 setting | selection dev |
|---|---:|
| QInt8, per-tensor (round2-4b export) | 0.666 |
| QInt8, per_channel | 0.762 |
| QUInt8, per_channel, reduce_range | 0.792 |

Size stays 113 MB. Round 5 exports with QUInt8 + per_channel + reduce_range,
and every round reports FP32 and int8 side by side on the same split.
