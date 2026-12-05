---
name: verify-rules7-state
description: "Formally check the rules7 position walk in run_state_machine: a 卖点 sell only happens when G1 has not already been seen in that trade, and a 回落 sell only happens after the fill bar. Use when a change touches src/etf_daily/lib/rules7.py, the buy/sell/G1 masks, or the checklist action 买/卖/持有/观望."
---

# Verify the rules7 state machine

`run_state_machine` in `src/etf_daily/lib/rules7.py` walks every bar and is what the checklist's action (买 / 卖 / 持有 / 观望) is replayed from. A test covers the cases someone wrote. This check runs the function on every buy, sell, and G1 mask up to a bound.

## Property

A 卖点 sell happens only when G1 has not already been seen on a later bar of that same trade, and a 回落 sell happens only after the fill bar.

Harm: the checklist can tell the user to sell on a rail touch that G1 was supposed to hold through, or to trail-stop on the fill bar before a peak exists. The pages do not send orders. A person can still trade from the checklist.

## Tool

The checker is `python3 .cursor/skills/verify-rules7-state/scripts/check_state_machine.py`. It imports `run_state_machine` and executes it. No extra package. Python 3.12, pandas, and numpy are already required by this repo.

TLA+ would check a separate model of the walk, not this function. CrossHair does not execute this pandas loop. The question is whether this function's outputs hold for the masks in the bound, so the checker calls the function.

## When to run

Run it when a diff touches `src/etf_daily/lib/rules7.py`, especially `run_state_machine`, or changes the buy, sell, G1, or trail inputs that function receives. A pass on an untouched file does not cover a change to `classify` or to the HTML scan.

If `git diff 9a5fdd0c91d284e577a1f2754e56c807d08ca3a1 -- src/etf_daily/lib/rules7.py` is non-empty, read the function before trusting the result. The checker can still be green while its sentence no longer matches the code.

## How to run

From the repo root:

```bash
python3 .cursor/skills/verify-rules7-state/scripts/check_state_machine.py
```

Exit 0 prints one `PASS` line and the case count. Exit 1 prints `FAIL` and the first broken case: `n`, close shape, trail, and the buy, sell, and G1 bar indexes, plus the property sentence. That first case is the shortest exhaustive one, because lengths run from 1 upward.

A real bug is a `FAIL` whose bar sequence is inside the bound and whose sentence still matches the code you just read. A modeling error is a `FAIL`, or a vacuous `PASS`, after the code changed the meaning of G1 or of the fill bar and the checker was not updated. Do not edit product code to silence the checker. Update the checker only when the product change was intended, then move the sync commit below forward only after you have confirmed the new checker describes the function at that commit.

## Coverage

- Sync commit: `9a5fdd0c91d284e577a1f2754e56c807d08ca3a1`
- File: `src/etf_daily/lib/rules7.py`
- Function: `run_state_machine`
- At generation, that file matched the sync commit (it was not in the dirty worktree).

Checked for every buy/sell/G1 bit mask at n = 1, 2, 3, and 4, and for 64 samples at each n from 5 through 8 (seed `20261108`):

- Each finished trade is ordered and does not overlap the previous trade.
- `why` is `卖点` or `回落`.
- A `卖点` trade, and a last-bar action of `卖` with why `卖点`, has G1 false on every bar strictly after the buy bar through the sell bar. G1 on the buy bar itself does not count: the walk sets `in_trend` only on later bars of the open trade, and it stays set until the trade ends.
- A `回落` trade sells at least two bars after the buy. The fill is the next bar (`fill = buy index + 1`), and the trail comparison in the code requires `i > fill`.
- The last action is one of 买, 卖, 持有, 观望, and the equity series has one value per close.

Closes are a flat 10, and the same path with the last bar set to 8 so a 10% trail can fire. Trails are `None` and `0.10`.

## What a pass does not cover

The bound is the model. Masks longer than 8 bars, trails other than none and 0.10, and closes other than the two shapes above are outside it. The sample slice at n = 5..8 is not every mask.

Not covered: `classify`, `buy_sell_masks`, `resolve_spec`, the HTML scan in `scan_rules7_checklist.py`, costs, Calmar, and any path that never calls `run_state_machine`. The walk is single-threaded. This check says nothing about two checklists running at once.

`in_trend` is sticky inside one trade. A G1 true on any bar after the buy suppresses later `卖点` sells until the position closes. The checker encodes that stickiness. If a change makes G1 apply only on the signal bar, the checker is stale until someone updates it on purpose.

## What the broken form looked like

Removing `not in_trend` from the `卖点` branch, so a sell mask fires even after G1, fails this check. The short case is n = 2, flat close, trail none or 0.10, buy on bar 0, G1 and sell on bar 1. The last action is `卖` / `卖点` while G1 was already seen. Restore that condition and the same command passes again. Do not keep that edit.
