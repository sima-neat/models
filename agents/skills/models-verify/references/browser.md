# Browser review

How to read what `scripts/verify.py browser` leaves behind, and how to judge it. The
[six criteria](../../../references/verification.md#4-inspect-what-the-browser-shows) are
defined once, in the verification guide.

## Setup

The command needs the [development environment](../../../../docs/local-development.md) active,
and these once per checkout:

```bash
npm ci --prefix website
npx --prefix website playwright install chromium
```

It builds the portal for each audience and serves it with `preview.py`. It reads no registry.

## What the command decides

- **Which pages.** It compares the working tree, untracked files included, with the merge base,
  and prints each page with the paths that reach it. A path it cannot map reaches every page,
  so it captures one page of each kind. If a page you changed is missing from the list, add its
  path to `affected_pages` in `scripts/verify.py`.
- **What a rule can prove.** Each row label, required metric, unit, direction, and baseline
  difference matches `model.yaml` and `datasets/`. No asset fails, no cell leaves the accuracy
  table or a detail card, and the page never scrolls sideways. Text anywhere else, such as the
  headline figures, is yours to check.
- **What you must see.** A `capture` page has screenshots. A `check` page passed the same
  checks and has the same tasks, components, download rule, and accuracy rows as a captured page.

| Line | What to do |
|---|---|
| `FAIL` | Fix the cause, or show that [the target branch has it too](#a-fault-the-target-branch-has-too). When the check itself is wrong, correct it with a test that shows why. |
| `NOTE` | Report what it names under `Not verified`. |
| `REMOVED` | A measured baseline is gone. Give the reason under `removals` in `review.json`, or restore it. |

## What to look at

Each page has a folder under `customer/` and `developer/`:

| File | Shows |
|---|---|
| `<width>-<theme>.png` | the whole page |
| `<width>-<theme>-accuracy.png` | the Accuracy section at full size |
| `390-dark-open.png`, `1440-light-open.png` | the page with every detail row open |

Start with the section the change touches, at all three widths. Then read the whole page once
as a visitor who has never seen the repository. Compare each changed row, card, or heading with
its unchanged siblings. A tall capture shrinks when you open it, so crop it until you can read
its smallest text. When a capture raises a question, open the page in
[the preview](../../../../artifact-browser/README.md#run-the-browser-locally) and try it.

## Record the review

Fill in `review.json`. `result` is `pass`, `fail`, `not verified`, or `not applicable`. Each
needs its own observation. The review command accepts a pass, a criterion that does not apply,
and a fail the target branch has too. `names`, `layout`, and `design` apply to every page:

```json
"names": {
  "result": "pass",
  "observation": "Nemotron 320 ms lists FLEURS English, LibriSpeech, and FLEURS Japanese. The two FLEURS rows follow one pattern."
}
```

An observation names the page and what is on it. Someone who opens the same capture can then
agree or disagree. "Looks good" gives them nothing to check.

### A fault the target branch has too

Check out the target branch in a separate worktree, open the same page in
[its preview](../../../../artifact-browser/README.md#run-the-browser-locally) at the same width
and theme, and look for the same fault. When it is there, keep the `fail` and write what you saw
there in `on_target`, or beside the check under `failed_checks_on_target`. When it is not, the
change caused it, so fix it.

A capture goes stale when a file its pages read changes. Commit freely, because committing the
same content keeps the review valid.
