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
- **What a rule can prove.** Each dataset row label, required metric in the four visible
  table columns (plus any overflow required metrics in Evaluation details when the developer
  view renders it), display unit, direction, and signed baseline difference format matches
  `model.yaml` and `datasets/`. No asset fails, no cell leaves the accuracy table or a detail
  card, and the page never scrolls sideways. Arithmetic accuracy of baseline differences and
  text anywhere else, such as the headline figures, are yours to check.
- **What you must see.** A `capture` page has screenshots. A `check` page passed the same
  checks and has the same tasks, components, download rule, and accuracy rows as a captured page.

| Line | What to do |
|---|---|
| `FAIL` | Fix the cause, or show that [the target branch has it too](#a-fault-the-target-branch-has-too). When the check itself is wrong, correct it with a test that shows why. |
| `NOTE` | Report what it names under `Not verified`. |
| `REMOVED` | A measured baseline is gone. Give the reason in the top `CAUTION` banner (and `Details`), or restore it. |

## What to look at

Each page has a folder under `customer/` and `developer/` (guides under `docs/` appear only
under `developer/`, because only the developer view links them):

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

## Say what you saw

For each criterion, name the page and what is on it, so someone who opens the same capture can
agree or disagree. "Looks good" gives them nothing to check. For `names`, for example:

> Nemotron 320 ms lists FLEURS English, LibriSpeech, and FLEURS Japanese. The two FLEURS rows
> follow one pattern.

`names`, `layout`, and `design` apply to every page. When you edit a file a page reads after
the captures, take them again.

### A fault the target branch has too

Check out the target branch in a separate worktree, open the same page in
[its preview](../../../../artifact-browser/README.md#run-the-browser-locally) at the same width
and theme, and look for the same fault. When it is there, report it in the top `CAUTION` banner
(or under `## Not verified` when no high risk applies) with what you saw on the target branch.
When it is not, the change caused it, so fix it.
