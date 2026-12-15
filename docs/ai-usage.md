# How we used AI in this project

We are three students building a detector for empty shelf space. This page says, in plain words, which AI tool we
used, what it helped with, what we did ourselves, and how we made sure we could trust the results.

## The short version

- **Tool:** Claude Code (by Anthropic), a coding assistant we talk to in the terminal or in VS Code.
- **What it helped with:** writing first drafts of code, finding bugs, running long setup steps, and tidying our
  documents.
- **What stayed ours:** the question we ask, who the results are for, how we test the models, what we expected before
  we saw results, and what we conclude. The proposal (`docs/proposal.md`) states our expectations before any result
  existed.
- **Our main rule:** *AI can draft, but we check.* Nothing went into the project until we had run it and understood
  it.

## What we used it for

| Kind of help | Examples from this project |
|---|---|
| First drafts of code | splitting the data without leaks, tile baselines, training scripts for the detectors, the shared scorer, the demo website |
| Debugging and running | seed options, job queues, setting up the environment (`make requirements`, `make data`, `make weights`) |
| Analysis notebooks | the validation, interpretability and ablation notebook |
| Documents | the data README, the experiment log, the project README, shortening the report, slides, this page |

## How we made sure we could trust it

1. **We ran and read the code.** AI-written code ran on the real data before it was committed.
2. **No numbers from the AI.** Every number in the report comes from a script and a CSV file in `reports/`. Each run
   is listed in `experiments/README.md` (E1–E24).
3. **We tested the new scoring code against something we already knew:**
   - our scorer matches Ultralytics `val()` to within 0.0006 mAP50-95;
   - the seed scorer reproduces the seed-0 validation numbers;
   - `final_eval.py` reproduced the validation table before we ran it once on test and the lab shelf;
   - `interpret.py` uses the same photos and 124 detections as the notebook.
4. **We looked at the test set once.** Test and the lab shelf were scored on 2026-12-14, after every choice was made
   on validation.
5. **We made the decisions.** For example: the near-duplicate thresholds (read from a figure), which models to
   compare, and the rule that recall should stay within 5 points across lighting groups.

Commits written with Claude Code carry a `Co-Authored-By: Claude` line: `fa7f9f3`, `0475e59`, `82caf56`, `d8d3020`,
`8076996`, `13c83f6`. Some other work was also done with Claude Code without that line in its commit.

## Tips: ways to use AI well on a project like this

These are suggestions for students (including us next time).

**Good ways to use it**
- **Ask it to explain.** "What does a perceptual hash do, and why does it help find duplicate photos?" Then check the
  answer against the paper or the docs.
- **Ask for a first draft, then read every line.** If you can't explain a line to a teammate, rewrite it or ask what
  it does before committing.
- **Use it as a debugging partner.** Paste the error, say what you already tried, and ask for likely causes.
- **Ask it to review your work.** "What could be wrong with this split?" is a good question; "is my result good?" is
  not, because the answer should come from your numbers.
- **Ask it to check your writing.** Shorter sentences, plain words, a clearer order. Keep your own claims.

**Habits that keep you safe**
- **Test new code on something you already know the answer to**, like we did with the scorer and `val()`.
- **Never copy a number from a chat.** Run the script, save the file, cite the file.
- **Decide first, then ask.** Write your question and expectations before you see results (our proposal did this).
- **Check references yourself.** AI can invent paper titles and links; open each one.
- **Don't paste private data** (emails, keys, other people's details) into any AI tool.
- **Log it as you go.** One line per session: date, tool, what you asked, what you kept. It takes a minute and saves
  an argument later.

## Before we submit

- [ ] The AI-use statement in `reports/final_report.md` and section 11 of `docs/proposal.md` match this page.
