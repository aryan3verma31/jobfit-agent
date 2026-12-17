# Walkthrough - what this project does and how to talk about it

Read this once before any interview. It is written so you can explain it in your
own words, not repeat it.

## The one-line version

"I built a small AI agent that reads a job post and my CV, works out which
skills match, tells me honestly what is missing, and drafts application bullets
from the skills I actually have."

## What it actually does, step by step

1. You give it two files: a job post and your CV.
2. It reads both.
3. It breaks the job post into separate requirement lines.
4. It checks each skill the job asks for against your CV, word by word, and
   splits them into "matched" and "missing".
5. It writes three bullets using only the matched skills, and it writes out the
   missing ones as "not claimed" so you never send a claim you cannot back up.
6. It stops and prints the report.

## Why it is an "agent" and not just a script

A script runs fixed steps. Here, a language model decides what to do next: it
writes a thought, picks a tool, and the program runs that tool and feeds the
result back. That loop, Thought -> Action -> Observation, is what the Hugging
Face Agents Course calls an agent. The model never touches your files itself; it
can only ask for a tool, and the program decides what happens.

## The four tools, and why they are separate

- `load_documents` - reads the two files.
- `extract_requirements` - pulls requirement lines out of the job post.
- `skill_gap` - compares both and returns matched, missing and a coverage number.
- `draft_bullets` - writes the three bullets.

They are separate because a small tool with one job is easy to test and easy to
debug. When the output is wrong you know exactly which tool to look at.

## The two models

- `MockLLM` is a fake model that always makes the same four moves. It exists so
  the loop can be tested with no network, no token and no cost. The self-test
  uses it.
- `HFLLM` is a real chat model from Hugging Face. You give it a free token and it
  drives the same loop. The prompt asks for `Thought:` / `Action:` /
  `Action Input:` lines instead of the model's built-in tool calling, so it works
  with any chat model.

## What to say if they ask "what was hard"

"The loop was easy. The hard part was the model going off-format. It would write
a paragraph instead of an Action line, or send broken JSON, and the program would
crash. So I made every mistake a message the model sees: unknown tool, bad JSON,
missing file all come back as text it can fix on the next turn. That is why there
is a step limit too, so a confused model cannot loop forever."

## What to say if they ask "what is it bad at"

"It matches words, not meaning. If a job says 'built a search engine' my tool
does not know that means retrieval. And it scores coverage, not quality - a CV
can hit every keyword and still be a bad fit. The next thing I would add is an
embedding-based match and a small eval set of real job posts."

## Honest limits, said plainly

- The skill list is hand-written, about 14 skills. It is not a model.
- The bullets are templates with a CV-backed line per skill.
- The coverage percentage is a rough signal for you, not a number to show an
  employer.
