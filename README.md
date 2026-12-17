# JobFit Agent

A small tool-using LLM agent that reads a job post and a CV, scores the match,
lists the skills the CV does **not** show, and drafts three application bullets
from the matched skills only.

Built from scratch while working through **Unit 1 of the [Hugging Face Agents
Course](https://huggingface.co/learn/agents-course)** (agents, messages, tools,
and the Thought -> Action -> Observation loop). No agent framework, one file,
readable in one sitting.

## What it does

Given `data/sample_job.txt` and `data/cv.txt`, the agent runs a loop:

1. `load_documents` - read the job post and the CV.
2. `extract_requirements` - split the job post into requirement lines.
3. `skill_gap` - compare both documents and return coverage, matched and
   missing skills.
4. `draft_bullets` - write three bullets from the matched skills, and say out
   loud what it is **not** claiming.

Then it stops and prints a final answer.

```
=== self-test ===
PASS  documents loaded
PASS  requirements extracted
PASS  skills compared
PASS  coverage is a percentage
PASS  final answer produced
matched: python, sql, machine learning, rag, langchain, pandas, git
missing: llm, nlp, api, docker, cloud, streamlit
coverage: 53.8%
```

That run is honest about what the CV does not show: the sample job asks for LLM,
NLP and Streamlit work and the CV has none of those words, so they land in
`missing` and never in the bullets.

## How the loop works

The agent never runs tools on its own. The model writes text; the loop reads it.

```
system prompt + task
        |
        v
   model reply  --->  "Final Answer: ..."  --->  stop, return the answer
        |
        +-->  "Thought: ...  Action: skill_gap  Action Input: {}"
                     |
                     v
              run the tool, append "Observation: <output>"
                     |
                     +--> back to the model, one step later
```

Three design choices worth knowing:

- **Text protocol instead of native tool calling.** The model is asked for
  `Thought:` / `Action:` / `Action Input:` lines. That works with any chat model,
  including ones with no tool-calling API.
- **`MockLLM` for tests.** A scripted stand-in model walks the same loop, so
  `--selftest` runs with no network, no token and no cost. The loop is what is
  being tested, not the model.
- **A tool error becomes an observation.** A bad tool name, broken JSON or a
  missing file is fed back to the model as text so it can correct itself instead
  of crashing the program.

## Files

```
jobfit_agent.py     the agent, the tools and both LLM backends
data/sample_job.txt a real-shaped AI/ML internship post
data/cv.txt         the CV the agent reads
```

## Run it

No model needed, no network:

```bash
python3 jobfit_agent.py --selftest
```

With a real model (free Hugging Face account):

```bash
pip install huggingface_hub
export HF_TOKEN=hf_xxxxxxxx        # https://huggingface.co/settings/tokens
export HF_MODEL=Qwen/Qwen2.5-7B-Instruct   # any chat model your account can call
python3 jobfit_agent.py --job data/sample_job.txt --cv data/cv.txt
```

`HF_MODEL` has to name a chat model your account can actually call through the
Inference API. Model availability changes; check
<https://huggingface.co/models?inference_provider=all> and pass one you can use.

## Limits

- The skill list in `SKILLS` is hand-written. It matches words, not meaning, so
  it misses paraphrases ("built a search engine" is not "RAG").
- It scores coverage, not quality. A CV can tick every box and still be a bad
  fit.
- The bullets are templates with the skill slotted in. With a real model the
  wording improves; the honesty rule (only claim what the CV shows) is in the
  prompt and in the tool, not in a guarantee.

## What I learned

- An agent is a loop plus tools, not a model. The model only writes text; the
  program decides what is real by running the tool and feeding back the result.
- Tool descriptions are part of the prompt. If the description is vague the
  model picks the wrong tool.
- Small, single-purpose tools with JSON arguments are easier to debug than one
  big tool with many flags.
- A mock model makes the loop testable, which is the only way to know the agent
  works when the model is the part you cannot control.
