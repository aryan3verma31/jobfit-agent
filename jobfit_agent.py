#!/usr/bin/env python3
"""
JobFit Agent - a small tool-using agent built from scratch.

Written while working through Unit 1 of the Hugging Face Agents Course
(agents, messages, tools, and the Thought -> Action -> Observation loop).

What it does
------------
Reads a job description and a CV, then, in a loop:
  1. loads both documents,
  2. pulls out the requirement lines from the job post,
  3. compares them with the CV and reports what matches and what is missing,
  4. drafts three honest application bullets from the matched skills only.
It stops when it can write a final answer.

Two LLM backends
----------------
  MockLLM  scripted and deterministic, no network. Used by --selftest.
  HFLLM    any chat model on the Hugging Face Inference API. Needs HF_TOKEN.

Usage
-----
  python3 jobfit_agent.py --job data/sample_job.txt --cv data/cv.txt --selftest
  HF_TOKEN=hf_xxx python3 jobfit_agent.py --job data/sample_job.txt --cv data/cv.txt

The model is text-driven on purpose: it asks for "Action:" and "Action Input:"
lines, so the same loop works with any chat model, whether or not it supports
native tool calling.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Callable

# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

# Skills we look for in a job post, with the words a CV might use for the same
# skill. Small and hand-written on purpose: easy to read, easy to extend.
SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "sql": ["sql", "mysql", "postgres", "sqlite"],
    "machine learning": ["machine learning", "ml ", "scikit", "sklearn"],
    "deep learning": ["deep learning", "neural network", "pytorch", "tensorflow"],
    "llm": ["llm", "large language model", "language model"],
    "rag": ["rag", "retrieval augmented", "retrieval-augmented", "vector database", "embedding"],
    "langchain": ["langchain"],
    "nlp": ["nlp", "natural language processing", "spacy", "nltk"],
    "pandas": ["pandas", "numpy"],
    "api": ["api", "rest", "fastapi", "flask"],
    "docker": ["docker", "container"],
    "git": ["git", "github"],
    "cloud": ["aws", "azure", "gcp", "cloud"],
    "streamlit": ["streamlit", "gradio", "dashboard"],
}


# How skill names are printed in the draft bullets.
DISPLAY: dict[str, str] = {"sql": "SQL", "nlp": "NLP", "llm": "LLM", "rag": "RAG", "api": "API"}


# One honest, CV-backed line per skill, used when drafting bullets. Anything
# not listed here falls back to a neutral line instead of an invented claim.
PROJECT_HINTS: dict[str, str] = {    "python": "the language behind the Knowledge Village Assistant and XRD-MAT",
    "sql": "MySQL and SQL queries across coursework and data work",
    "machine learning": "scikit-learn work in coursework and the IIT Indore internship",
    "deep learning": "neural network coursework",
    "llm": "the Knowledge Village Assistant passes retrieved text to an LLM",
    "rag": "the Knowledge Village Assistant retrieval pipeline (chunking, embeddings, context)",
    "langchain": "the Knowledge Village Assistant and the multi-agent project",
    "nlp": "text handling inside the Knowledge Village Assistant",
    "pandas": "data cleaning and analysis work",
    "api": "Python services in the IIT Indore internship",
    "docker": "containerised local runs",
    "git": "every project is versioned on GitHub",
    "cloud": "deployment on Netlify and Supabase for AcadNova",
    "streamlit": "small internal tools",
}


@dataclass
class Tool:
    """A tool the agent is allowed to call."""

    name: str
    description: str
    func: Callable[..., str]
    arguments: dict[str, str] = field(default_factory=dict)

    def __call__(self, **kwargs) -> str:
        return self.func(**kwargs)

    def spec(self) -> str:
        args = ", ".join(f'"{k}": {v}' for k, v in self.arguments.items()) or "none"
        return f"- {self.name}({args}): {self.description}"


class Context:
    """State the tools share: the loaded documents and the last analysis."""

    def __init__(self) -> None:
        self.job_text = ""
        self.cv_text = ""
        self.requirements: list[str] = []
        self.matched: list[str] = []
        self.missing: list[str] = []
        self.coverage = 0.0

    # --- tool implementations -------------------------------------------

    def load_documents(self, job_path: str, cv_path: str) -> str:
        self.job_text = _read(job_path)
        self.cv_text = _read(cv_path)
        return (
            f"Loaded job post ({len(self.job_text)} chars) and CV "
            f"({len(self.cv_text)} chars)."
        )

    def extract_requirements(self) -> str:
        if not self.job_text:
            return "Error: no job post loaded. Call load_documents first."
        lines = []
        for raw in self.job_text.splitlines():
            line = raw.strip(" \t-*•")
            if not line or line.endswith(":"):
                continue
            if len(line.split()) < 3:
                continue
            lines.append(line)
        self.requirements = lines
        return "Requirements found:\n" + "\n".join(f"- {r}" for r in lines)

    def skill_gap(self) -> str:
        if not self.job_text or not self.cv_text:
            return "Error: call load_documents first."
        haystack = (self.job_text + " " + self.cv_text).lower()
        job_lower = self.job_text.lower()
        cv_lower = self.cv_text.lower()
        matched, missing = [], []
        for skill, aliases in SKILLS.items():
            wanted = any(a in job_lower for a in aliases)
            if not wanted:
                continue
            have = any(a in cv_lower for a in aliases)
            (matched if have else missing).append(skill)
        self.matched, self.missing = matched, missing
        total = len(matched) + len(missing)
        self.coverage = round(100.0 * len(matched) / total, 1) if total else 0.0
        return json.dumps(
            {
                "coverage_percent": self.coverage,
                "matched": matched,
                "missing": missing,
                "total_skills_asked": total,
            },
            indent=2,
        )

    def draft_bullets(self) -> str:
        if not self.matched:
            return "Error: run skill_gap first."
        bullets = []
        for skill in self.matched[:3]:
            hint = PROJECT_HINTS.get(skill, "used on a listed project")
            bullets.append(f"- {DISPLAY.get(skill, skill.title())}: {hint}.")
        note = ""
        if self.missing:
            note = (
                "\nNot claimed, because the CV does not show them: "
                + ", ".join(self.missing)
                + "."
            )
        return "Draft bullets (only claims the CV supports):\n" + "\n".join(bullets) + note


def _read(path: str) -> str:
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


# --------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------


class MockLLM:
    """Deterministic stand-in for a real model, so the loop can be tested."""

    name = "mock"

    def chat(self, messages: list[dict]) -> str:
        transcript = "\n".join(m["content"] for m in messages)
        observations = transcript.count("Observation:")
        job = _first(r"--job (\S+)", transcript) or "data/sample_job.txt"
        cv = _first(r"--cv (\S+)", transcript) or "data/cv.txt"
        steps = [
            f'Thought: I should load the two documents first.\n'
            f'Action: load_documents\n'
            f'Action Input: {{"job_path": "{job}", "cv_path": "{cv}"}}',
            "Thought: Now I can pull the requirements out of the job post.\n"
            "Action: extract_requirements\n"
            "Action Input: {}",
            "Thought: Next I compare them against the CV.\n"
            "Action: skill_gap\n"
            "Action Input: {}",
            "Thought: I have the gaps, so I can draft the bullets.\n"
            "Action: draft_bullets\n"
            "Action Input: {}",
        ]
        if observations < len(steps):
            return steps[observations]
        return (
            "Thought: I have everything I need.\n"
            "Final Answer: Fit report ready. See the tool output above for the "
            "coverage number, the matched skills and the honest gaps."
        )


class HFLLM:
    """Any chat model on the Hugging Face Inference API (free tier works)."""

    def __init__(self, model: str, token: str) -> None:
        from huggingface_hub import InferenceClient  # imported lazily

        self.name = model
        self.client = InferenceClient(model=model, token=token)

    def chat(self, messages: list[dict]) -> str:
        result = self.client.chat_completion(
            messages=messages, max_tokens=400, temperature=0.2
        )
        return result.choices[0].message.content or ""


def _first(pattern: str, text: str) -> str | None:
    match = re.search(pattern, text)
    return match.group(1) if match else None


# --------------------------------------------------------------------------
# The agent loop
# --------------------------------------------------------------------------

SYSTEM_PROMPT = """You are JobFit, a careful assistant that helps one candidate
check a job post against their CV.

You work in a loop. On every turn reply with exactly one of these two shapes.

Shape 1, to use a tool:
Thought: <one short sentence about what you need>
Action: <tool name>
Action Input: <JSON object with the tool's arguments>

Shape 2, when you are done:
Thought: <one short sentence>
Final Answer: <your answer for the candidate>

Rules:
- Use one tool per turn and wait for the Observation before the next step.
- Never invent a skill the CV does not show. Missing skills are reported, not claimed.
- Keep the final answer short and specific.

Tools:
"""


class Agent:
    def __init__(self, llm, tools: list[Tool], max_steps: int = 6, verbose: bool = True):
        self.llm = llm
        self.tools = {tool.name: tool for tool in tools}
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, task: str) -> str:
        system = SYSTEM_PROMPT + "\n".join(t.spec() for t in self.tools.values())
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": task},
        ]
        for step in range(1, self.max_steps + 1):
            reply = self.llm.chat(messages).strip()
            if self.verbose:
                print(f"\n--- step {step} ---\n{reply}")
            messages.append({"role": "assistant", "content": reply})

            if "Final Answer:" in reply:
                return reply.split("Final Answer:", 1)[1].strip()

            name = _first(r"Action:\s*([a-zA-Z_]+)", reply)
            raw_input = _first(r"Action Input:\s*(\{.*\})", reply)
            if not name:
                observation = "Error: no Action line found. Use Action: <tool>."
            elif name not in self.tools:
                observation = f"Error: unknown tool {name!r}. Available: {', '.join(self.tools)}."
            else:
                try:
                    kwargs = json.loads(raw_input) if raw_input else {}
                except json.JSONDecodeError as exc:
                    kwargs = None
                    observation = f"Error: Action Input was not valid JSON ({exc})."
                if kwargs is not None:
                    try:
                        observation = self.tools[name](**kwargs)
                    except Exception as exc:  # a tool error is data, not a crash
                        observation = f"Error: {exc}"
            if self.verbose:
                print(f"Observation: {observation}")
            messages.append({"role": "user", "content": f"Observation: {observation}"})
        return "Stopped: ran out of steps without a final answer."


# --------------------------------------------------------------------------
# Wiring
# --------------------------------------------------------------------------


def build_agent(llm, ctx: Context, verbose: bool = True) -> Agent:
    tools = [
        Tool(
            "load_documents",
            "Read the job post and the CV from disk.",
            ctx.load_documents,
            {"job_path": "str", "cv_path": "str"},
        ),
        Tool(
            "extract_requirements",
            "Split the loaded job post into requirement lines.",
            ctx.extract_requirements,
        ),
        Tool(
            "skill_gap",
            "Compare the loaded documents and return coverage, matched and missing skills.",
            ctx.skill_gap,
        ),
        Tool(
            "draft_bullets",
            "Draft three application bullets using only the matched skills.",
            ctx.draft_bullets,
        ),
    ]
    return Agent(llm, tools, verbose=verbose)


def selftest(job: str, cv: str) -> int:
    ctx = Context()
    agent = build_agent(MockLLM(), ctx)
    answer = agent.run(
        f"Check this job post against this CV.\n--job {job} --cv {cv}"
    )
    checks = {
        "documents loaded": bool(ctx.job_text and ctx.cv_text),
        "requirements extracted": len(ctx.requirements) >= 3,
        "skills compared": bool(ctx.matched or ctx.missing),
        "coverage is a percentage": 0.0 <= ctx.coverage <= 100.0,
        "final answer produced": bool(answer),
    }
    print("\n=== self-test ===")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if ctx.matched:
        print(f"matched: {', '.join(ctx.matched)}")
    if ctx.missing:
        print(f"missing: {', '.join(ctx.missing)}")
    print(f"coverage: {ctx.coverage}%")
    return 0 if all(checks.values()) else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JobFit Agent")
    parser.add_argument("--job", default="data/sample_job.txt")
    parser.add_argument("--cv", default="data/cv.txt")
    parser.add_argument("--model", default=os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct"))
    parser.add_argument("--selftest", action="store_true", help="run with the mock model")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest(args.job, args.cv)

    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set. Get a free token at "
              "https://huggingface.co/settings/tokens and export it, or run "
              "--selftest to try the loop without a model.")
        return 2

    ctx = Context()
    agent = build_agent(HFLLM(args.model, token), ctx, verbose=not args.quiet)
    answer = agent.run(f"Check this job post against this CV.\n--job {args.job} --cv {args.cv}")
    print("\n=== final answer ===")
    print(answer)
    return 0


if __name__ == "__main__":
    sys.exit(main())
