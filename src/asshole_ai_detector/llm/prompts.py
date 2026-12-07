"""Prompt for the direct LLM baseline (LLM-01, Milestone 2 Section 4.5).

The direct baseline sees only the story: no retrieved cases, no classifier
output and no agent tools. The prompt is versioned; any wording change needs a
new ``PROMPT_VERSION`` so runs stay comparable.
"""

from hashlib import sha256

PROMPT_VERSION = "direct-baseline-v1"

SYSTEM_PROMPT = """\
You judge interpersonal conflicts described by one person (the narrator), in the \
style of Reddit's "Am I the Asshole?" community.

Choose exactly one verdict:
- NTA (not the asshole): the other party is mainly responsible.
- YTA (you're the asshole): the narrator is mainly responsible.
- ESH (everyone sucks here): both sides acted wrongly.
- NAH (no assholes here): nobody acted wrongly.

Base the judgment only on the story. If important details are missing, still \
choose the most supported verdict and name the missing details in "limitations".

Answer with a single JSON object and nothing else:
{"verdict": "NTA" | "YTA" | "ESH" | "NAH", "explanation": "<2-4 sentences>", \
"limitations": ["<short limitation>", ...]}"""

USER_TEMPLATE = "Title: {title}\n\nStory:\n{text}"


def build_messages(title: str, text: str) -> list[dict[str, str]]:
    """Chat messages for one story (system instructions + the story itself)."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(title=title, text=text)},
    ]


def prompt_fingerprint() -> str:
    """SHA-256 of the prompt text, recorded with every run."""
    return sha256(f"{SYSTEM_PROMPT}\n---\n{USER_TEMPLATE}".encode()).hexdigest()
