"""Prompting, JSON parsing and validation around a Phi-3 model served by Ollama."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

import requests
from pydantic import ValidationError

from .schema import JobPosting

INSTRUCTIONS = """Extract information from the job posting into JSON with exactly these keys:
- job_title: string
- company: string or null
- location: city/country as written, or null
- employment_type: one of "full-time", "part-time", "internship", "contract", or null
- work_mode: one of "onsite", "remote", "hybrid", or null
- min_years_experience: integer (the minimum required years), or null if not stated
- skills: list of technical skills, tools and languages that are mentioned
Use null when the posting does not say. Do not guess. Return only the JSON object."""


class LLM(Protocol):
    def generate(self, prompt: str) -> str: ...


class OllamaLLM:
    """Calls a local Ollama server (https://ollama.com). Default model: phi3:mini."""

    def __init__(self, model: str | None = None, host: str | None = None, timeout: int = 120):
        self.model = model or os.getenv("OLLAMA_MODEL", "phi3:mini")
        self.host = (host or os.getenv("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout

    def generate(self, prompt: str) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={"model": self.model, "prompt": prompt, "stream": False, "format": "json",
                  "options": {"temperature": 0}},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["response"]


def build_prompt(text: str, examples: list[dict] | None = None) -> str:
    parts = [INSTRUCTIONS]
    for ex in examples or []:
        parts.append(f"Posting:\n{ex['text']}\nJSON:\n{json.dumps(ex['label'], ensure_ascii=False)}")
    parts.append(f"Posting:\n{text}\nJSON:")
    return "\n\n".join(parts)


def parse_json(raw: str) -> dict:
    """Small models sometimes wrap JSON in ``` fences or add a sentence before it.
    Take the first {...} block and parse that."""
    raw = re.sub(r"```(?:json)?", "", raw)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object in model output")
    return json.loads(raw[start:end + 1])


@dataclass
class ExtractionResult:
    posting: JobPosting | None
    raw: str
    error: str | None = None
    attempts: int = 1


class Extractor:
    def __init__(self, llm: LLM, examples: list[dict] | None = None, max_retries: int = 1):
        self.llm = llm
        self.examples = examples or []
        self.max_retries = max_retries

    def extract(self, text: str) -> ExtractionResult:
        prompt = build_prompt(text, self.examples)
        raw, error = "", None
        for attempt in range(1, self.max_retries + 2):
            raw = self.llm.generate(prompt)
            try:
                return ExtractionResult(JobPosting.model_validate(parse_json(raw)), raw, None, attempt)
            except (ValueError, ValidationError) as e:
                error = str(e).splitlines()[0]
                # tell the model what went wrong and ask again
                prompt = f"{prompt}\n{raw}\n\nThat output was invalid ({error}). Return only a valid JSON object.\nJSON:"
        return ExtractionResult(None, raw, error, self.max_retries + 1)
