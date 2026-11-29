import os
import random
import subprocess
import sys
import time
from pathlib import Path
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_ATTEMPTS = 5
RETRYABLE_CODES = {429, 500, 502, 503, 504}


class FileChange(BaseModel):
    path: str
    content: str


class AgentPlan(BaseModel):
    reasoning: str
    files: list[FileChange]


def _safe_path(rel_path: str) -> Path:
    target = (REPO_ROOT / rel_path).resolve()
    if not str(target).startswith(str(REPO_ROOT)):
        raise ValueError(f"Access denied outside repo: {rel_path}")
    return target


def read_repo_context() -> str:
    chunks = []
    for folder in ("src", "test"):
        folder_path = REPO_ROOT / folder
        if not folder_path.exists():
            continue
        for p in sorted(folder_path.rglob("*.py")):
            rel = p.relative_to(REPO_ROOT)
            chunks.append(f"--- FILE: {rel} ---\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(chunks) if chunks else "(No existing Python files in src/ or test/)"


def run_quality_gates() -> tuple[bool, str]:
    """Run ruff (lint), mypy (types), and pytest (tests) and combine results."""
    gates = [
        ("RUFF LINT", [sys.executable, "-m", "ruff", "check", "src", "test"]),
        ("MYPY TYPES", [sys.executable, "-m", "mypy", "src", "test"]),
        ("PYTEST", [sys.executable, "-m", "pytest", "-v"]),
    ]

    all_passed = True
    reports = []

    for name, cmd in gates:
        result = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        passed = result.returncode == 0
        if not passed:
            all_passed = False
        status = "PASSED" if passed else f"FAILED (exit code {result.returncode})"
        report = f"=== {name}: {status} ===\n{result.stdout.strip()}"
        if result.stderr.strip():
            report += f"\nSTDERR:\n{result.stderr.strip()}"
        reports.append(report)

    return all_passed, "\n\n".join(reports)


def discover_models(client: genai.Client) -> list[str]:
    """Query the API for valid Gemini Flash models available to this key."""
    available = []
    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            supports_gen = (not actions) or ("generateContent" in actions)
            is_text_flash = (
                "gemini" in name
                and "flash" in name
                and not any(x in name for x in ("embedding", "tts", "image", "audio", "live"))
            )
            if supports_gen and is_text_flash:
                available.append(name)
    except Exception as e:
        print(f"Warning: Model discovery failed ({e}). Falling back to default.")
        return ["gemini-3.8-flash"]

    available = sorted(set(available), reverse=True)
    if "gemini-3.8-flash" in available:
        available.remove("gemini-3.8-flash")
        available.insert(0, "gemini-3.8-flash")

    models = available[:4] if available else ["gemini-3.8-flash"]
    print(f"Discovered valid models for this key: {models}")
    return models


def generate_with_fallback(client: genai.Client, models: list[str], prompt: str, config: types.GenerateContentConfig):
    last_err = None
    for model_name in models:
        for attempt in range(1, 5):
            try:
                print(f"Calling {model_name} (try {attempt}/4)...")
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except errors.APIError as e:
                last_err = e
                if e.code == 404:
                    print(f"[404] {model_name} not supported. Skipping...")
                    break
                if e.code in RETRYABLE_CODES:
                    wait = min(30, (2 ** attempt) * 2.5) + random.uniform(0.5, 2.0)
                    print(f"[{e.code}] {model_name} busy/timeout. Sleeping {wait:.1f}s...")
                    time.sleep(wait)
                else:
                    raise
            except Exception as e:
                last_err = e
                wait = min(20, attempt * 4)
                print(f"[NET/TIMEOUT] {model_name} error: {e}. Sleeping {wait}s...")
                time.sleep(wait)
        print(f"Switching fallback model from {model_name}...")
    raise last_err


def run_factory_loop(issue_title: str, issue_body: str) -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )

    models = discover_models(client)

    system_instruction = (
        "You are an autonomous software engineer inside a CI/CD code factory. "
        "Given a GitHub Issue and the current codebase, output the complete file contents "
        "for all new or updated files under `src/` and `test/`. "
        "Rules:\n"
        "1. Only write files inside `src/` or `test/`.\n"
        "2. Always include complete, working, properly typed Python 3.11+ code and pytest unit tests.\n"
        "3. Your code MUST pass three deterministic gates: `ruff check` (no unused imports, sorted imports, max 100-char lines), `mypy` (valid type annotations), and `pytest`.\n"
        "4. Never omit existing working functions or tests unless the issue asks to remove them."
    )

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        response_schema=AgentPlan,
        temperature=0.2,
    )

    feedback = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n=== [Factory Attempt {attempt}/{MAX_ATTEMPTS}] ===")
        repo_snapshot = read_repo_context()

        prompt = (
            f"ISSUE TITLE: {issue_title}\n"
            f"ISSUE SPECIFICATION:\n{issue_body}\n\n"
            f"CURRENT CODEBASE:\n{repo_snapshot}\n"
        )
        if feedback:
            prompt += (
                f"\nPREVIOUS ATTEMPT FAILED QUALITY GATES:\n{feedback}\n"
                f"Fix all lint, type, and test errors so every gate passes."
            )

        response = generate_with_fallback(client, models, prompt, config)
        plan = AgentPlan.model_validate_json(response.text)
        print(f"Agent Reasoning: {plan.reasoning}")

        for f in plan.files:
            clean_path = f.path.lstrip("/")
            if not (clean_path.startswith("src/") or clean_path.startswith("test/")):
                raise ValueError(f"Blocked write outside src/ or test/: {clean_path}")
            target = _safe_path(clean_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f.content, encoding="utf-8")
            print(f"Wrote {clean_path} ({len(f.content)} bytes)")

        passed, gate_output = run_quality_gates()
        print(gate_output)

        if passed:
            print("\n=== SUCCESS: ALL QUALITY GATES PASSED ===")
            return

        feedback = gate_output
        time.sleep(3)

    raise RuntimeError(f"Failed to pass quality gates after {MAX_ATTEMPTS} attempts.")


if __name__ == "__main__":
    title = os.environ.get("ISSUE_TITLE", "Add subtract function")
    body = os.environ.get("ISSUE_BODY", "Add subtract(a, b) to src/calculator.py and test it.")
    run_factory_loop(title, body)
