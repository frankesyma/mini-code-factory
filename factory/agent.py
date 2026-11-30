import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_ATTEMPTS = 5
SMALL_REPO_THRESHOLD = 6
RETRYABLE_CODES = {500, 502, 503, 504}


class FileChange(BaseModel):
    path: str
    content: str


class AgentPlan(BaseModel):
    reasoning: str
    files: list[FileChange]


class FileSelection(BaseModel):
    reasoning: str
    files: list[str]


class ReviewVerdict(BaseModel):
    approved: bool
    summary: str
    issues: list[str]


def _safe_path(rel_path: str) -> Path:
    target = (REPO_ROOT / rel_path).resolve()
    if not str(target).startswith(str(REPO_ROOT)):
        raise ValueError(f"Access denied outside repo: {rel_path}")
    return target


def list_repo_python_files() -> list[str]:
    """Return sorted relative paths of all Python files under src/ and test/."""
    paths = []
    for folder in ("src", "test"):
        folder_path = REPO_ROOT / folder
        if not folder_path.exists():
            continue
        for p in sorted(folder_path.rglob("*.py")):
            paths.append(str(p.relative_to(REPO_ROOT)))
    return paths


def extract_mentioned_paths(issue_body: str, all_files: list[str]) -> list[str]:
    """Extract any existing src/ or test/ file paths explicitly referenced in the issue."""
    candidates = re.findall(r"(?:src|test)/[\w/.-]+\.py", issue_body)
    valid = [p for p in dict.fromkeys(candidates) if p in all_files]
    return valid


def select_relevant_files(
    client: genai.Client,
    models: list[str],
    issue_title: str,
    issue_body: str,
) -> list[str]:
    """Determine which files to load into the Builder's context."""
    all_files = list_repo_python_files()
    if not all_files:
        return []

    # Fast path: small repo -> load everything without an extra API call
    if len(all_files) <= SMALL_REPO_THRESHOLD:
        print(f"Small repo ({len(all_files)} files): loading all files into context.")
        return all_files

    mentioned = extract_mentioned_paths(issue_body, all_files)

    # Scout call: let Gemini pick the relevant subset from the file tree
    scout_instruction = (
        "You are a codebase scout in a CI/CD code factory. "
        "Given a GitHub Issue and a list of repository files, select ONLY the existing "
        "files that need to be read or modified to implement and test the issue (typically 2-8 files). "
        "Always include matching test files for any source files you select."
    )
    scout_config = types.GenerateContentConfig(
        system_instruction=scout_instruction,
        response_mime_type="application/json",
        response_schema=FileSelection,
        temperature=0.0,
    )
    file_tree = "\n".join(all_files)
    scout_prompt = (
        f"ISSUE TITLE: {issue_title}\n"
        f"ISSUE SPECIFICATION:\n{issue_body}\n\n"
        f"AVAILABLE FILES:\n{file_tree}\n"
    )

    print("\n--- [Running Context Scout] ---")
    response = generate_with_fallback(client, models, scout_prompt, scout_config)
    selection = FileSelection.model_validate_json(response.text)
    print(f"Scout Reasoning: {selection.reasoning}")

    chosen = [p for p in selection.files if p in all_files]
    merged = list(dict.fromkeys(mentioned + chosen))
    print(f"Scoped context files ({len(merged)}/{len(all_files)}): {merged}")
    return merged if merged else all_files[:SMALL_REPO_THRESHOLD]


def read_scoped_context(selected_files: list[str], all_files: list[str]) -> str:
    """Build a prompt snapshot containing the full file tree plus contents of scoped files."""
    tree_block = "=== REPOSITORY FILE TREE ===\n" + ("\n".join(all_files) or "(empty)")
    chunks = [tree_block]

    for rel in selected_files:
        p = _safe_path(rel)
        if p.is_file():
            chunks.append(f"--- FILE: {rel} ---\n{p.read_text(encoding='utf-8')}")

    return "\n\n".join(chunks)


def get_changes_for_review() -> str:
    """Capture git diff for modified files plus full contents of new untracked files."""
    sections = []

    diff_res = subprocess.run(
        ["git", "diff", "--", "src", "test"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if diff_res.stdout.strip():
        sections.append(f"=== GIT DIFF (MODIFIED FILES) ===\n{diff_res.stdout.strip()}")

    untracked_res = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "src", "test"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    for rel_path in untracked_res.stdout.splitlines():
        p = REPO_ROOT / rel_path
        if p.is_file():
            sections.append(f"=== NEW FILE: {rel_path} ===\n{p.read_text(encoding='utf-8')}")

    return "\n\n".join(sections) if sections else "(No changes detected in src/ or test/)"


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
    """Query the API for stable Gemini Pro and Flash models available to this key."""
    pro_models = []
    flash_models = []
    blocked_terms = ("embedding", "tts", "image", "audio", "live", "preview", "exp", "omni")

    try:
        for m in client.models.list():
            name = m.name.replace("models/", "")
            actions = getattr(m, "supported_actions", None) or []
            supports_gen = (not actions) or ("generateContent" in actions)
            if not supports_gen or "gemini" not in name:
                continue
            if any(term in name for term in blocked_terms):
                continue

            if "pro" in name:
                pro_models.append(name)
            elif "flash" in name:
                flash_models.append(name)
    except Exception as e:
        print(f"Warning: Model discovery failed ({e}). Falling back to defaults.")
        return ["gemini-3.8-flash"]

    pro_models = sorted(set(pro_models), reverse=True)
    flash_models = sorted(set(flash_models), reverse=True)

    ordered = pro_models[:2] + flash_models[:3]
    models = ordered if ordered else ["gemini-3.8-flash"]
    print(f"Discovered stable models for this key: {models}")
    return models


def generate_with_fallback(
    client: genai.Client,
    models: list[str],
    prompt: str,
    config: types.GenerateContentConfig,
):
    last_err = None
    for model_name in models:
        for attempt in range(1, 4):
            try:
                print(f"Calling {model_name} (try {attempt}/3)...")
                return client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
            except errors.APIError as e:
                last_err = e
                if e.code in (404, 429):
                    print(f"[{e.code}] {model_name} unavailable/rate-limited. Skipping immediately...")
                    break
                if e.code in RETRYABLE_CODES:
                    wait = min(20, (2 ** attempt) * 2) + random.uniform(0.5, 1.5)
                    print(f"[{e.code}] {model_name} busy/timeout. Sleeping {wait:.1f}s...")
                    time.sleep(wait)
                else:
                    raise
            except Exception as e:
                last_err = e
                wait = min(15, attempt * 4)
                print(f"[NET/TIMEOUT] {model_name} error: {e}. Sleeping {wait}s...")
                time.sleep(wait)
        print(f"Switching fallback model from {model_name}...")
    raise last_err


def run_ai_review(
    client: genai.Client,
    models: list[str],
    issue_title: str,
    issue_body: str,
    diff_text: str,
) -> ReviewVerdict:
    """Second-agent gate: Principal Engineer reviews the diff against the issue spec."""
    reviewer_instruction = (
        "You are a Principal Software Engineer acting as the final automated PR reviewer "
        "in a CI/CD code factory. Static checks (ruff, mypy, pytest) have already passed.\n"
        "Inspect the proposed code changes against the GitHub Issue specification.\n"
        "Reject (`approved: false`) ONLY for real defects:\n"
        "- Missing or incorrect requirements from the issue spec\n"
        "- Unhandled edge cases, logic bugs, or unsafe input handling\n"
        "- Weak or missing unit tests for the requested behavior\n"
        "- Accidental deletion of existing functionality\n"
        "Do NOT reject for minor stylistic preferences. If the implementation is solid and complete, "
        "set `approved: true` and leave `issues` empty."
    )

    review_config = types.GenerateContentConfig(
        system_instruction=reviewer_instruction,
        response_mime_type="application/json",
        response_schema=ReviewVerdict,
        temperature=0.1,
    )

    review_prompt = (
        f"ISSUE TITLE: {issue_title}\n"
        f"ISSUE SPECIFICATION:\n{issue_body}\n\n"
        f"PROPOSED CHANGES:\n{diff_text}\n"
    )

    print("\n--- [Running AI Reviewer Gate] ---")
    response = generate_with_fallback(client, models, review_prompt, review_config)
    return ReviewVerdict.model_validate_json(response.text)


def run_factory_loop(issue_title: str, issue_body: str) -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )

    models = discover_models(client)
    all_files = list_repo_python_files()
    selected_files = select_relevant_files(client, models, issue_title, issue_body)

    builder_instruction = (
        "You are an autonomous software engineer inside a CI/CD code factory. "
        "Given a GitHub Issue and the scoped codebase files, output the complete file contents "
        "for all new or updated files under `src/` and `test/`. "
        "Rules:\n"
        "1. Only write files inside `src/` or `test/`.\n"
        "2. Always include complete, working, properly typed Python 3.11+ code and pytest unit tests.\n"
        "3. Your code MUST pass three deterministic gates: `ruff check` (no unused imports, sorted imports, max 100-char lines), `mypy` (valid type annotations), and `pytest`.\n"
        "4. Never omit existing working functions or tests unless the issue asks to remove them."
    )

    builder_config = types.GenerateContentConfig(
        system_instruction=builder_instruction,
        response_mime_type="application/json",
        response_schema=AgentPlan,
        temperature=0.2,
    )

    feedback = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n=== [Factory Attempt {attempt}/{MAX_ATTEMPTS}] ===")
        all_files = list_repo_python_files()
        repo_snapshot = read_scoped_context(selected_files, all_files)

        prompt = (
            f"ISSUE TITLE: {issue_title}\n"
            f"ISSUE SPECIFICATION:\n{issue_body}\n\n"
            f"SCOPED CODEBASE CONTEXT:\n{repo_snapshot}\n"
        )
        if feedback:
            prompt += (
                f"\nPREVIOUS ATTEMPT WAS REJECTED WITH FEEDBACK:\n{feedback}\n"
                f"Address every item above so all quality gates and the PR reviewer approve."
            )

        response = generate_with_fallback(client, models, prompt, builder_config)
        plan = AgentPlan.model_validate_json(response.text)
        print(f"Builder Reasoning: {plan.reasoning}")

        for f in plan.files:
            clean_path = f.path.lstrip("/")
            if not (clean_path.startswith("src/") or clean_path.startswith("test/")):
                raise ValueError(f"Blocked write outside src/ or test/: {clean_path}")
            target = _safe_path(clean_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f.content, encoding="utf-8")
            if clean_path not in selected_files:
                selected_files.append(clean_path)
            print(f"Wrote {clean_path} ({len(f.content)} bytes)")

        # Gate 1: Deterministic Checks (ruff, mypy, pytest)
        passed, gate_output = run_quality_gates()
        print(gate_output)

        if not passed:
            feedback = f"DETERMINISTIC QUALITY GATES FAILED:\n{gate_output}"
            time.sleep(3)
            continue

        # Gate 2: AI Principal Engineer Reviewer
        diff_text = get_changes_for_review()
        verdict = run_ai_review(client, models, issue_title, issue_body, diff_text)
        print(f"Reviewer Approved: {verdict.approved}")
        print(f"Reviewer Summary: {verdict.summary}")
        if verdict.issues:
            for idx, item in enumerate(verdict.issues, 1):
                print(f"  Review Issue {idx}: {item}")

        if verdict.approved:
            print("\n=== SUCCESS: ALL QUALITY GATES & AI REVIEWER APPROVED ===")
            return

        issues_bulleted = "\n".join(f"- {item}" for item in verdict.issues)
        feedback = (
            f"AI REVIEWER REJECTED THE PR:\n"
            f"Summary: {verdict.summary}\n"
            f"Required Fixes:\n{issues_bulleted}"
        )
        time.sleep(3)

    raise RuntimeError(f"Failed to pass gates and review after {MAX_ATTEMPTS} attempts.")


if __name__ == "__main__":
    title = os.environ.get("ISSUE_TITLE", "Add subtract function")
    body = os.environ.get("ISSUE_BODY", "Add subtract(a, b) to src/calculator.py and test it.")
    run_factory_loop(title, body)
