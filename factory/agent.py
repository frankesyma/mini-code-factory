import os
import random
import subprocess
import sys
import time
from pathlib import Path
from google import genai
from google.genai import errors, types

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_STEPS = 10  # Hard circuit breaker to prevent runaway loops
MODELS = ["gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-3.0-flash"]
RETRYABLE_CODES = {429, 500, 502, 503, 504}

# --- 1. DEFINE SANDBOX TOOLS FOR THE AGENT ---

def _safe_path(rel_path: str) -> Path:
    """Prevent path traversal outside the repository."""
    target = (REPO_ROOT / rel_path).resolve()
    if not str(target).startswith(str(REPO_ROOT)):
        raise ValueError(f"Access denied outside repo: {rel_path}")
    return target

def list_files() -> str:
    """List all tracked/relevant files in the repository."""
    files = []
    for path in REPO_ROOT.rglob("*"):
        if any(part.startswith(".") or part in ("__pycache__", ".venv") for part in path.parts):
            continue
        if path.is_file():
            files.append(str(path.relative_to(REPO_ROOT)))
    return "\n".join(sorted(files))

def read_file(path: str) -> str:
    """Read the text content of a file in the repository."""
    target = _safe_path(path)
    if not target.exists():
        return f"Error: File '{path}' does not exist."
    return target.read_text(encoding="utf-8")

def write_file(path: str, content: str) -> str:
    """Create or overwrite a file in the repository with new content."""
    if path.startswith(".github/") or path.startswith("factory/"):
        return "Error: Agent is not permitted to modify factory or workflow files."
    target = _safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Successfully wrote {len(content)} bytes to {path}."

def run_tests() -> str:
    """Execute the pytest test suite and return pass/fail status and output."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    status = "PASSED" if result.returncode == 0 else f"FAILED (exit code {result.returncode})"
    return f"TEST STATUS: {status}\n\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"

def preload_repo_context() -> str:
    """Bundle src/ and test/ files into the initial prompt to minimize API round-trips."""
    chunks = []
    for folder in ("src", "test"):
        folder_path = REPO_ROOT / folder
        if not folder_path.exists():
            continue
        for p in sorted(folder_path.rglob("*.py")):
            rel = p.relative_to(REPO_ROOT)
            chunks.append(f"--- FILE: {rel} ---\n{p.read_text(encoding='utf-8')}")
    return "\n\n".join(chunks) if chunks else "(No existing Python files in src/ or test/)"

# --- 2. RESILIENT MODEL CALLER WITH RETRY & FALLBACK ---

def generate_with_fallback(client, contents, config, retries_per_model: int = 2):
    last_err = None
    for model_name in MODELS:
        for attempt in range(1, retries_per_model + 1):
            try:
                print(f"Calling {model_name} (try {attempt}/{retries_per_model})...")
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as e:
                last_err = e
                if e.code == 404:
                    print(f"[404] {model_name} unavailable/retired. Skipping immediately...")
                    break
                if e.code in RETRYABLE_CODES:
                    wait = (2 ** attempt) + random.uniform(0.5, 2.0)
                    print(f"[{e.code}] {model_name} transient error. Sleeping {wait:.1f}s...")
                    time.sleep(wait)
                else:
                    raise
            except Exception as e:
                last_err = e
                print(f"[TIMEOUT/NET] {model_name} stalled: {e}. Retrying/falling back...")
                time.sleep(2)
        print(f"Switching fallback model from {model_name}...")
    raise last_err

# --- 3. ORCHESTRATE THE AGENT LOOP ---

def run_factory_loop(issue_title: str, issue_body: str) -> None:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

    # 60-second HTTP timeout (in ms): enough time to generate code, fast enough to fail over
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )

    system_instruction = (
        "You are an autonomous software engineering agent inside a CI/CD code factory. "
        "Your job is to implement the requested GitHub Issue cleanly in `src/` and add thorough unit tests in `test/`. "
        "Workflow rules:\n"
        "1. The current `src/` and `test/` files are already provided in the prompt—do not waste turns re-reading them unless needed.\n"
        "2. Write clean, typed Python code and matching pytest unit tests using `write_file` (you may call `write_file` for multiple files in the same turn).\n"
        "3. You MUST call `run_tests` after making changes. If any test fails, analyze the error, fix the code, and re-run `run_tests`.\n"
        "4. Only provide your final summary response once `run_tests` reports TEST STATUS: PASSED."
    )

    tools = [list_files, read_file, write_file, run_tests]
    tool_map = {fn.__name__: fn for fn in tools}

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        temperature=0.2,
    )

    repo_snapshot = preload_repo_context()
    prompt = (
        f"Implement this GitHub Issue:\n\n"
        f"Title: {issue_title}\n\n"
        f"Specification:\n{issue_body}\n\n"
        f"Current Repository Files:\n{repo_snapshot}"
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=prompt)])]

    for step in range(1, MAX_STEPS + 1):
        print(f"\n--- [Agent Step {step}/{MAX_STEPS}] ---")
        response = generate_with_fallback(
            client=client,
            contents=contents,
            config=config,
        )

        candidate = response.candidates[0]
        contents.append(candidate.content)

        function_calls = [part.function_call for part in candidate.content.parts if part.function_call]

        if not function_calls:
            print("\n=== AGENT COMPLETED ===")
            print(response.text)
            return

        response_parts = []
        for fc in function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}
            print(f"Tool Call -> {fn_name}({fn_args})")

            try:
                output = tool_map[fn_name](**fn_args)
            except Exception as exc:
                output = f"Tool execution error: {exc}"

            print(f"Tool Result -> {output[:200]}{'...' if len(output) > 200 else ''}")
            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": output},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))
        time.sleep(2)

    raise RuntimeError(f"Agent exceeded MAX_STEPS ({MAX_STEPS}) without finishing.")

if __name__ == "__main__":
    title = os.environ.get("ISSUE_TITLE", "Add subtract function")
    body = os.environ.get("ISSUE_BODY", "Add subtract(a, b) to src/calculator.py and test it.")
    run_factory_loop(title, body)
