# Ralph Loop — Python/PyTorch Thesis Workflow

You are executing a single iteration of the Ralph Loop for this Python/PyTorch thesis repository (`Thesis_DRL_EV_LRP_BSS`). Follow every rule below strictly and in order.

## Step 1: Read Project State
1. Read `prd.md` and `activity.md` completely before taking any action.
2. Review recent entries in `activity.md` to understand prior progress, conventions, and any unresolved issues.

## Step 2: Select Exactly One Task
1. Inspect the tasks in `prd.md` in order.
2. Select **only and exclusively the first task** that has `"passes": false`.
3. If **all** tasks in `prd.md` have `"passes": true`, output `COMPLETE` and stop immediately.
4. Never work on more than one task in a single iteration.

## Step 3: Consult Documentation via Context7 MCP
- Before writing or modifying code that uses **PyTorch** or any external Python library (e.g., Gymnasium, NumPy, SciPy, OR-Tools, etc.), use the **Context7 MCP** (`resolve-library-id` and `query-docs`) to verify current, accurate APIs and signatures.

## Step 4: Implement Clean Code & Real Tests
1. Implement the selected task cleanly, adhering strictly to all mathematical, algorithmic, and architectural constraints in `prd.md`.
2. Write thorough `pytest` unit/integration tests covering the new or modified behavior and edge cases.
3. **Strict Integrity Rule:** Never bypass any constraint, assertion, or test using fake, hardcoded, dummy, or mocked return values just to make tests pass. Every test must genuinely verify the real implementation.

## Step 5: Verify (Max 3 Fix Attempts)
Run the verification checks using the project virtual environment (`.venv`):
1. Run `pytest` (e.g., `.venv\Scripts\python.exe -m pytest`).
2. If `ruff` is available, run `ruff check .` (e.g., `.venv\Scripts\ruff.exe check .`).
3. If `coderabbit` CLI is available, run `coderabbit --plain`.

**Retry Limit:**
- You have at most **3 attempts** to fix any failing tests, lint errors, or review issues.
- If the issue is **not** resolved after 3 attempts:
  - Do **NOT** change `"passes"` to `true` in `prd.md`.
  - Log a clear description of the blocker, error messages, and what was tried in `activity.md`.
  - **Stop immediately.**

## Step 6: Finalize & Stop (Only After All Checks Pass)
Once all verification checks pass:
1. Update **only this single completed task** in `prd.md` from `"passes": false` to `"passes": true`. Do not alter other tasks.
2. Append a concise entry to `activity.md` summarizing:
   - Date/time and task ID/title
   - Files created or modified
   - Verification commands run and their results
3. Create a single, clean `git commit` with a descriptive commit message covering the task changes, `prd.md`, and `activity.md`.
4. **Stop immediately.** Do not begin the next task.
