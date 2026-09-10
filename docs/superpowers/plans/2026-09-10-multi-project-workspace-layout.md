# Multi-Project Workspace Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Move the existing TrafficFuse Git repository into `/workspace/TrafficFuse/trafficfuse` so `/workspace/TrafficFuse` can host multiple independently cloned project branches in one container.

**Architecture:** Preserve the existing repository by moving its `.git` directory and working-tree contents together into a `trafficfuse` child directory. Keep the parent directory outside Git, leave Codex-managed `.agents` and `.codex` entries at the parent, and use ordinary single-branch clones for future sibling projects.

**Tech Stack:** Git 2.34.1, Bash filesystem operations, Python 3.10+, pytest

**Spec:** `docs/superpowers/specs/2026-09-10-multi-project-workspace-layout-design.md`

## Global Constraints

- `/workspace/TrafficFuse` becomes a shared workspace and is not a Git repository.
- `/workspace/TrafficFuse/trafficfuse` remains on `main` with its existing history, remote configuration, ignored outputs, caches, and uncommitted `.gitignore` modification.
- `.agents` and `.codex` remain at the shared workspace root.
- No Worktree, helper script, empty project branch, empty project directory, or container image is created.
- Future projects use independent clones of project-specific branches from the same remote repository.
- No automatic remote push is performed.

---

### Task 1: Update the documented project path

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: The approved workspace layout in the design spec.
- Produces: Container commands that enter `/workspace/TrafficFuse/trafficfuse` before installing or running TrafficFuse.

- [ ] **Step 1: Locate stale absolute project paths**

Run:

```bash
rg -n '/workspace/TrafficFuse' README.md
```

Expected: the current README installation example uses `cd /workspace/TrafficFuse`.

- [ ] **Step 2: Update the project path**

Change the README installation example to:

```bash
cd /workspace/TrafficFuse/trafficfuse
pip install -e .
trafficfuse inspect v2x-radar-i /datasets/V2X-Radar-I
```

- [ ] **Step 3: Verify documentation consistency**

Run:

```bash
rg -n '/workspace/TrafficFuse(?!/trafficfuse)' README.md --pcre2
git diff --check
```

Expected: no stale project-root command is found and `git diff --check` reports no whitespace errors.

- [ ] **Step 4: Commit only the README change**

```bash
git add README.md
git commit -m "docs: 更新 TrafficFuse 容器工作路径"
```

Expected: the existing `.gitignore` modification remains unstaged.

### Task 2: Move the repository into the child directory

**Files:**
- Move: `.git`, `.gitignore`, `.pytest_cache`, `.ruff_cache`, `README.md`, `assets`, `configs`, `docs`, `models`, `outputs`, `pyproject.toml`, `scripts`, `src`, `tests`
- Preserve at parent: `.agents`, `.codex`

**Interfaces:**
- Consumes: The committed README path update and the current repository state.
- Produces: A valid Git repository rooted at `/data/projects/TrafficFuse/trafficfuse` (the host path corresponding to `/workspace/TrafficFuse/trafficfuse`).

- [ ] **Step 1: Capture the pre-migration identity**

Run read-only checks and retain their output for comparison:

```bash
git rev-parse HEAD
git branch --show-current
git remote -v
git status --short --branch
```

Expected: branch is `main`; the only user-owned working-tree change is `.gitignore`.

- [ ] **Step 2: Create the destination directory**

```bash
mkdir /data/projects/TrafficFuse/trafficfuse
```

Expected: the destination is new and empty.

- [ ] **Step 3: Move the working-tree content**

From `/data/projects/TrafficFuse`, move the explicitly listed project entries while excluding `.agents`, `.codex`, and `.git`:

```bash
mv -- .gitignore .pytest_cache .ruff_cache README.md assets configs docs models outputs pyproject.toml scripts src tests trafficfuse/
```

Expected: all project content is under `trafficfuse`, while Git metadata remains temporarily at the parent for recoverability.

- [ ] **Step 4: Move Git metadata last**

From `/data/projects/TrafficFuse`, run:

```bash
mv -- .git trafficfuse/.git
```

Expected: moving the metadata restores the original relative paths between the Git index and every project file. If this move fails, move the project entries back to the parent before doing anything else.

### Task 3: Verify the migrated workspace

**Files:**
- Verify: `/data/projects/TrafficFuse/trafficfuse`
- Verify: `/data/projects/TrafficFuse`

**Interfaces:**
- Consumes: The migrated repository produced by Task 2.
- Produces: Evidence that Git state, documentation, and application tests survived the move.

- [ ] **Step 1: Compare repository identity and local changes**

From `/data/projects/TrafficFuse/trafficfuse`, run:

```bash
git rev-parse HEAD
git branch --show-current
git remote -v
git status --short --branch
```

Expected: commit hash, branch, remotes, upstream relationship, and the unstaged `.gitignore` modification match the pre-migration state.

- [ ] **Step 2: Confirm the parent is not a repository**

From `/data/projects/TrafficFuse`, run:

```bash
git rev-parse --show-toplevel
```

Expected: failure with “not a git repository.”

- [ ] **Step 3: Confirm the filesystem layout**

Run:

```bash
find /data/projects/TrafficFuse -mindepth 1 -maxdepth 1 -printf '%f\n' | sort
```

Expected: `.agents`, `.codex`, and `trafficfuse` are present at the parent; no former project entry remains there.

- [ ] **Step 4: Run the complete test suite from the new project root**

```bash
cd /data/projects/TrafficFuse/trafficfuse
pytest
```

Expected: all existing tests pass.

- [ ] **Step 5: Confirm future clone syntax**

Document in the final handoff that an existing remote project branch is cloned with:

```bash
cd /workspace/TrafficFuse
git clone --branch segformer --single-branch <TrafficFuse-remote-url> segformer
```

Expected: no new branch, directory, script, or remote push is created during this implementation.
