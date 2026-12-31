# Efficient Deep Learning

## Working conventions

- Write code, documentation and technical reports in English.
- Inspect existing files and preserve user changes. Read-only Git commands are welcome. Do not stage, commit, push, or create pull requests unless explicitly requested. When asked for a commit message, prefer a short lowercase subject with a prefix such as `feat:`, `fix:` or `docs:`.
- Implement, test and fix routine issues in the same task. Run relevant checks and report any gaps. Keep changes proportional to the task.
- If available, consult `internal/project_design.md` for scientific and architectural decisions relevant to the task. Flag material conflicts with the study design. Leave the design unchanged unless asked to revise it.

## Repository structure

- Organize reusable code in `src/efficient_deep_learning/` by responsibility. Use descriptive names for public modules, scripts and documents. Keep milestone identifiers in private work records.
- Add runnable studies under `experiments/`, tests under `tests/`, methods under `docs/` and curated findings under `results/` as needed. Keep numerical code separate from device selection, storage and job submission.
- Keep `internal/` and `artifacts/` out of Git. Use the former for private working material and the latter for datasets, weights, traces and raw runs. Public setup, tests and reproduction instructions must work without private files.
- For each substantial task, write one concise report under `internal/reports/` covering decisions, changes, checks, outcomes, limitations and the next useful step. Return its path and a short summary. For small edits, a chat summary suffices.

## Experiments and compute

- Use small local fixtures, at most two local CPU workers by default and bounded library threads. Prefer Modal for sustained computation. Before scaling, estimate runtime, memory and cost from a representative sample. Obtain explicit authorization before using paid resources.
- Record predictions before timing held-out configurations. Keep calibration and evaluation data separate. Distinguish modeled quantities from measurements and report CPU, MPS and CUDA results separately.
- Compare paired GPU variants on the same warmed device. Profile separately from timing. Reuse verified preparation work and collect fresh observations for each timing repetition.
