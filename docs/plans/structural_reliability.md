# Plan: structural reliability — stop patching, fix the cause

Status: done (2026-12-15). All five workstreams merged, PRs #59–#72 — see Outcome at the end.

## Why

Recent live chats each turned up a new way for the agent to be wrong, and each fix added a
check for that one shape. The failures share one cause: **the model writes free-form specs
and numbers that code then trusts.**

| Failure (traced chats) | What the model wrote freely |
|---|---|
| `{"gt": 1}` turned into the text `"{'gt': 1}"` → Postgres error | a filter's shape |
| "November 2024 to December 2024" read as Nov 1 – Dec 1 | a date range as text |
| invented Aug–Oct comparison → "+3.35%" instead of +156% | a comparison window |
| "more than 4×" when it was 2.7× | arithmetic |
| 24 split-payment percentages, most invented (real ≈ 15% flat, chart said 19.5% in Nov–Dec) | **chart numbers** |
| "likely due to weight or expedited shipping" | explanations |

Patching shape by shape has two costs: the system prompt keeps growing (≈2,400 words now)
and contradicts itself — an old "derive ratios yourself" section caused the invented
percentages — and nothing measures whether a change made things better or worse.

## Principle

**The model chooses; code computes.** The model picks fields, tools and transforms from
closed lists. It never types a number that reaches the user, and every spec it writes
has a type that rejects anything ambiguous.

## Workstreams

### 1. Regression suite from real failures (first — so every later step is measured)

- `evals/regressions/cases.jsonl`: one case per traced failure, each a short conversation
  (1–3 user messages) plus deterministic checks on the resulting trace — no LLM grader:
  - `tool_called` / `tool_not_called` (e.g. "why" must call explain_change)
  - `args_match` (e.g. dateRange is two ISO dates; no comparison period unless asked)
  - `no_typed_chart_data` (create_chart got a result_id, not labels/datasets)
  - `numbers_match_truth`: numbers in the final answer within tolerance of a SQL query run
    directly on the database (e.g. split-payment share ≈ 15%)
  - `no_phrases`: no "likely", "due to", "could be", "suggests"
  - `stays_on_view`
- Runner `evals/regressions/run.py`: replays each case through the real agent (Haiku),
  grades, prints a pass/fail table and the failing check.
- Starting cases (≈12): freight last 2 years; monthly freight; Nov–Dec drivers; last 2
  months (empty → data span); split payment share by month; electronics vs the rest;
  why toys rate highest; items per order follow-up (stays on view); review response time
  (missing field → offer to add); average rating change 2025 vs 2024 ("barely moved");
  a filter with `>`; a named-month period.
- Cost: ≈12 cases × ~5 model calls → well under $1 per run. Run only on request.
- **Test dataset:** a small generated dataset (≈50k rows, same shape as a typical
  orders / items / payments / reviews model, made by a fixed-seed script committed to the
  repo) so the checks don't depend on data that only exists on one laptop, and the
  "numbers match the database" checks have known answers.
- **Where it runs:**
  1. Unit tests already run in GitHub Actions on every push / PR (`.github/workflows/
     unit-tests.yml`, branch `ci/unit-tests`) — free, deterministic.
  2. The regression suite runs **locally** first, until its checks are stable.
  3. Then it moves to GitHub Actions and runs **on every merge to main** (and by hand via
     "Run workflow"): it builds the Docker stack, loads the test dataset, uses the
     Anthropic key from a repository secret, and runs each case 2–3 times with a pass
     threshold so one off answer doesn't fail the run. Cost: under $1 per merge. A failure
     after a merge flags the regression straight away; to block bad changes *before*
     merging, the same workflow can also run on a PR label.

### 2. Typed query specs (removes whole bug classes at the source)

- `CubeQuery.filters`: `list[Filter | FilterGroup]` with
  `Filter = {member: str, operator: Literal[equals, notEquals, gt, gte, lt, lte, contains,
  notContains, set, notSet], values: list[str]}` and `FilterGroup = {and|or: list[...]}`.
- `TimeDimension.dateRange`: `tuple[ISODate, ISODate] | RelativeRange`, where
  `RelativeRange` is a string matching only the forms Cube reads reliably
  (last N days/weeks/months/quarters/years, this/last week/month/quarter/year, today,
  yesterday).
- `CubeQuery.missing`: list, with a validator that also accepts a single string.
- The same types for explain_change's `period` / `compare_period` and explain_average's
  `filters`.
- How it's enforced: the types go into the JSON schema the model is given (guides it) and
  are validated on parse (rejects what slips through → the existing one repair). Not
  grammar-constrained decoding — but a bad shape can no longer reach Cube or Postgres.
- Deleted: `normalize_filters`, the time-filter rule, `bad_date_range` as a separate check
  (it becomes the type).

### 3. Numbers only from code

- `create_chart` takes **only** `result_id` + mapping + optional declarative transforms:
  - `share`: a part as % of a total, per label (split payments ÷ all orders, by month)
  - `ratio` / `difference` between two measures or two members
  - The labels / datasets / columns / rows parameters are removed — there is no way to
    type numbers into a chart.
- Every chart and every big query result returns a code-computed summary the model can
  quote: min, max (with their labels), first, last, total, change first→last. Results over
  100 rows already hide rows from the model; this gives it real numbers to describe
  instead of a temptation to fill gaps.
- Prompt: one line — "quote numbers from results; never compute or type them".

### 4. Missing metrics become measures

- When a ratio / share / rate is missing (build_query's `missing`), the agent offers to add
  it as a **rate**: the average of a per-row 0/1 condition (split payment = order has >1
  payment). Rates work in every chart and in explain_average / explain_change.
- The edit flow gets a "rate" kind: condition in, `avg(CASE WHEN … THEN 1 ELSE 0 END)` out,
  SQL checked against the table as today.
- The old "derive the result yourself, then offer to save it" section is deleted. One-off
  ratios use `share` (workstream 3) instead.

### 5. System prompt rewrite — core prompt + skills

The always-on prompt shrinks to the essentials; everything situational moves into
**skills**: short instruction files loaded only when relevant (the progressive-disclosure
idea behind Agent Skills, built into our own harness — Anthropic's native Skills run in
its code-execution sandbox, which can't reach our local Cube/Postgres and doesn't fit the
LangChain harness).

**Core prompt** (target 500–800 words, always loaded):
1. role and the principle ("the model chooses; code computes")
2. five or six hard rules (build_query first; numbers only from results; data only, no
   why; ask before writing to the schema; …)
3. a routing table: question type → tool

**Skills** (`agent/skills/*.md`, one job each):

| Skill | Attached when | Contains |
|---|---|---|
| explain-why | first explain_change / explain_average call | which tool for which "why", narrating a tree or comparison, data-only rules, comparison rules |
| charts | create_chart | chart types, mappings, share / ratio transforms, describing a series |
| config-edit | edit_cube_config / preview / commit | preview → confirm → commit, rate measures, rollback |
| dashboards | save_graph / create_dashboard | saving and layout rules |

**Who loads a skill: the harness, not the model.** Code attaches the skill text to the
triggering tool's result the first time in a conversation (once per skill per thread), so
it sits right where the model is working and never depends on the model remembering to
ask. A `load_skill(name)` tool can be added later for skills without a clear trigger.

**No per-dataset glossaries.** What a field means already reaches the agent through the
semantic layer's descriptions (build_query reads them); computable business terms become
measures (workstream 4); data facts (span, grain, double counting) are reported by the tools
when they matter; query corrections are reused through 👍/👎 feedback. The one gap — stated
preferences like "ignore cancelled orders" — hasn't caused a traced failure; add a small
"saved preferences" feature only if traces show the need.

Accept the rewrite only if the regression suite (1) passes at least as well as before;
also compare tokens per turn before / after.

## Order

1. Regression suite, run once on today's main → the baseline.
2. Typed specs (2) and numbers only from code (3), each followed by a suite run.
3. Missing metrics as measures (4).
4. Prompt rewrite (5), accepted only on an equal-or-better suite run.

## Success criteria

- The regression suite passes, and each later change shows its effect on it.
- No code path lets the model put a number of its own on a chart.
- Malformed filters and ambiguous dates are rejected by type, not by special-case checks.
- Core prompt under ~800 words with no contradictory sections; situational guidance lives
  in skills attached by the harness.

## Open questions

1. ~~Suite run frequency?~~ Decided: on every merge to main (< $1 each), and by hand.
2. Prompt rewrite: one PR, or skill by skill with a suite run each?

## Outcome (2026-12-15)

| # | Workstream | PRs | What shipped |
|---|---|---|---|
| 1 | Regression suite | #59, #69 | 13 cases / 42 checks from traced failures; runs on every merge to main and on PRs that touch it (~$0.40); form turns and schema-changing cases supported |
| 2 | Typed query specs | #60, #61, #65, #66 | Filter / FilterGroup / TimeDimension types; named months, quarters, years and ranges become ISO dates in code; "the N months before" placed by code |
| 3 | Numbers only from code | #62, #63, #67 | create_chart takes stored results only, with `op` share / ratio / difference; code-computed summaries (moves in points for shares); no totals or `op` on cut-off results |
| 4 | Missing metrics become measures | #64, #66 | `suggested_rate_condition` → avg(CASE WHEN … THEN 100 ELSE 0); build_query's `share_of` answers a share before offering the rate |
| 5 | Core prompt + skills | #65, #68–#72 | Skills attached by the harness (explain-why, charts, config-edit); dashboard rules in tool descriptions; edit_cube_config stages the preview itself; prompt 2,466 → 743 words |

Suite score on main: 84% (31/37) before workstream 2 → 98% (41/42) after #72.

Decided along the way: the dashboards item became tool descriptions, not a skill (its
guidance is about calling the tools, and a skill arrives only after a call); open
question 2 was answered "skill by skill, a suite run each".

Still open: turn on the CI threshold (0.9); occasional guessed-reason words ("due to",
"holiday") in 1–2 answers a run.

