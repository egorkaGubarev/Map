Use the skill `literature-cluster-orchestrator` (.cursor/skills/literature-cluster-orchestrator/SKILL.md).

Run the full multi-agent protocol (partition → worker findings → cross-judgments → orchestrator clusters + Related Work) for this staged literature job.

## Research question
Is there experimental evidence for dynamic quenching?

## Staged inputs (already selected by the user)
- Papers JSON: `C:\Users\gubar\Documents\tree\Map\koi-structure\literature\eb30e90dbf88c3c1_20261205T080822\input.json`
- Output directory: `C:\Users\gubar\Documents\tree\Map\koi-structure\literature\eb30e90dbf88c3c1_20261205T080822/`
- run_id: `eb30e90dbf88c3c1_20261205T080822`
- query_hash: `eb30e90dbf88c3c1` (question fingerprint only — not the directory name)

## Selected papers (6)
1. Dynamical and statistical behavior of discrete combustion waves: A theoretical and numerical study
   — · —
   https://www.zotero.org/users/22836776/items/45BECQPZ
2. Dynamical and statistical behavior of discrete combustion waves: A theoretical and numerical study
   — · —
   https://www.zotero.org/users/22836776/items/J5AYHJ3J
3. Simulation of Gasless Combustion of Mechanically Activated Solid Powder Mixtures
   — · —
   https://www.zotero.org/users/22836776/items/KK89KVCJ
4. One-Dimensional Discrete Combustion Waves in Periodical and Random Systems
   — · —
   https://www.zotero.org/users/22836776/items/NAP8825Y
5. Dynamical and statistical properties of high-temperature self-propagating fronts: An experimental study
   — · —
   https://www.zotero.org/users/22836776/items/7JS6NJ3T
6. Discrete reaction waves: Gasless combustion of solid powder mixtures
   — · —
   https://www.zotero.org/users/22836776/items/ANS9WP2I

## Required outputs (write under the output directory)
Follow the skill storage contract exactly:
- `input.json` is already written — read papers + abstracts from it (fetch PDF/HTML text when useful)
- `workers/wXX_findings.json`, `workers/wXX_judgments.json`
- `findings.json`, `similarity.json`
- `related_work.draft.md`, then critic→revise → `related_work.md`, `rw_critique.json`, `report.md`
- In `report.md` / cluster UI: each paper under a cluster must show **TLDR**, **answer to the question**, and **quotes** (from findings)
- `index.json` (machine-readable manifest for the UI; include both `run_id` and `query_hash`)
- Upsert this run into `../index.json` keyed by **`run_id` only** (never replace other history rows that share the same question / query_hash)

Do not invent paper titles. Every selected paper must land in a primary cluster.
Related Work must be continuous survey prose with contrast across groups
(`[1, 2, 3]` vs `[4, 5]`), never one paragraph/heading per cluster.
After the draft Related Work, run the RW Critic (does it answer the research question?)
and revise from the comments (up to 2 rounds) before finalizing `report.md`.
When finished, leave `report.md` ready for the Literature page to poll and render.
