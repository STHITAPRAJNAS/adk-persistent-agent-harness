---
name: incident_triage
description: Structured multi-shift production incident triage, root-cause verification, and blast-radius containment workflow.
tags: [sre, incident, triage, recovery]
---

# Incident Triage Skill

When triaging an active reliability or data-pipeline incident across persistent shifts:

1. **Establish Fact Baseline**: Query 3-tier Composite Memory (`recall_memory_context`) for prior occurrences, service ownership, and active procedural playbooks before running invasive diagnostics.
2. **Decompose Into Verifiable Tasks**: Break diagnosis and remediation into isolated tasks with explicit `acceptance_criteria` (e.g., error rate below threshold, schema contract verified, canary green).
3. **Gate High-Risk Mutations**: Any production state mutation, rollback, or traffic shift must open a Human-in-the-Loop approval gate (`request_human_approval`) with blast-radius and rollback notes.
4. **Leave Clean Shift Handover**: Record a `ProgressLedgerEntry` (`record_shift_progress`) detailing confirmed hypotheses, ruled-out causes, artifacts touched, and exact next-shift instructions.
