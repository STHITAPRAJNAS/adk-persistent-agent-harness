---
name: release_governance
description: Enterprise release readiness, compliance gating, A2A specialist delegation, and post-deploy verification protocol.
tags: [release, deployment, compliance, hitl, a2a]
---

# Release Governance Skill

Follow this protocol for multi-stage production deployments:

1. **Readiness & Dependency Audit**: Verify upstream task dependencies and run pre-deploy checks via registered MCP tools or A2A release specialists.
2. **Mandatory Approval Gate**: Production releases require a verified Human-in-the-Loop approval ticket (`request_human_approval`) before triggering deployment execution.
3. **Independent Post-Deploy Verification**: Do not mark a release goal complete until the independent `verifier_subagent` confirms all acceptance criteria pass without error.
4. **Playbook Capture**: When a novel deployment recovery sequence succeeds, register it as a reusable procedural playbook (`register_procedural_playbook`) for future shifts.
