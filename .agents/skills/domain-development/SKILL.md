---
name: lisa-tdi-domain-development
description: Develop and qualify LISA-TDI interfaces and domain functionality.
---

# Domain development

LISA time-delay interferometry observables, delay operators and detector response.

Read SPECIFICATIONS.md and ARCHITECTURE.md. Identify the interface and fixture affected by the task, implement the smallest complete change, test valid inputs and invalid boundaries, then document numerical or resource evidence when relevant. Run the repository checks in AGENTS.md.

## Domain workflow

Own measurement links, delay composition and LISA channel response. Consume noise and source contracts, not statistical inference implementations.

Use the implementation checkpoint in TODO.md and its acceptance evidence in DEV_PLAN.md. Establish a minimal independent fixture, then implement the selected capability. For computational changes, measure precision, memory and runtime on representative inputs. Keep documentation and test status synchronized.
