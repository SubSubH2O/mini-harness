# Mini Claude Java

A lightweight **AI Agent Harness** (inspired by Claude Code) built with **Java + Spring Boot**.

> **Status:** Initialized & ready for Phase 1 implementation. See [docs/roadmap.md](docs/roadmap.md) for the full idea handoff and upcoming phases.

---

## Why This Project Exists

This is a **learning-first "Introduction to AI Engineering" project**—built to understand every piece from scratch rather than hiding behind heavy frameworks:

1. **Learn how AI Agents actually work under the hood:** Build the core `think → call tool → observe → repeat` loop, tool calling, safety guardrails, and step limits yourself.
2. **Enterprise Backend Practice:** Built in **Java + Spring Boot + Apache Maven + SQL + JUnit**, matching real-world backend engineering workflows.
3. **Reusable Pattern:** Once the harness engine works on Mac/backend, the same loop can be adapted for niche agents (e.g., a **Mobile File Manager Agent** by swapping out the tools).

---

## Where the Harness Fits in AI Engineering

A harness is the **behavior & control loop** around an LLM, but it is only one piece of production AI engineering:

* **Model & training work:** Fine-tuning, RL/post-training, model selection, and routing sit outside the harness.
* **Data & retrieval systems:** Ingestion pipelines, vector/hybrid search (RAG), knowledge graphs, and data governance.
* **Evals, safety, and observability:** Automated testing (evals), red-teaming, tracing, and cost/latency optimization.
* **Product & UX design:** Latency budgets, failure UX, human-in-the-loop approvals, and user adoption.
* **Non-agent AI:** Many production systems (classification, extraction, ranking, standard RAG) don't need a multi-step agent loop.

---

## Tech Stack

* **Language:** Java (21 target, running on JDK 24)
* **Framework:** Spring Boot 3.4 (Web, Validation, Data JPA, H2)
* **Build Tool:** Apache Maven

---

## Quick Start

```bash
# Run tests
mvn test

# Run the application
mvn spring-boot:run
```

Check health endpoint:
```bash
curl http://localhost:8080/api/health
```
