# s1-mcp-router

> **Status:** Work in Progress (Stage-by-Stage Build)

**s1-mcp-router** is a lightweight, confidence-gated Model Context Protocol (MCP) tool router designed to solve **context bloat** and high latency in AI agents connected to dozens of tools.

Instead of passing full JSON schemas for every tool into an LLM on every request, the router places a fast **System 1 Decision Model (Kev)** in front of the agent to select only the relevant tool(s) with calibrated confidence scores before handing execution to a local LLM (**Ollama**) and **FastMCP**.

## Core Idea

```text
User Query ─▶ FastAPI Gateway ─▶ Kev (System 1) ─▶ Confidence Gate
                                                         │
             ┌───────────────────────┬───────────────────┴──────────────────┐
             ▼ (High Confidence)     ▼ (Medium Confidence)                  ▼ (Low / Out-of-Scope)
       Load Top-1 Schema       Load Top-3 Schemas                    Safe Direct Response
             └──────────┬────────────┘                                  (0 MCP Tools)
                        ▼
              Ollama + FastMCP Execution
```

## Project Structure

- `data/` — Dataset preparation (`BANKING77` + `out_of_scope`) and MCP tool registry generation.
- `training/` — LoRA fine-tuning and confidence calibration notebooks for `Kev-4B`.
- `mcp_server/` — Local `FastMCP` server exposing banking tools with `Pydantic` validation.
- `router/` — `FastAPI` gateway, decision engine, and three-way confidence routing logic.
- `benchmarks/` — Zero-shot baseline, latency, calibration (ECE), and token-savings evaluations.
- `tests/` — Unit and routing gate tests.

## Roadmap

- [x] **Stage 1:** Repository scaffolding and environment setup (`uv`)
- [ ] **Stage 2:** `BANKING77` dataset pipeline and 77-tool MCP registry
- [ ] **Stage 3:** Zero-shot baseline evaluation (Accuracy, ECE, Latency)
- [ ] **Stage 4:** `Kev-4B` LoRA fine-tuning and temperature scaling calibration
- [ ] **Stage 5:** `FastMCP` server, `Ollama` executor, and `FastAPI` gateway integration
- [ ] **Stage 6:** End-to-end benchmarking report (Token savings & Latency)

## License

MIT License.
