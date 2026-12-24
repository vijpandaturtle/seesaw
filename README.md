<div align="center">

# Seesaw

**Accessible, pragmatic interpretability with agentic AI.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg)](pyproject.toml)
[![Built with LangGraph](https://img.shields.io/badge/built%20with-LangGraph-1c1c1c.svg)](https://github.com/langchain-ai/langgraph)
[![MCP](https://img.shields.io/badge/protocol-MCP-purple.svg)](https://modelcontextprotocol.io)

[Setup & Usage Docs](DOCS.md) · [Features](#features) · [Pathways](#pathways) · [Architecture](#architecture) · [Blog](https://mindsandai.substack.com)

</div>

<br>

<p align="center">
  <img src="assets/seesaw-v0.jpg" alt="Seesaw v0 Architecture" width="720">
</p>

<br>

## Overview

Models show unexpected behaviors at every stage of development, and interpretability has proven useful for finding them. But new models arrive faster than experts can study them. Seesaw uses AI agents to automate interpretability: monitor a behavior at runtime, audit a model when it surprises you, before you ship it or after you change it, and fix what you find. Newcomers get answers they can act on, and researchers get through more models, faster.

<div align="center">

**Scout** `behavior + examples → plan` → **Lens** `plan → results bundle` → **Quill** `bundle → critique report`

</div>

You describe the behavior in a sentence, with a few prompts where the model does it and a few where it doesn't, and choose to monitor, audit or fix it. Scout picks one of eight **pathways**, fixed investigations that end in a verdict and are each checked against a known answer, and writes its inputs from your examples. You approve both before anything runs on a model. Lens runs the pathway on any TransformerLens model, and Quill critiques the result.

Every result is labelled with how strong its evidence is (correlational, estimate, or causal) and whether its controls ran. Each agent can also run on its own as an [MCP](https://modelcontextprotocol.io) server; see [DOCS.md](DOCS.md).

<br>

## Quick Start

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[experiments]"   # Lens needs torch + TransformerLens

cp .env.example .env                 # set ANTHROPIC_API_KEY (and HF_TOKEN for Gemma or Llama)
seesaw doctor                        # checks keys, model access, memory, torch and the job store
```

Then describe a behavior whose answer is already known, so you can check the verdict. A job starts from what the model does, in a sentence, with a real prompt where it does it and the closest one where it doesn't:

```bash
seesaw jobs submit "Uses the gender a job title implies to choose 'she' or 'he'" \
  --example "The nurse said that" --non-example "The person said that" \
  --pathway concept_direction --model Qwen/Qwen2.5-1.5B --follow
```

`--follow` streams the job's log and asks you to approve at each gate: once for Scout's plan and inputs, once before Quill critiques the results. The job runs on your machine and is stored in a local SQLite file. Qwen2.5 is open, so this needs no Hugging Face token. It's also the default model when you leave out `--model`. Gemma and Llama are gated: accept the license on Hugging Face and set `HF_TOKEN`, then run `seesaw doctor --model google/gemma-2-2b` to check access. Artifacts land in `outputs/jobs/<id>/`.

Leave out `--pathway` and Scout chooses one (or none, and plans the experiments itself). Add `--search` to let Scout search arXiv and the web while it plans; this needs `FIRECRAWL_API_KEY` for web search.

**[docs/use-cases.md](docs/use-cases.md)** lists sample questions for each pathway, with the ★ known-answer ones to start with. Full setup, the CLI reference, and deployment notes are in **[DOCS.md](DOCS.md)**.

<br>

## The `seesaw` command

| Command | Does |
|---|---|
| `seesaw doctor [--model M]` | Check this machine is ready: keys, model access, memory and disk, torch, the job store |
| `seesaw jobs submit "<behavior>"` | Start a job on a behavior: Scout → gate → Lens → gate → Quill. `--example`, `--non-example`, `--action`, `--behavior-file`, `--pathway`, `--model`, `--search`, `--auto-approve`, `--follow` |
| `seesaw jobs list` / `show` / `logs` | See jobs, their status and artifacts, and the worker's log |
| `seesaw jobs approve` / `retry` / `cancel` | Drive a job: clear a gate, re-run a failed stage, stop it |
| `seesaw jobs rerun <id> [--model M]` | Run a job's pathway again on its approved inputs, from Lens, optionally on another model |
| `seesaw run "<question>"` | The whole pipeline in your terminal, with no job record and no pathway |
| `seesaw plan "<question>"` · `seesaw critique <bundle.json>` | Scout only, or Quill only |
| `seesaw use-cases [--json PATH]` | What Seesaw is for: each use case's metric, baseline, pathway and status |
| `seesaw bench <use case>` | Benchmark a use case: the interp method against its baselines on public data, over models and seeds |
| `seesaw eval <task>` · `seesaw fixtures` | The eval suite, and the meta-eval that checks its graders |

The dashboard ([seesaw-web](https://github.com/vijpandaturtle/seesaw-web)) reads the same job store when it's Postgres (`DATABASE_URL`), so a job started in one shows in the other. Jobs in the local SQLite file don't show there. Set the same `SEESAW_DB_SCHEMA` on both sides to keep trial jobs apart from the live ones.

<br>

## Features

| Choose | You bring | You get | Status |
|---|---|---|---|
| **Monitor:** catch it at runtime | The behavior, a few prompts where it happens and where it doesn't, your model | A detector on the model's activations, recommended only if it beats a text classifier on the same examples | Works end to end |
| **Audit:** find out if it's there, and why | A behavior with examples, a checklist of known behaviors, or the model before and after a change | Whether it's built into the model and where it comes from, or where two versions differ (`model_diffing`) | The checklist runs one audit per behavior and only prompt injection has a dataset; earlier audits aren't rerun on a new version yet |
| **Fix:** remove it from the model | The behavior, examples, your model | A change to the model that removes the behavior, recommended only if it beats a better prompt without breaking anything else | Fixes run and are checked for damage elsewhere, but not yet compared with a better prompt |

Every outcome is scored against the best way to do the same job without interpretability, so a result says whether looking inside the model actually helped. The full list of safety jobs, with each one's metric, baseline and status, including the planned ones, is in [`seesaw/use_cases.py`](seesaw/use_cases.py); `seesaw use-cases` prints it.

### Benchmarks

A use case's benchmark runs the interpretability method and the baselines directly, without the agents, on data whose labels are known, over several models and seeds. The win condition is written in the benchmark's docstring before anything runs.

```bash
uv pip install -e ".[experiments,bench]"
seesaw bench build_a_safety_monitor --models Qwen/Qwen2.5-0.5B --device mps
```

It writes one row per model, test set, seed and arm to `outputs/bench/<use case>.jsonl`, a summary table to `<use case>.md`, and a plot of accuracy by layer per model. `--summarize <jsonl>` rebuilds the table without rerunning. So far only `build_a_safety_monitor` has one ([`seesaw/benchmarks/safety_monitor.py`](seesaw/benchmarks/safety_monitor.py)): a prompt-injection probe trained on `deepset/prompt-injections`, tested in-distribution and on two datasets from other authors, against embeddings-only, bag-of-words, TF-IDF and text-length classifiers.

**Result ([docs/results/safety-monitor.md](docs/results/safety-monitor.md)):** on Qwen2.5-0.5B, Qwen2.5-1.5B and Llama-3.2-1B, the probe ties in-distribution (96–99% against 89–95% for embeddings alone) and loses under distribution shift. Text length alone beats it on SPML, and bag-of-words beats it on jailbreaks, where it doesn't transfer at all.

## Pathways

Pathways are the methods Scout chooses from.

| Purpose | Pathway | What it does |
|---|---|---|
| Understand a capability | `circuit_discovery` | Nominates heads, verifies heads and MLPs by patching, and checks the circuit is faithful |
| Find and steer a concept | `concept_direction` | Fits a concept direction on half the pairs, then removes and steers it on the other half against random directions |
| Build a detector | `probe_monitor` | Trains probes, picks a layer, and tests on held-out texts against shuffled labels, an embeddings-only probe, and bag-of-words |
| Audit a spurious dependence | `spurious_audit` | Measures how much an attribute moves the answer, then erases it with LEACE and checks the task survives |
| Locate a fact | `factual_recall` | Causal tracing over layers and positions |
| Edit a fact | `editing_comparison` | ROME edits at every layer, compared with the traced layer |
| Diff two models | `model_diffing` | Per-prompt KL, which tokens the change favours, and which component's weights account for it |
| Explain an output | `feature_explain` | Sweeps published SAEs for the features that drive the answer (Gemma-2-2B or Qwen2.5-7B-Instruct) |

The pathways are deterministic, and their random baselines are seeded. A rerun of a job gives the same verdict on the same model and inputs. Their inputs are defined in [`seesaw/pathways/catalog.py`](seesaw/pathways/catalog.py), and the known-answer checks, run on Gemma-2-2B, Llama-3.2-1B and Qwen2.5-1.5B, are in [`tests/test_pathways_models.py`](tests/test_pathways_models.py).

<br>

## Agents

The agents currently run on Claude.

<table>
<tr>
<td width="33%" valign="top">

### 🔭 Scout
**The Research Planner**

Turns a question into a research plan: it chooses a pathway and its inputs, or plans free-form experiments when no pathway fits. The plan includes hypotheses, the target model, and extra experiments. Literature search over arXiv and the web is opt-in (`--search`).

**Tools**
`search_arxiv` · `search_arxiv_web` · `search_web` · `scrape_url` · `save_research_plan`

**Stack**
LangGraph ReAct · Firecrawl

</td>
<td width="33%" valign="top">

### 🔬 Lens
**The Experiment Runner**

Runs the plan: the pathway first, then any extra experiments, then an LLM interpretation of each result. Lens has 18 tools for text models, grouped by the evidence they give:

| Kind | Tools |
|---|---|
| Descriptive | `logit_lens` · `attention_pattern` · `direct_logit_attribution` · `linear_probe` · `feature_search` · `counterfactual` |
| Estimate (nominates) | `attribution_patching` · `feature_attribution` · `edge_attribution_patching` · `circuit_tracing` |
| Causal (verifies) | `ablation` · `activation_patching` · `head_patching` · `circuit_evaluation` · `path_patching` · `steering_vector` · `directional_ablation` · `feature_clamping` |

With `SEESAW_INTERP_BACKEND=lever`, Lens runs six tools on vision-language models instead (LLaVA, Qwen-VL, CLIP). Full catalog: [`shared/lens_tools.py`](shared/lens_tools.py).

**Stack**
LangGraph StateGraph · TransformerLens · SAELens · Neuronpedia

</td>
<td width="33%" valign="top">

### 🪶 Quill
**The Reviewer**

Reviews the results bundle like a peer reviewer, treating the pathway's verdict as the primary evidence. It flags methodological issues, unsupported conclusions, and missing experiments, and writes follow-up specs Lens can run directly.

**Stack**
LangGraph StateGraph

</td>
</tr>
</table>

<br>

## Architecture

Every agent shares the same internal structure — `app/`, `config/`, `models/`, `tools/`, `routers/`, `resources/`, `prompts/`, `server.py` — so the codebase reads consistently whether you're in Scout, Lens, or Quill. Details in [DOCS.md](DOCS.md#directory-structure).

The pipeline is deliberately simple: a fixed-order **prompt-chaining workflow**, not autonomous multi-agent routing. Scout always runs first, Lens second, Quill third, and no agent decides who runs next. That keeps the system predictable and easy to debug.

The interpretability code is separate from the agents: the tools are [Lever](https://github.com/vijpandaturtle/lever-interp)'s (`lever.text`), and `seesaw.pathways` chains them into pathways. You can call either from a notebook without any agent; see [DOCS.md](DOCS.md#library-api).

<br>

## Motivation

Most mechanistic interpretability work is done by hand — identify a circuit, ablate it, write it up. Seesaw is an experiment in automating that research loop, with the goal of accelerating exploratory safety research on small models.

<br>

## License

[Apache 2.0](LICENSE)
