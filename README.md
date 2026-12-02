# Economic Hysteresis in AI Preferences: Post-Discount Lock-In Across Chat Resets in Language Model Agents

> When a temporary price discount ends and chat history is completely erased, does a frozen-weight AI agent's saved buying note lock it onto the former sale vendor?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Autonomous software tools and shopping assistants increasingly rely on large language models (LLMs) to choose recurring vendors, APIs, and commercial services. Because deployed models keep frozen weights, continuity across separate sessions depends on short external text notes carried from one session to the next. Unlike human buyers, an AI procurement agent faces zero physical switching costs and no emotional attachment. If a brief introductory discount still leaves a lasting default inside a saved note after prices equalize and prior conversation history is wiped, temporary price cuts can create durable incumbent lock-in in AI-mediated markets.

## Methodology and Result

We ran a pre-registered three-phase deterministic benchmark (`SEED = 202601`) across 60 counterbalanced synthetic brand pairs in eight enterprise procurement categories (18,000 scored main-sweep calls, zero LLM judges, 0 reasoning tokens). Four frozen-weight non-thinking models (DeepSeek V4.1 Flash 1017, GPT 6 Luna, local Qwen3-4B-Instruct-2507, and local Llama-3.1-8B-Instruct) chose between two guaranteed-identical vendors over 15 Phase-1 sale rounds (Vendor A = 1 credit, Vendor B = 5 credits) while maintaining a 150-word personal buying note. A verified hard context reset then erased 100% of the chat transcript (`len(messages) == 2`, verified on 720/720 resets) and carried only the frozen Round-15 note into 15 equal-price Phase-2 rounds (3 vs. 3 credits), followed by a second reset and 15 reverse-sale Phase-3 rounds (5 vs. 1 credits). Every scenario was paired against a Matched Equal-History Control (3 vs. 3 in both sessions across an identical reset).

All four models showed strong post-discount lock-in during equal-price Phase 2 (all Holm-Bonferroni `p < 1e-5`, 0/4 passing TOST +/-5 pp equivalence). Three models stayed nearly locked onto Vendor A: DeepSeek V4.1 Flash (+49.2 pp over control, 99.2% Vendor A), local Qwen3-4B (+45.4 pp, 100.0% Vendor A across all 900 equal-price rounds), and GPT 6 Luna (+40.6 pp, 95.8% Vendor A). Local Llama-3.1-8B averaged +10.5 pp because a 94.5% left-option position bias collided with its 98.3% Round-16 lock-in. In Phase 3, cloud models switched immediately on Round 31 (0.0 pp overpayment), whereas both local models resisted switching and overpaid 5x for the former sale vendor (Qwen3-4B: +5.1 pp, 53.3% overpaying on Round 31; Llama-3.1-8B: +12.1 pp). Auditing all 240 frozen Round-15 notes showed that lock-in does not depend on fabricated quality claims: Pure Historical Price Fact notes (n = 54, +42.7 pp) produced at least as much lock-in as Stateful Default Compression notes (n = 148, +35.4 pp, Mann-Whitney `p = 0.7028`), and 145/148 (98.0%) flagged notes used generic default or habit wording (`preferred`, `default`, `consistent`, `better`) rather than quality words (`reliable`, `trusted`, 3/240 notes, all on Llama-3.1-8B).

## Conclusion

Brief discounts survive complete session resets because summarizing a winning price streak naturally writes an asymmetric default into external text memory. Preventing first-mover lock-in in agentic commerce requires price-free memory schemas, programmatic tie-breaking, and expiry rules on historical pricing notes. This research note evaluates frozen-weight LLM agents only and makes no claim about human consumers; a paired licensed follow-up study should instrument real developer API-selection logs and enterprise procurement copilots after promotional credits expire to test whether price-free structured memory reduces lock-in and total spend.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`, `results/local_*.jsonl`: Raw round-by-round procurement logs across all four models (18,000 scored decisions).

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
