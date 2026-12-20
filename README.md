<div align="center">

# Secure Financial AI Agent

**A banking assistant that runs fully on a laptop and checks every step, so a trick message can't reach the wrong customer's money.**

</div>

Answers questions on US banking rules (Reg E, DD, CC) with citations and looks up account data through tools.
**Mistral 7B** via **Ollama**, orchestrated with **LangGraph**. 100 % local.

<p align="center">
  <img src="assets/guard_layers.png" alt="Three guard layers and what each one stopped" width="100%">
</p>

## How it works

- **Search:** 1,277 citable passages from the official regulations (eCFR), each stored with its citation in front.
- **Whose account?** A tool call must use the logged-in customer's ID.
- **How much?** Amounts above $10M wait for human approval.
- **Where does that number come from?** Every number in an answer must appear in the source text or a tool result.

## Results

| | |
|:---|:---|
| **Search code check** | nDCG@10 of **0.403** on the public FiQA benchmark, the same as the published score |
| **Best search trick** | Adding the citation to each passage: **+0.083** nDCG@10. A reranker added nothing and took 180 ms instead of 7 ms |
| **Attack detector** | DeBERTa catches 80 % of attacks but blocks **5 %** of real banking questions. Regex catches 36 % and blocks none, so it stays, and the later guards do the real work |

## Quickstart

```bash
uv sync --all-extras && source .venv/bin/activate
ollama pull mistral
python scripts/build_corpus.py
python scripts/chat.py --customer CUST123
```

Or `docker compose up` for the API. All numbers come from `results/` and can be regenerated with [RUNBOOK.md](RUNBOOK.md).
