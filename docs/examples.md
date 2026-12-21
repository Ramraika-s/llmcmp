# Examples & Starter Templates

Every built-in `lcmp init --template <name>` is also available as a runnable directory under `examples/`.

| Directory / Template | Focus | Files |
| --- | --- | --- |
| `examples/quant-bench/` | 25-case Q8 vs Q4 regression benchmark + 5-case judge suite | `eval.yaml`, `eval_judge.yaml`, `schemas.py` |
| `examples/json-extraction/` (`--template json-extraction`) | Pydantic v2 `Invoice` & `SupportTicket` extraction + TPS gate | `eval.yaml`, `schemas.py` |
| `examples/tool-calling/` (`--template tool-calling`) | Multi-tool routing, strict typed args, negative no-tool check | `eval.yaml` |
| `examples/rag-groundedness/` (`--template rag-groundedness`) | Local `llm_judge` faithfulness, citation regex, abstention | `eval.yaml` |
| `examples/code-generation/` (`--template code-generation`) | Python signature regex, stub rejection (`TODO`/`pass`), TPS gate | `eval.yaml` |
| `examples/ci-gate/` (`--template ci-gate`) | Fast 5-case smoke gate + GitHub Actions workflow | `eval.yaml`, `schemas.py`, `llmcmp-workflow.yml` |

## List & Scaffold Templates

```bash
lcmp init --list-templates
lcmp init my-suite --template json-extraction --offline
```

## Validate Any Example Offline

```bash
lcmp validate examples/quant-bench/eval.yaml
lcmp validate examples/json-extraction/eval.yaml
lcmp validate examples/tool-calling/eval.yaml
```
