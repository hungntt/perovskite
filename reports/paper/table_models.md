**Explanation quality with three open-weight LLMs (explain50)**

| model | mode | faithful | fallback | Critic flagged | with unsupported | NUMBER_MISMATCH | latency (s) |
|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | multi | 100.0% ± 0.0% | 0.0% ± 0.0% | 0% | 0.0% ± 0.0% | 0 | 9.3 |
| qwen4-35b-a3b | multi_nocritic | 100.0% ± 0.0% | 0.0% ± 0.0% |  | 0.0% ± 0.0% | 0 | 9.2 |
| qwen4-35b-a3b | single | 98.0% ± 2.0% | 0.0% ± 0.0% |  | 92.0% ± 2.0% | 84 | 12.9 |
| qwen4-35b-a3b | llm_only | 0.0% ± 0.0% | 0.0% ± 0.0% |  | 100.0% ± 0.0% | 561 | 13.7 |
| gpt-oss-20b | multi | 100.0% ± 0.0% | 0.0% ± 0.0% | 0% | 0.0% ± 0.0% | 0 | 7.0 |
| gpt-oss-20b | multi_nocritic | 100.0% ± 0.0% | 0.0% ± 0.0% |  | 0.0% ± 0.0% | 0 | 7.0 |
| gpt-oss-20b | single | 42.7% ± 7.0% | 0.0% ± 0.0% |  | 37.3% ± 6.1% | 4 | 6.0 |
| gpt-oss-20b | llm_only | 0.0% ± 0.0% | 0.0% ± 0.0% |  | 100.0% ± 0.0% | 188 | 5.3 |
| gemma-4-26b-a4b | multi | 100.0% ± 0.0% | 0.0% ± 0.0% | 0% | 0.0% ± 0.0% | 0 | 29.6 |
| gemma-4-26b-a4b | multi_nocritic | 100.0% ± 0.0% | 0.0% ± 0.0% |  | 0.0% ± 0.0% | 0 | 27.8 |
| gemma-4-26b-a4b | single | 98.0% ± 3.5% | 0.0% ± 0.0% |  | 0.0% ± 0.0% | 0 | 15.7 |
| gemma-4-26b-a4b | llm_only | 0.0% ± 0.0% | 0.0% ± 0.0% |  | 100.0% ± 0.0% | 0 | 8.9 |

Same tools, prompts, Critic and scoring; only the LLM changes. Judge `gpt-oss-120b` for every model. 50 out-of-fold compositions × 3 repeats; latency is the median per query. Exact McNemar on repeat 0, multi vs single (faithful / no unsupported sentence): qwen4-35b-a3b p = 0.5 / 5.7e-14; gpt-oss-20b p = 4.7e-10 / 4.8e-07; gemma-4-26b-a4b p = 1 / 1. The Critic flagged no first draft, so multi and multi_nocritic give the same explanations for every model. LLM-only ΔHf MAE vs DFT (eV/atom): qwen4-35b-a3b 0.933; gpt-oss-20b 1.335; gemma-4-26b-a4b 0.763; the system's is 0.097 whichever LLM writes the text.
