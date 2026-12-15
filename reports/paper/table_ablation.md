**Explanation ablation on explain50**

| mode | faithful | faithful r0 [95% CI] | fallback | unsupported sentences | NUMBER_MISMATCH | latency median (s) | LLM calls |
|---|---|---|---|---|---|---|---|
| multi | 100.0% ± 0.0% | 100% [100%, 100%] | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 9.3 | 3.0 |
| multi_nocritic | 100.0% ± 0.0% | 100% [100%, 100%] | 0.0% ± 0.0% | 0.0% ± 0.0% | 0 | 9.2 | 3.0 |
| single | 100.0% ± 0.0% | 100% [100%, 100%] | 0.0% ± 0.0% | 21.7% ± 1.5% | 84 | 12.9 | 1.0 |
| llm_only | 0.0% ± 0.0% | 0% [0%, 0%] | 0.0% ± 0.0% | 88.2% ± 1.3% | 561 | 13.7 | 1.0 |

`qwen4-35b-a3b`, 50 out-of-fold compositions × 3 repeats (temperature 0.2). Exact McNemar on repeat 0: multi vs multi_nocritic: p = 1; multi vs single: p = 1; multi vs llm_only: p = 1.8e-15. Unsupported sentence: a deterministic Critic code, or the judge `gpt-oss-120b` finds no support in the evidence. LLM-only ΔHf estimates: MAE 0.933 eV/atom vs DFT, against 0.097 for the system.
