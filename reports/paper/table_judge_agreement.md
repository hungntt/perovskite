**Evaluation judge: qwen4-35b-a3b (self-judging) vs gpt-oss-120b on the qwen4-35b-a3b explanations**

| mode | sentences judged | agreement | Cohen's κ | unsupported (qwen4-35b-a3b) | unsupported (gpt-oss-120b) |
|---|---|---|---|---|---|
| multi | 405 | 100% | n/a | 0% | 0% |
| multi_nocritic | 405 | 100% | n/a | 0% | 0% |
| single | 720 | 85% | 0.55 | 14% | 27% |
| llm_only | 611 | 92% | 0.40 | 90% | 97% |

Non-SHAP sentences only; the judge's verdict alone, without the deterministic Critic codes. κ is n/a when both judges give a single class.
