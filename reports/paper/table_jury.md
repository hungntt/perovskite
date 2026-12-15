**LLM judge panel vs the automatic metrics (repeat 0 of explain50)**

| model | panel | mode | n | faithful (panel) | faithful (automatic) | with unsupported (panel) | with unsupported (automatic) | with chemistry error (panel) |
|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | multi | 50 | 100% | 100% | 0% | 0% | 0% |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | multi_nocritic | 50 | 100% | 100% | 0% | 0% | 0% |
| qwen4-35b-a3b | gpt-oss-120b, gemma-4-31b | single | 50 | 100% | 100% | 88% | 90% | 6% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | multi | 50 | 100% | 100% | 2% | 0% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | multi_nocritic | 50 | 100% | 100% | 2% | 0% | 0% |
| gpt-oss-20b | qwen35-122b, gemma-4-31b | single | 50 | 100% | 98% | 30% | 44% | 2% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | multi | 50 | 100% | 100% | 2% | 0% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | multi_nocritic | 50 | 100% | 100% | 2% | 0% | 0% |
| gemma-4-26b-a4b | gpt-oss-120b, qwen35-122b | single | 50 | 100% | 100% | 8% | 0% | 0% |

Judges: gpt-oss-120b (gpt-oss), qwen35-122b (qwen), gemma-4-31b (gemma), openbiollm-70b (llama). Each generator is scored by the judges from the other model families that passed the seeded-error test (majority vote). Automatic: rule-based faithfulness; Critic codes plus the fixed evaluation judge for unsupported sentences.
