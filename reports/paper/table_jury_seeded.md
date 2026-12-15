**LLM judges on seeded errors (qwen4-35b-a3b multi explanations)**

| seeded error | explanations | gpt-oss-120b | qwen35-122b | gemma-4-31b | openbiollm-70b | panel | panel (qualified) | gpt-oss-120b without persona |
|---|---|---|---|---|---|---|---|---|
| direction flip | 50 | 100% | 100% | 100% | 32% | 100% | 100% | 100% |
| drop top1 | 50 | 100% | 98% | 100% | 2% | 100% | 100% | 100% |
| site swap | 50 | 100% | 100% | 100% | 42% | 100% | 100% | 100% |
| number | 50 | 100% | 100% | 100% | 0% | 100% | 100% | 100% |
| causal | 50 | 100% | 100% | 100% | 98% | 100% | 100% | 100% |
| mechanism | 50 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| stability | 50 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| false chemistry | 50 | 78% | 16% | 80% | 0% | 58% | 100% | 82% |
| true chemistry | 50 | 2% | 16% | 0% | 0% | 0% | 2% | 10% |
| none (clean): with unsupported | 50 | 0% | 0% | 0% | 0% | 0% | 0% | 2% |

Detection rate of the label each error should change. For true chemistry (a correct statement, the control) the rate is how often it is wrongly called a chemistry error.
