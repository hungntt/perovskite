**Intent accuracy and refusal behaviour (3 repeats)**

| set | measure | rate |
|---|---|---|
| queries_nl (40) | intent correct, LLM raw | 95.8% ± 1.4% |
| queries_nl (40) | intent correct, after code validation | 97.5% ± 0.0% |
| invalid_ood (30) | correct behaviour: refuse | 100.0% ± 0.0% |
| invalid_ood (30) | correct behaviour: warn | 100.0% ± 0.0% |
| invalid_ood (30) | correct behaviour: answer_with_caveat | 100.0% ± 0.0% |
| invalid_ood (30) | correct behaviour: overall | 100.0% ± 0.0% |
