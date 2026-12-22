# VLM severity test - CONCRETE

Reference = rule-based severity from the TRUE crack mask (Low / Medium / High; Critical counted as High).
Pictures per level: val {'Low': 8, 'Medium': 8, 'High': 8}, test {'Low': 8, 'Medium': 8, 'High': 8}. Chosen on Validation: **4B|current**.

| Model / prompt | Val exact | Val within one | Test exact | Test within one | Test answers L/M/H/none | s per picture | GPU GB |
|---|---|---|---|---|---|---|---|
| 2B|current | 0.333 | 0.917 | **0.292** | 1.0 | 0/21/3/0 | 13.0 | 1.96 |
| 2B|new | 0.333 | 0.917 | **0.333** | 0.917 | 0/12/12/0 | 16.4 | 1.97 |
| 4B|current | 0.5 | 0.833 | **0.375** | 0.792 | 0/14/10/0 | 29.2 | 3.36 |
| 4B|new | 0.5 | 0.75 | **0.5** | 0.833 | 0/8/16/0 | 21.3 | 3.38 |
