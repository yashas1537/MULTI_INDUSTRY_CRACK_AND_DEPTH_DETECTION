# VLM severity test - STEEL

Reference = rule-based severity from the TRUE crack mask (Low / Medium / High; Critical counted as High).
Pictures per level: val {'Low': 8, 'Medium': 8, 'High': 8}, test {'Low': 8, 'Medium': 8, 'High': 8}. Chosen on Validation: **2B|new**.

| Model / prompt | Val exact | Val within one | Test exact | Test within one | Test answers L/M/H/none | s per picture | GPU GB |
|---|---|---|---|---|---|---|---|
| 2B|current | 0.391 | 0.957 | **0.292** | 0.958 | 0/22/2/0 | 19.7 | 1.78 |
| 2B|new | 0.391 | 1.0 | **0.375** | 1.0 | 0/23/1/0 | 9.7 | 1.79 |
| 4B|current | 0.391 | 0.87 | **0.292** | 0.875 | 1/16/7/0 | 16.2 | 3.12 |
| 4B|new | 0.391 | 0.826 | **0.458** | 0.875 | 0/12/12/0 | 11.5 | 3.14 |
