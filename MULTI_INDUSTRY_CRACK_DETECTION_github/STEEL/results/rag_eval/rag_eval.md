# RAG search test - STEEL

120 questions written by Qwen3-VL-2B from random passages; hit = the source page is in the top 6.
Chosen on Validation (even-numbered questions): **hybrid+rerank**.

| Method | Val recall@6 | Val MRR | Test recall@6 | Test MRR | s per question |
|---|---|---|---|---|---|
| dense (current) | 0.917 | 0.701 | **0.85** | 0.657 | 0.017 |
| bm25 | 0.883 | 0.762 | **0.8** | 0.633 | 0.004 |
| hybrid | 0.883 | 0.784 | **0.867** | 0.703 | 0.021 |
| dense+rerank | 0.933 | 0.838 | **0.85** | 0.707 | 1.025 |
| hybrid+rerank | 0.95 | 0.854 | **0.9** | 0.746 | 1.043 |
