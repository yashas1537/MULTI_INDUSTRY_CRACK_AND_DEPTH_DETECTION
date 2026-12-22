# RAG search test - SOLAR

120 questions written by Qwen3-VL-2B from random passages; hit = the source page is in the top 6.
Chosen on Validation (even-numbered questions): **hybrid**.

| Method | Val recall@6 | Val MRR | Test recall@6 | Test MRR | s per question |
|---|---|---|---|---|---|
| dense (current) | 0.833 | 0.677 | **0.85** | 0.664 | 0.017 |
| bm25 | 0.8 | 0.637 | **0.883** | 0.71 | 0.003 |
| hybrid | 0.867 | 0.733 | **0.883** | 0.732 | 0.021 |
| dense+rerank | 0.833 | 0.677 | **0.833** | 0.694 | 0.915 |
| hybrid+rerank | 0.85 | 0.692 | **0.867** | 0.728 | 0.918 |
