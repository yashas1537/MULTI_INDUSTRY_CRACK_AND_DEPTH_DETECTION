# RAG search test - CONCRETE

120 questions written by Qwen3-VL-2B from random passages; hit = the source page is in the top 6.
Chosen on Validation (even-numbered questions): **hybrid+rerank**.

| Method | Val recall@6 | Val MRR | Test recall@6 | Test MRR | s per question |
|---|---|---|---|---|---|
| dense (current) | 0.85 | 0.616 | **0.833** | 0.671 | 0.019 |
| bm25 | 0.85 | 0.671 | **0.833** | 0.695 | 0.007 |
| hybrid | 0.867 | 0.724 | **0.883** | 0.741 | 0.026 |
| dense+rerank | 0.883 | 0.706 | **0.867** | 0.72 | 0.89 |
| hybrid+rerank | 0.917 | 0.721 | **0.9** | 0.769 | 0.91 |
