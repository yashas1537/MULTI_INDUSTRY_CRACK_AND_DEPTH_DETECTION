# Severity re-check for solar2 (app conf 0.2)

Validation list: 650 pictures. Model levels (solar2) vs ground-truth levels.

| Class | A: current 'large' % (solar1 val) | B: 'large' % on solar2 val | val pictures with class |
|---|---|---|---|
| Physical Damage | 48.8 | 55.3 | 193 |
| Defective | 98.1 | 96.5 | 196 |
| Dusty | 74.3 | 94.3 | 148 |
| Bird Drop | 37.7 | 100.0 | 109 |
| Snow | 49.0 | 100.0 | 89 |

VALIDATION agreement: A same level 76.2 % (within one 94.5 %), B same level 71.2 % (within one 94.9 %).
**Chosen: A (keep current rules - no change needed)** (B must beat A by more than 0.5 points).

## Test - measured only

| Test set | pictures | same level | within one level |
|---|---|---|---|
| test_old | 328 | 72.3 % | 96.6 % |
| test_old_clean | 229 | 77.3 % | 95.6 % |
| test_new_all | 324 | 75.9 % | 92.6 % |
