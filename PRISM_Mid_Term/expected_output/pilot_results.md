# Pilot check: TF-IDF cosine only (training partition, no model trained)

| Difficulty | PRs | Aligned / misaligned | High-risk share | ROC-AUC |
|---|---|---|---|---|
| Easy | 100 | 61 / 39 | 30% | 0.926 |
| Medium | 100 | 59 / 41 | 46% | 0.901 |
| Hard | 100 | 62 / 38 | 36% | 0.763 |
| All | 300 | 182 / 118 | 37% | 0.860 |

| Misalignment type | PRs | Mean cosine |
|---|---|---|
| none | 189 | 0.449 |
| partial | 44 | 0.135 |
| unrelated | 59 | 0.046 |
| vague | 8 | 0.000 |
