| Model              | vs                  |   Macro-F1 difference | 95% CI          |   p (not better) |
|:-------------------|:--------------------|----------------------:|:----------------|-----------------:|
| transformer_bitext | tfidf_lr            |                -0.061 | [-0.141, 0.006] |            0.964 |
| distilbert_full    | tfidf_lr            |                -0.026 | [-0.151, 0.094] |            0.696 |
| distilbert_full    | transformer_bitext  |                 0.035 | [-0.070, 0.142] |            0.268 |
| transformer_bitext | transformer_scratch |                 0.046 | [-0.012, 0.108] |            0.057 |
| transformer_bitext | bilstm_bitext       |                 0.06  | [-0.012, 0.122] |            0.05  |
| distilbert_full    | distilbert_frozen   |                 0.076 | [-0.028, 0.182] |            0.073 |
| minilm_lr          | tfidf_lr            |                 0.08  | [-0.039, 0.188] |            0.098 |
| mpnet_lr           | minilm_lr           |                 0.097 | [0.015, 0.186]  |            0.011 |
| mpnet_lr           | distilbert_full     |                 0.203 | [0.116, 0.297]  |            0     |