| Model              | vs                  |   Macro-F1 difference | 95% CI           |   p (not better) |
|:-------------------|:--------------------|----------------------:|:-----------------|-----------------:|
| transformer_bitext | tfidf_lr            |                -0.091 | [-0.130, -0.053] |            1     |
| distilbert_full    | tfidf_lr            |                 0.051 | [0.010, 0.093]   |            0.004 |
| distilbert_full    | transformer_bitext  |                 0.142 | [0.099, 0.186]   |            0     |
| transformer_bitext | transformer_scratch |                 0.004 | [-0.036, 0.041]  |            0.426 |
| transformer_bitext | bilstm_bitext       |                 0.031 | [-0.011, 0.075]  |            0.072 |
| distilbert_full    | distilbert_frozen   |                 0.031 | [-0.003, 0.064]  |            0.036 |
| minilm_lr          | tfidf_lr            |                 0.06  | [0.020, 0.105]   |            0.002 |
| mpnet_lr           | minilm_lr           |                 0.077 | [0.050, 0.106]   |            0     |
| mpnet_lr           | distilbert_full     |                 0.085 | [0.054, 0.123]   |            0     |