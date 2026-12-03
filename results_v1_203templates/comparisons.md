| Model              | vs                  |   Macro-F1 difference | 95% CI          |   p (not better) |
|:-------------------|:--------------------|----------------------:|:----------------|-----------------:|
| transformer_bitext | tfidf_lr            |                -0.065 | [-0.138, 0.026] |            0.91  |
| distilbert_full    | tfidf_lr            |                 0.084 | [-0.024, 0.213] |            0.068 |
| distilbert_full    | transformer_bitext  |                 0.149 | [0.039, 0.246]  |            0.005 |
| transformer_bitext | transformer_scratch |                 0.074 | [-0.021, 0.161] |            0.066 |
| transformer_bitext | bilstm_bitext       |                 0.025 | [-0.059, 0.118] |            0.29  |
| distilbert_full    | distilbert_frozen   |                 0.011 | [-0.101, 0.115] |            0.426 |