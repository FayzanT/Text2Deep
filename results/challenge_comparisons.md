| Model              | vs                  |   Macro-F1 difference | 95% CI           |   p (not better) |
|:-------------------|:--------------------|----------------------:|:-----------------|-----------------:|
| transformer_bitext | tfidf_lr            |                -0.093 | [-0.135, -0.053] |            1     |
| distilbert_full    | tfidf_lr            |                -0.017 | [-0.077, 0.038]  |            0.729 |
| distilbert_full    | transformer_bitext  |                 0.075 | [0.016, 0.135]   |            0.007 |
| transformer_bitext | transformer_scratch |                 0.007 | [-0.031, 0.046]  |            0.356 |
| transformer_bitext | bilstm_bitext       |                 0.075 | [0.026, 0.128]   |            0.002 |
| distilbert_full    | distilbert_frozen   |                -0.004 | [-0.046, 0.036]  |            0.604 |
| minilm_lr          | tfidf_lr            |                 0.082 | [0.032, 0.138]   |            0.001 |
| mpnet_lr           | minilm_lr           |                -0.03  | [-0.070, 0.009]  |            0.931 |
| mpnet_lr           | distilbert_full     |                 0.07  | [0.023, 0.121]   |            0.001 |