# Stronger fine-tuned MiniLM baseline vs SRAS-R v2.1 on SciFact (03_natural_pools_protocol.md, last section)

Grid and validation nDCG@10 (121 val queries): lr 2e-5: 0.691 / 0.705 / 0.730 (epochs 1/2/3); lr 5e-5: 0.709 / 0.725 / 0.724.
Chosen: lr 2e-5, 3 epochs. Test (300 queries): fine-tuned MiniLM 0.691 [0.647, 0.735]; +0.043 over MiniLM [+0.022, +0.065].
SRAS-R v2.1 minus fine-tuned MiniLM (paired, per query): seed 0 +0.048 [+0.016, +0.081]; seed 1 +0.032 [-0.001, +0.068]; seed 2 +0.029 [-0.003, +0.063];
seed 3 +0.026 [-0.007, +0.060]; seed 4 +0.045 [+0.014, +0.077]; mean of 5 seeds' per-query scores +0.036 [+0.006, +0.068].
Reading: SRAS-R is higher on average, but only 2 of 5 seeds are individually significant. Evidence is suggestive, not strong.
Cost note (not measured here): SRAS-R trains 297K parameters; the fine-tuned model updates about 22M.
