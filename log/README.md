# Experiment logs

`exp_config/` contains version-controlled dataset/metric defaults. Runtime
directories are generated as:

```text
log/<dataset>/<algorithm>/<metric>-<bound>-<model>-<timestamp>/
  config.json
  metrics.jsonl
```

The final JSONL record contains accuracy, fairness disparity, training time,
and the data-distortion measurements used in the experiments.
