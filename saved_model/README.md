# Cached models

Optional upstream and downstream checkpoints are written here. Checkpoints
are intentionally excluded from Git because they can be large and may depend
on the exact preprocessing pipeline.

The expected layout is:

```text
saved_model/
  <dataset>/
    predict_P_AY_X_<model>.pth
    predict_P_Yhat_X_<model>.pth
```

Use `--load-model` to reuse compatible checkpoints. Use
`--share-upstream-model --shared-upstream-model-root saved_model` to share the
bound-independent upstream model across bounds and seeds.
