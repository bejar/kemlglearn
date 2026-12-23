# Examples

Demo scripts for the `kemlglearn` modules. They are interactive (they open
matplotlib windows), so run them from a checkout with the repository root on
`PYTHONPATH`:

```sh
python examples/cluster_demo.py
```

| Script | Shows |
|---|---|
| `cluster_demo.py` | `KMedoidsFlexible` on synthetic data |
| `consensus_demo.py` | `MeanPartitionClustering` consensus clustering |
| `feature_selection_demo.py` | `LaplacianScore` feature ranking |
| `metrics_demo.py` | Jeffrey divergence index, `Xu` and quantization error estimators |
| `preprocessing_demo.py` | `Discretizer` with equal-width and equal-frequency bins |
