# TopoLens

**A Topology-Augmented Graph Learning Framework for Hidden Structural Patterns**

**Authors:** Shikhar Pandey and Ashlea Krasnansky  
**Affiliation:** West Virginia State University

## Overview

TopoLens studies how topological data analysis (TDA) can complement graph neural networks (GNNs) in graph classification. Message-passing GNNs can represent distinct graphs identically when their node features and local degrees are the same. This project combines a learned graph representation with topological information about connected components and loops.

The research includes an exact graph example and a reproducible synthetic experiment. It asks when structural information helps classification and whether it adds value beyond simpler graph features.

## Research questions

1. Can topology distinguish graphs that a constant-feature message-passing GNN represents identically?
2. Does adding a topological descriptor improve held-out classification in a controlled graph task?
3. Does that descriptor provide information beyond a simpler triangle-count feature?

## Method and results

The pilot uses **500 generated, connected graphs**, each with 20 vertices and degree 3. Labels indicate whether a graph contains a triangle. The data is split into 300 training, 100 validation, and 100 test graphs.

| Model or control | Test accuracy | Test AUROC |
| --- | ---: | ---: |
| GNN | 0.50 | 0.50 |
| GNN + connected-component feature | 0.50 | 0.50 |
| GNN + first-Betti feature | **1.00** | **1.00** |
| GNN + triangle count | **1.00** | **1.00** |

Results are consistent across five optimization seeds. They show that an explicit structural feature can recover a pattern missed by the tested GNN. In this graph family, **β₁ = 11 − triangle count**, so the topological feature does **not** outperform the simpler triangle-count control. This is a controlled proof of concept, not a real-world benchmark result.

## Run the experiment

Install the dependencies and run the standalone script:

```bash
python -m pip install numpy scikit-learn matplotlib
python TDA_GNN_Synthetic_Study.py
```

The script creates `TDA_GNN_Study_Results/` beside it. That folder contains the generated graph data, train/validation/test splits, metrics, predictions, filtration intervals, and figures. Random seeds and software versions are recorded in `results.json`.

## Project files

- `Topological_Data_Analysis_for_GNNs_Research_Paper.pdf` — full research paper.
- `TDA_GNN_Synthetic_Study.py` — reproducible experiment.
- `Topological_Data_Analysis_for_GNNs_Source_and_Pilot.zip` — editable paper source, figures, code, data, and recorded results.

## Next steps

Evaluate the framework on graph datasets with independently defined labels, and compare it with strong motif-count and higher-order graph baselines.
