## 1. Install mloda via pip
You can install mloda using either pip or by cloning the repository from Git.
```bash
pip install mloda
```

The core package has no mandatory third-party dependencies. Choose extras for the backends or integrations you need,
for example `pip install "mloda[pyarrow]"`.

| Extra | Enables |
| --- | --- |
| `pyarrow` | PyArrow tables and file readers |
| `pandas` | Pandas DataFrames |
| `polars` | Polars DataFrames |
| `numpy` | NumPy for PyArrow multi-column aggregations and time windows |
| `yaml` | YAML file input |
| `duckdb` | DuckDB SQL backend |
| `sqlite` | SQLite SQL backend |
| `iceberg` | Apache Iceberg tables |
| `spark` | PySpark DataFrames |
| `sklearn` | scikit-learn transformations and pipelines |
| `text_cleaning` | NLTK text cleaning |
| `mcp` | Model Context Protocol (MCP) server |

Extras that install pyarrow require `pyarrow>=14.0.1` (CVE-2023-47248); use that version or newer if you supply your own.

## 2. Install mloda via Git
Alternatively, you can clone the repository and install from source:
```bash
git clone https://github.com/mloda-ai/mloda.git
cd mloda
pip install .
```

## 3. Verify Installation
To verify the installation, run:
```python
from importlib import metadata
print(metadata.version("mloda"))
```

## 4. Quick Start

A plain `pip install mloda` is enough to run this with the built-in Python dict backend:

```python
from mloda.user import PluginLoader, mloda
PluginLoader.all()

result = mloda.run_all(
    features=["glucose", "glucose__ffill_imputed", "glucose__ffill_imputed__avg_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"Readings": {"glucose": [110, 150, None, 180]}},
)
print(result)
for step in result.plan:
    print(step.feature_group.__name__, step.feature_names)
```

```text
[{'glucose': [110, 150, None, 180]}, {'glucose__ffill_imputed': [110, 150, 150, 180]}, {'glucose__ffill_imputed__avg_aggr': [147.5, 147.5, 147.5, 147.5]}]
ApiDataFG ('glucose',)
MissingValueFeatureGroup ('glucose__ffill_imputed',)
AggregatedFeatureGroup ('glucose__ffill_imputed__avg_aggr',)
```

The same request also runs on pandas or PyArrow. Install its extra (for example `pip install "mloda[pandas]"`) and set `compute_frameworks=["PandasDataFrame"]`.

`api_data` passes inline data to mloda. Each top-level key (e.g. `"Readings"`)
is a label grouping related columns. Features are matched to columns by name.

Next: [API Request](api-request.md) | [Feature Groups](feature-groups.md)
