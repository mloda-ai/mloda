## Requirements and compatibility

System requirements: Python 3.11 to 3.14. The core package has no mandatory third-party dependencies (`tzdata` on
Windows only). Backends and integrations are optional extras; the supported platforms and versions per extra:

| Extra | Enables | Supported versions |
| --- | --- | --- |
| `pyarrow` | PyArrow tables and file readers | pyarrow 14.0.1+ |
| `pandas` | Pandas DataFrames | pandas, no bound declared (CI tests 2.x and 3.x) |
| `polars` | Polars DataFrames | polars 1.21+ |
| `numpy` | NumPy for PyArrow multi-column aggregations and time windows | numpy, no bound declared |
| `yaml` | YAML file input | pyyaml, no bound declared |
| `duckdb` | DuckDB SQL backend | duckdb below 3 (CI tests 1.x and 2.x), pyarrow 14.0.1+ |
| `sqlite` | SQLite SQL backend | sqlite3 from the standard library, pyarrow 14.0.1+ |
| `iceberg` | Apache Iceberg tables | pyiceberg, no bound declared, pyarrow 14.0.1+ |
| `spark` | PySpark DataFrames | Spark 4.0+ only: pyspark 4.0+, pyarrow 15.0.0+, Java 17+ |
| `sklearn` | scikit-learn transformations and pipelines | scikit-learn 1.0.0+, joblib 1.0.0+ |
| `text_cleaning` | NLTK text cleaning | nltk 3.8+ |
| `mcp` | Model Context Protocol (MCP) server | mcp 2.3+, below 3 |

Spark 3.x is not supported. Extras that install pyarrow require `pyarrow>=14.0.1` (CVE-2023-47248); use that version
or newer if you supply your own. The minimums are the bounds the extras declare; CI runs the locked versions, plus
pandas 2.x and DuckDB 1.x.

## 1. Install mloda via pip
You can install mloda using either pip or by cloning the repository from Git.
```bash
pip install mloda
```

Choose extras for the backends or integrations you need, for example `pip install "mloda[pyarrow]"`.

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
    features=["customer_id", "income", "income__sum_aggr", "age__avg_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"SampleData": {
        "customer_id": ["C001", "C002", "C003", "C004", "C005"],
        "age": [25, None, 45, 30, 50],
        "income": [50000, 75000, None, 60000, 85000],
    }},
)
print(result)
```

```text
[{'customer_id': ['C001', 'C002', 'C003', 'C004', 'C005'], 'income': [50000, 75000, None, 60000, 85000]}, {'age__avg_aggr': [37.5, 37.5, 37.5, 37.5, 37.5], 'income__sum_aggr': [270000, 270000, 270000, 270000, 270000]}]
```

The same request also runs on pandas, PyArrow or Polars. Install its extra (for example `pip install "mloda[pandas]"`) and set `compute_frameworks=["PandasDataFrame"]`.

`api_data` passes inline data to mloda. Each top-level key (e.g. `"SampleData"`)
is a label grouping related columns. Features are matched to columns by name.

Next: [API Request](api-request.md) | [Feature Groups](feature-groups.md)
