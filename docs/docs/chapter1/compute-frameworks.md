## Compute Framework

In the previous examples, you may have noticed that we used the following parameter in the mlodaAPI call: **compute_frameworks=["PyArrowTable"]**. Let’s take a moment to dive into this concept.

The Compute Framework is the second critical plugin in mloda, after the feature group. It is responsible for holding the state of the data and defining the technology used to execute operations.

#### 1. Key Use Cases

The compute framework concept provides significant flexibility and enables a variety of use cases, such as:

-   Online and Offline Computation: Seamlessly switch between real-time and batch computations.
-   Testing: Easily compare different compute technologies or frameworks.
-   Migrations: Move from one environment to another (e.g., local to cloud or db to other db) without changing the underlying feature definitions.

This flexibility is one of mloda’s key advantages, allowing users to decouple feature definitions from specific computation technologies, something that traditional feature stores don’t easily offer.

#### 2. Balancing Flexibility and Complexity

However, this flexibility introduces a bit of complexity. Let's look at an example where we remove the compute_frameworks=["PyArrowTable"] parameter from the mlodaAPI call.

#### 3. Example Without a Specified Compute Framework
```python
from mloda.user import mloda
from mloda.user import DataAccessCollection

file_path = "tests/test_plugins/feature_group/src/dataset/creditcard_2023_short.csv"
data_access_collection = DataAccessCollection(files={file_path})

feature_list = ["id","V1","V2","V3"]
```

Running this without `compute_frameworks` does not fail: several compute frameworks (like **PyArrowTable** and **PandasDataFrame**) can handle the same file through the **CsvFG** feature group, and mloda picks one (Pandas in this example). Specify the compute framework to control which one runs.

The only error here is when no compute framework plugin is loaded at all:

```text
ValueError: No compute framework plugin is loaded; import one or call PluginLoader.all().
```

Choosing the compute framework per run is a **feature**, allowing you to compare different technologies and computation methods.

#### 4. Design options
There are several ways to choose the compute framework explicitly:

-   **Using specific feature configuration** to define compute frameworks for individual features.
-   **Within the feature group definition**, by enforcing a specific compute framework rule.
-   **As part of the mloda request** (as shown in previous examples).
##### Specific feature configuration
You can configure individual features to use a specific compute framework. Here’s how to specify that a feature should use the PyArrowTable framework:
```python
from mloda.user import mloda
from mloda.user import Feature

feature = Feature("id", options={"compute_framework": "PyArrowTable"})

result = mloda.run_all(
    [feature],
    data_access_collection=data_access_collection
)
result[0]
```
Expected output:
```text
pyarrow.Table
id: int64
id: [[0,1,2,3,...]]
```
If the same feature is requested once pinned and once unpinned, both requests share one read in the pinned framework when the unpinned one can run there. They do not share a read if the producer refuses the feature on some framework and a consumer of the unpinned request cannot run in the pinned one. An unpinned request that could join two differing pins joins neither.
##### Defining the Compute Framework in a Feature Group
In this example, we define a compute framework rule inside the feature group. This ensures that the feature group can only run on a **PyArrowTable**. We also specify that the input feature should use **PandasDataFrame**, allowing automatic conversion from **PandasDataFrame** to **PyArrowTable** behind the scenes.


```python
import pyarrow.compute as pc
import pyarrow as pa

from mloda.user.pyarrow import PyArrowTable
from mloda.user.pandas import PandasDataFrame
from mloda.provider import FeatureGroup


class ExampleB(FeatureGroup):

    @classmethod
    def compute_framework_rule(cls):
            return {PyArrowTable}
    def input_features(self, option, feature_name):
        return {Feature(name=str(feature_name).split("_")[1], 
                compute_framework="PandasDataFrame")}

    @classmethod
    def calculate_feature(cls, data, _):
        multiplied_columns = [pc.multiply(data[column], 2) for column in data.column_names]
        col_names = [f"{cls.get_class_name()}_{col_names}" for col_names in data.column_names]
        multiplied_table = pa.table(multiplied_columns, names=col_names)
        return multiplied_table
```
Running the ExampleB Feature Group
```python
example_feature_list = [f"ExampleB_{f}" for f in feature_list]

result = mloda.run_all(
    example_feature_list,
    compute_frameworks=[PandasDataFrame, PyArrowTable],
    data_access_collection=data_access_collection,
)
result[0]
```
In this case, the feature group ExampleB will only run on the PyArrowTable framework, while the input feature group uses PandasDataFrame, ensuring that the framework correctly handles the conversion between these technologies.

Build Arrow arrays and tables from Python values with `arrow_array` and `arrow_table` from `mloda.user.pyarrow` (plain `pa.array` stores an aware datetime's wall time as UTC when `PYARROW_IGNORE_TIMEZONE` is set to a non-empty value, which importing pandera or `pyspark.pandas` does). Read an Arrow table to pandas with `arrow_to_pandas` from the same module, which keeps nested zoned timestamps intact and integers exact (columns with nulls become nullable `IntN`/`UIntN`, nested uint64 stays Arrow-backed). `PandasDataFrame` likewise keeps a dict or list-of-dicts column of Python ints and `None` as a nullable int column.


#### 5. Available Compute Frameworks

| Framework | Technology | Strengths | Best For | Dependencies |
|-----------|------------|-----------|----------|--------------|
| **PandasDataFrame** | pandas DataFrame | Rich data transformation, familiar API | Development, data exploration, smaller datasets | pandas, numpy |
| **PyArrowTable** | Apache Arrow Tables | Memory-efficient, high performance, columnar format | Production, big data, interoperability | pyarrow 14.0.1+ |
| **PolarsDataFrame** | Polars DataFrame | Fast, memory-efficient, eager evaluation | Development, immediate results | polars 1.21+ |
| **PolarsLazyDataFrame** | Polars LazyFrame | Query optimization, lazy evaluation | Large datasets, performance optimization | polars 1.21+ |
| **DuckDBFramework** | DuckDB Relations | SQL interface, fast analytics, OLAP queries | Analytical workloads, SQL-based transformations, data warehousing | duckdb 1.x or 2.x (below 3), pyarrow 14.0.1+ |
| **SqliteFramework** | SQLite relations | SQL interface, embedded, no server | Local databases, small SQL workloads | sqlite3 (stdlib), pyarrow 14.0.1+ |
| **IcebergFramework** | Apache Iceberg Tables | Schema evolution, time travel, data lake management | Data lake scenarios, versioned datasets, large-scale analytics | pyiceberg, pyarrow 14.0.1+ |
| **SparkFramework** | Apache Spark DataFrames | Distributed processing, scalability, fault tolerance | Big data, distributed computing, production clusters | pyspark 4.0+, pyarrow 15.0.0+, Java 17+ |
| **PythonDictFramework** | dict[str, list[Any]] (columnar) | Zero dependencies, simple, lightweight | Minimal environments, education, prototyping | None (Python stdlib only) |

##### Importing a Compute Framework

Every stock compute framework is published from one module per backend under `mloda.user`, so you do not need the deep `mloda_plugins.compute_framework.base_implementations...` path:

```python
from mloda.user.python_dict import PythonDictFramework
from mloda.user.pandas import PandasDataFrame
from mloda.user.polars import PolarsDataFrame, PolarsLazyDataFrame
from mloda.user.pyarrow import PyArrowTable
from mloda.user.sqlite import SqliteFramework
from mloda.user.duckdb import DuckDBFramework
from mloda.user.iceberg import IcebergFramework
from mloda.user.spark import SparkFramework
```

##### Backend Import and Availability Policy

One policy for every backend: importing `mloda.user.<backend>` never fails because the backend library is missing. `import mloda.user` needs no backend at all, importing a backend module always gives you the framework class, and a framework whose library is missing reports itself unavailable through `is_available()`. Discovery filters on `is_available()`, so an unavailable framework is never selected. The deep import paths keep working unchanged.

mloda core declares no hard dependencies except `tzdata` on Windows; every backend is an optional extra (`pip install mloda[polars]`; the table above says which libraries an extra installs). An unavailable framework stays visible in the plugin catalogue, where `is_available()` reports it unavailable.

For example, without `polars` installed, `from mloda.user.polars import PolarsDataFrame` still works, `PolarsDataFrame.is_available()` returns `False`, and mloda plans with the remaining frameworks.

If `compute_frameworks` names only unavailable frameworks, a requested feature or an input feature pins an unavailable framework, or a group's frameworks are all unavailable, mloda raises an error. When the framework declares an install command (`INSTALL_HINT`), the error names it.

A feature group running on PythonDictFramework may also return row-wise data as a list of dicts; it is normalized to the columnar form, and all rows must have identical keys.

#### Columnar helpers

`columnar_to_rows`, `homogenize_rows`, `is_columnar`, `result_rows`, `row_count`, `rows_to_columnar`, and `validate_columnar_dict` come from `mloda.user.python_dict`, next to `PythonDictFramework` itself. `columnar_to_rows` is strict: it raises `ValueError` on anything that is not a valid columnar dict. `result_rows` is the blessed tolerant unwrapper for PythonDict-framework `run_all` output (columnar dicts and row-dict lists): it flattens the partition list into row dicts, and a dict that satisfies `is_columnar` is always treated as a columnar partition, never as a row. It rejects other frameworks' result objects (convert those to rows first).

```py
from mloda.user import mloda
from mloda.user.python_dict import result_rows

rows = result_rows(mloda.run_all(...))
```

Strictness stays in the library; `result_rows` packages the forgiving application-side policy.

##### Backend examples

The example that follows is a sketch, not executed: it needs a configured backend and a
source that provides `id`.

Example using Iceberg framework:
```py
from mloda.user import mloda
from mloda.user import Feature, DataAccessCollection
from pyiceberg.catalog import load_catalog

# Create Iceberg catalog (example with REST catalog)
catalog = load_catalog("default", **{
    "uri": "http://localhost:8181",
    "credential": "client-credentials",
    "client.id": "admin",
    "client.secret": "password"
})

# Set up data access with catalog
data_access_collection = DataAccessCollection(
    connections={catalog}
)

feature = Feature("id", options={"compute_framework": "IcebergFramework"})

result = mloda.run_all(
    [feature],
    data_access_collection=data_access_collection
)
result[0]  # Returns pyarrow.Table
```

**Note**: Iceberg framework requires a catalog connection object for table operations. It's optimized for data lake scenarios with schema evolution, time travel capabilities, and large-scale analytics. The framework uses PyArrow as an interchange format for compatibility with other mloda frameworks. A filtered Iceberg table is passed on to later feature groups and returned as a `pyarrow.Table`. Does not support mloda framework inherent multiprocessing (the catalog stays in the parent process). The filtered step passes on only those columns to later feature groups: its own features, its filter columns, and the columns a Link reads from it or from any step downstream of it, including ASOF time columns. In the result, a nested field requested as a feature (e.g. `"b.c"`) comes back as its own column.

DuckDB and Spark take their connection or session through the data access collection like Iceberg; see [Framework Connection Object](../in_depth/framework-connection-object.md) for both and [Compute Framework Integration](../in_depth/compute-framework-integration.md) for their multiprocessing limits.

### 6. Advanced Compute Framework Topics

For more in-depth information about compute frameworks, check out these advanced topics:

- [Framework Transformers](../in_depth/framework-transformers.md) - How data is transformed between different compute frameworks
- [Compute Framework Integration](../in_depth/compute-framework-integration.md) - How feature groups integrate with different compute frameworks, declare unsupported operations, and control empty-result handling
- [Framework Connection Object](../in_depth/framework-connection-object.md) - How stateful frameworks manage persistent connections and state

#### 7. Discovering Compute Frameworks

To list all available compute frameworks and their documentation, use the `get_compute_framework_docs()` function from `mloda.steward`.
