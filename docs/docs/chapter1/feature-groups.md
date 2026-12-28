### Creating a Custom Feature Group

> **AI-Friendly Design:** Feature groups are small, template-like structures - easy to test, easy to debug, and easy for AI to generate. The declarative pattern makes them ideal for AI-assisted development.

In this example, we'll create a custom feature group that multiplies the results of each feature by 2. We'll implement a new feature group and then use it within mloda.

#### 1. Import the Required Modules and Set File References

Start by importing the necessary modules to define the custom feature group and perform calculations:
```python
import pyarrow.compute as pc
import pyarrow as pa

from mloda.provider import FeatureGroup
from mloda.user import DataAccessCollection

file_path = "tests/test_plugins/feature_group/src/dataset/creditcard_2023_short.csv"
data_access_collection = DataAccessCollection(files={file_path})

feature_list = ["id","V1","V2","V3"]
example_feature_list = [f"Example_{f}" for f in feature_list]

```

#### 2. Define the Feature Group
The custom feature group, Example, operates on a set of input features. It depends on the root features (e.g., "id", "V1", etc.) and renames them with the prefix "Example_". 

The calculation logic for multiplying each feature by 2 is implemented in the calculate_feature function.

```python
class Example(FeatureGroup):
    def input_features(self, _, feature_name):
        return {str(feature_name).split("_")[1]}

    @classmethod
    def calculate_feature(cls, data, _):
        multiplied_columns = [pc.multiply(data[column], 2) for column in data.column_names]
        col_names = [f"{cls.get_class_name()}_{col_names}" for col_names in data.column_names]
        multiplied_table = pa.table(multiplied_columns, names=col_names)
        return multiplied_table
```

#### 3. Execute the Request Using the New Feature Group
To use the newly defined feature group, simply add the **"Example_"** prefix to each feature name. mloda will automatically resolve the dependency between the **CsvFG** and the **Example** feature group.

```python
from mloda.user import mloda

result = mloda.run_all(
            example_feature_list, 
            compute_frameworks=["PyArrowTable"], 
            data_access_collection=data_access_collection
        )
result[0]
```
Expected output:
```text
pyarrow.Table
Example_V28: double
Example_id: int64
...
Example_V28: [[-0.26000604758867731,-0.26311827417649086,-0....]]
Example_id: [[0,2,4,...]]
....
```

#### 4. The result contract

A feature group must return its **columns**, even when it has no rows. Zero rows
is a valid result; zero columns is not, and raises `EmptyResultError`. On the
PythonDict framework this means a row-oriented `[]` is *not* a valid empty
result: return `{"my_feature": []}` instead, keeping the column and dropping the
rows. See [Empty Result Handling](../in_depth/compute-framework-integration.md#empty-results).

Every feature in the FeatureSet must come back as a column, otherwise the step
raises a `ValueError` naming the group and the missing features.

A dict returned by a non-root feature group is appended to the frame when its columns are all new and its length matches. A dict repeating an existing column replaces the frame only at the same length; another length raises unless the group declares `replaces_rows()`. Appended columns are aligned by position, so a feature group that reorders or drops rows should return the full frame. On DuckDB, Spark and lazy Polars a dict onto a frame mloda did not build (a join result, or a frame a group returned) raises unless the group declares `replaces_rows()`; there, return the frame with the column added instead. A single returned column (list or Series) follows the same rule and raises otherwise.

Features of one group share a `calculate_feature` call only when their inputs take rows from the same sources (root steps and `replaces_rows()` steps) through the same links, so each feature gets the rows it gets alone. One request can therefore return more result tables, and work shared inside `calculate_feature` runs once per call. Each call saves and loads its own artifact, keyed by one of its own features (never a link key or filter column the planner added), so after such a split an earlier saved model loads in one call and the others train again. A group that returns a table without its inputs can leave a later step without a column: return the full frame or declare `replaces_rows()`.

A feature that reads results of calls computed on different joins cannot get them in one frame, so `mloda.prepare` raises a `ValueError` naming both inputs and their joins. Declare the same inputs on both features, so they share one call.

A group whose result has other rows than its input (an aggregation, a resample) opts in by overriding `replaces_rows()` to return True. Each of its steps with an input frame then writes a frame of its own, while sibling steps keep reading the unchanged input. Such a group should return a new frame rather than change its input in place (the input is shared on frameworks without `seed_frame`, such as most third-party ones, and on Iceberg for a native Iceberg table; values held inside cells, like the lists of a Python dict frame or pandas object cells, stay shared on every framework). A consumer reading two such frames, or one and the unchanged input, needs a `Link` between them; `mloda.prepare` raises otherwise.

A step whose filters eliminate rows also writes a frame of its own, but unlike `replaces_rows()` that frame keeps its source's columns. A group that drops rows itself should declare `replaces_rows()`. A framework without `seed_frame` forks too, and the own frame gets the source object.

A group that could not compute a value for some rows can say so with `report_failed_rows(column, rows, reason)` (import from `mloda.provider`) inside `calculate_feature`. `reason` is a short code, never row data; `rows` are positions in the group's own output. Entries reach `RunResult.failed_rows` of `run()` and `run_all()`; `stream_run` and `stream_all` expose them on `stream.failed_rows` once the stream is exhausted or closed.

Options are read-only inside `calculate_feature`: `mloda.prepare` freezes the compiled plan, so writing an option raises `FrozenPlanError`. Set the option before `prepare`, or pass per-run values with `run(api_data=...)` or `run(artifacts=...)`. Plain list, dict and set values of an option (also inside tuples) are frozen too; `copy.deepcopy(x)` gives a writable copy and `x.copy()` a writable top level only. Feature objects, container subclasses such as `defaultdict` or `OrderedDict`, and other objects held in an option value are not frozen. A `Feature` object returned from `input_features` is copied into the plan, so planning never renames or rewrites the group's own object; read planned names from the `FeatureSet` in `calculate_feature`.

#### 5. Advanced Feature Group Topics

For more in-depth information about feature groups, check out these advanced topics:

- [Feature Chain Parser](../in_depth/feature-chain-parser.md) - How feature groups work with chained feature names
- [Feature Group Matching](../in_depth/feature-group-matching.md) - How the system determines which feature group handles a feature
- [Feature Group Testing](../in_depth/feature-group-testing.md) - Best practices for testing feature groups
- [Feature Group Versioning](../in_depth/feature-group-version.md) - How versioning works in feature groups
- [Compute Framework Integration](../in_depth/compute-framework-integration.md) - How feature groups integrate with compute frameworks
- [Multiple Result Columns](../in_depth/multiple_result_columns.md) - Working with multi-column features using automatic discovery utilities
- [Data Type Enforcement](../in_depth/data-type-enforcement.md) - Runtime validation of declared feature data types
- [Filter Handling in FeatureGroups](../in_depth/filter_data.md#handling-filters-in-a-featuregroup) - Row elimination and `final_filters()`
- [Mask Engine](../in_depth/mask_engine.md) - Inline masking with `features.mask_engine`

#### 6. Discovering Feature Groups

To list all available feature groups and their documentation, use the `get_feature_group_docs()` function from `mloda.steward`.
