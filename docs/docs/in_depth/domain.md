## Domain

The domain concept represents scenarios, where similar data is originating from different domains, be it business domains, logical domains or simply testing domains.

The framework itself will match the domains of features and feature groups. This means the domains are essentially **filters**! 

However, we only apply them **if they are set for features**. As default, this is not the case!

A request without a domain and one with the domain of the feature group it resolves to are one feature when they are otherwise equal and resolve the same inputs.

**Feature parameter**
```python
from mloda.user import Feature

Feature(name="Revenue",
        domain="Sales"
)
```

**Feature option**
```python
Feature(name="Revenue",
        options={"domain": "Fraud"}
)
```

A `Domain` instance can be passed directly in both places instead of a string, with the same effect.

The domain can also be set in the feature group.

**Feature group**
```python
from mloda.provider import FeatureGroup
from mloda.user import Domain

class ExampleFeature(FeatureGroup):
    @classmethod
    def get_domain(cls) -> Domain:
        """This function should return the domain for the feature group"""
        return Domain("example_domain")
```
For feature groups, the default domain is default_domain.

## Domain Propagation

When a feature depends on other features (via `input_features()`), the parent's domain propagates automatically to child features. You can override this by setting an explicit domain on each dependent feature.

```
+------------------------------------------+---------------+------------------+
| Child Definition                         | Parent Domain | Result           |
+------------------------------------------+---------------+------------------+
| "child" (string)                         | "Sales"       | Inherits "Sales" |
| Feature("child")                         | "Sales"       | Inherits "Sales" |
| Feature("child", domain="Finance")       | "Sales"       | Keeps "Finance"  |
| Any                                      | None          | No domain        |
+------------------------------------------+---------------+------------------+
```

**Example: Override domain for cross-domain dependency**
```python
class SalesRevenueGroup(FeatureGroup):
    def input_features(self, options, feature_name):
        return {
            "base_amount",                              # Inherits "Sales"
            Feature("exchange_rate", domain="Finance"), # Uses "Finance"
        }
```

## Same name in two groups

Two groups can compute the same feature name when each has its own domain. An inherited domain also reaches source groups such as `CsvFG`, which serve `default_domain`. This is intended, so set `domain="default_domain"` on each raw input:

```python
import tempfile
from pathlib import Path

from mloda.provider import FeatureGroup, resolve_feature
from mloda.user import DataAccessCollection, Domain, Feature, PluginCollector, mloda
from mloda.user.pandas import PandasDataFrame
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG

folder = Path(tempfile.mkdtemp())
(folder / "cities.csv").write_text("name\nberlin\n", encoding="utf-8")
(folder / "countries.csv").write_text("name\ngermany\n", encoding="utf-8")


class CleanCityName(FeatureGroup):
    SOURCE = "cities"

    @classmethod
    def get_domain(cls):
        return Domain("city")

    @classmethod
    def feature_names_supported(cls):
        return {"clean_name"}

    def input_features(self, options, feature_name):
        return {Feature("name", domain="default_domain", options={"data_access_handle": self.SOURCE})}

    @classmethod
    def calculate_feature(cls, data, features):
        data["clean_name"] = data["name"].str.title()
        return data


class CleanCountryName(CleanCityName):
    SOURCE = "countries"

    @classmethod
    def get_domain(cls):
        return Domain("country")


files = DataAccessCollection(
    files={"cities": str(folder / "cities.csv"), "countries": str(folder / "countries.csv")}
)
groups = PluginCollector.enabled_feature_groups({CsvFG, CleanCityName, CleanCountryName})

result = mloda.run_all(
    [Feature("clean_name", domain="city"), Feature("clean_name", domain="country")],
    compute_frameworks=[PandasDataFrame],
    data_access_collection=files,
    plugin_collector=groups,
)
assert sorted(frame["clean_name"][0] for frame in result) == ["Berlin", "Germany"]

# What the raw input resolves to when it inherits the domain:
inherited = Feature("name", domain="city", options={"data_access_handle": "cities"})
error = resolve_feature(inherited, data_access_collection=files, plugin_collector=groups).error
assert "CsvFG (domain): declares domain 'default_domain', but the run requested 'city'" in error
```

Without `domain="default_domain"` the run raises:

```text
FeatureResolutionError: No feature groups found for feature name: 'name' (needed by clean_name). Requested domain: 'city'.
Feature group(s) eliminated while matching 'name':
  - CsvFG (domain): declares domain 'default_domain', but the run requested 'city'
...
```

A domain separates the features, not the columns: after a join of the two groups, `clean_name` is [a column both sides return](join_data.md#columns-both-sides-return), so the readers of the join can take it from one side only.
