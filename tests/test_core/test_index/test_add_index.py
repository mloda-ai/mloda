from __future__ import annotations

import os
import sqlite3
import tempfile
from typing import Any

from mloda_plugins.feature_group.input_data.db_sources.sqlite_fg import SqliteFG
from mloda_plugins.feature_group.input_data.file_formats.csv_fg import CsvFG
import pyarrow as pa
import pyarrow.compute as pc

from mloda.provider import FeatureGroup
from mloda.user import DataAccessCollection
from mloda.user import Feature
from mloda.user import FeatureName
from mloda.provider import FeatureSet, SourceMatch
from mloda.user import Index
from mloda.user import Link, JoinSpec
from mloda.user import Options
from mloda.core.abstract_plugins.components.index.add_index_feature import create_index_feature
from mloda.user import mloda
from mloda_plugins.compute_framework.base_implementations.pyarrow.table import PyArrowTable  # noqa: F401


class TestAddIndex:
    file_path = f"{os.getcwd()}/tests/test_plugins/feature_group/src/dataset/creditcard_2023_short.csv"

    feature_names = "id,V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,V21,V22,V23,V24,V25,V26,V27,V28,Amount,Class"
    feature_list = feature_names.split(",")

    def setup_method(self) -> None:
        # Create a temporary file to act as the SQLite database
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".sqlite")
        # Initialize the SQLite database with a sample table
        self.conn = sqlite3.connect(self.db_path)
        self.cursor = self.conn.cursor()
        self.cursor.execute("CREATE TABLE test_table (id INTEGER PRIMARY KEY, name TEXT, any_num INTEGER)")
        self.cursor.execute('INSERT INTO test_table (name, any_num) VALUES ("Alice", 3)')
        self.cursor.execute('INSERT INTO test_table (name, any_num) VALUES ("Bob", 4)')
        self.conn.commit()

    def teardown_method(self) -> None:
        self.conn.close()
        os.close(self.db_fd)
        os.remove(self.db_path)

    def test_add_index_simple(
        self,
    ) -> None:
        class CsvFGWithIndex(CsvFG):
            @classmethod
            def index_columns(cls) -> list[Index] | None:
                return [Index(("id",))]

            @classmethod
            def match_feature_group_criteria(
                cls,
                feature_name: FeatureName | str,
                options: Options,
                data_access_collection: DataAccessCollection | None = None,
            ) -> bool:
                # Feature is only valid for this test
                if options.get("test_add_index_simple") is None:
                    return False

                return super().match_feature_group_criteria(feature_name, options, data_access_collection)

        class SqliteFGWithIndex(SqliteFG):
            @classmethod
            def index_columns(cls) -> list[Index] | None:
                return [Index(("id",))]

            @classmethod
            def match_feature_group_criteria(
                cls,
                feature_name: FeatureName | str,
                options: Options,
                data_access_collection: DataAccessCollection | None = None,
            ) -> bool:
                # Feature is only valid for this test
                if options.get("test_add_index_simple") is None:
                    return False

                return super().match_feature_group_criteria(feature_name, options, data_access_collection)

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                result = super().calculate_feature(data, features)

                # As of date of writing this test, we did not handle the types automatically.
                # Thus, we need to convert the columns to int64...
                for column_name in features.get_all_names():
                    index = result.schema.get_field_index(column_name)
                    int64_column = result[column_name].cast(pa.int64())
                    result = result.set_column(index, column_name, int64_column)

                return result

        class AddIndexTest(FeatureGroup):
            @classmethod
            def match_feature_group_criteria(
                cls,
                feature_name: FeatureName | str,
                options: Options,
                data_access_collection: DataAccessCollection | None = None,
            ) -> bool:
                if "TestAddIndexFeature" in str(feature_name):
                    return True
                return False

            def input_features(self, options: Options, feature_name: FeatureName) -> set[Feature] | None:
                return {Feature.int32_of("Amount"), Feature.int32_of("any_num")}

            @classmethod
            def calculate_feature(cls, data: Any, features: FeatureSet) -> Any:
                return data.append_column(
                    "TestAddIndexFeature",
                    pc.add(data["Amount"], data["any_num"]),  # Perform addition using pyarrow.compute
                )

        link = Link(
            jointype="inner",
            left=JoinSpec(CsvFGWithIndex, Index(("id",))),
            right=JoinSpec(SqliteFGWithIndex, Index(("id",))),
        )
        f = Feature(
            name="TestAddIndexFeature",
            options={
                "test_add_index_simple": True,
            },
        )

        result = mloda.run_all(
            [f],
            compute_frameworks=["PyArrowTable"],
            links={link},
            data_access_collection=DataAccessCollection(files={self.file_path}, credentials=[{"sqlite": self.db_path}]),
        )
        res = result[0].to_pydict()
        assert res == {"TestAddIndexFeature": [6534.37, 2517.54]}


def test_create_index_feature_copies_input_data_match() -> None:
    source = Feature("add_index_match_col", compute_framework="PyArrowTable")
    source.input_data_match = (CsvFG, SourceMatch(source="add_index_match_access"))

    index_feature = create_index_feature(Index(("id",)), FeatureGroup(), source)

    assert index_feature.input_data_match == (CsvFG, SourceMatch(source="add_index_match_access"))


def test_create_index_feature_copies_framework_pin() -> None:
    source = Feature("add_index_pin_col", compute_framework="PyArrowTable")
    source.framework_pinned = True

    index_feature = create_index_feature(Index(("id",)), FeatureGroup(), source)

    assert index_feature.framework_pinned is True


def test_create_index_feature_defaults_to_the_first_index_column() -> None:
    source = Feature("add_index_default_col")

    index_feature = create_index_feature(Index(("ca", "cb")), FeatureGroup(), source)

    assert str(index_feature.name) == "ca"


def test_create_index_feature_can_name_a_later_index_column() -> None:
    source = Feature("add_index_later_col")

    index_feature = create_index_feature(Index(("ca", "cb")), FeatureGroup(), source, column="cb")

    assert str(index_feature.name) == "cb"
