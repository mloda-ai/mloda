# mloda Tests

## Overview
Testing is a critical aspect of the mloda framework, ensuring reliability, correctness, and maintainability. The testing approach combines unit tests, integration tests, and documentation tests to provide comprehensive coverage of the codebase.

## Directory Structure

Directories to two levels deep; regenerate with
`find tests -maxdepth 2 -type d -not -path "*__pycache__*" | sort`.

```
tests/
├── conftest.py                     # Common pytest fixtures and configuration
├── docs_corpus.py                  # Helper: shared markdown file list for the doc guard tests
├── readme_first_run.py             # Helper: runs the README first example and `mloda demo` on a bare wheel install (tox -e bare)
├── registry_isolation.py           # Helper: run a body in an isolated plugin registry
├── registry_isolation_probe.py     # Helper: subprocess probe for registry isolation
├── test_agent_docs_sync.py         # Agent-facing docs stay in sync with the code
├── test_attributions.py            # Third-party attributions are complete
├── test_ci_paths_ignore.py         # CI path filters do not skip real changes
├── test_docs_corpus.py             # Fence-tag vocabulary and classifier of docs_corpus.py stay pinned
├── test_docs_fences.py             # Fenced code blocks in docs are well-formed
├── test_docs_links.py              # Internal links and anchors in docs resolve
├── test_docs_near_miss_labels.py   # Rendered near-miss labels in docs match the code
├── test_docs_stale_typing.py       # Docs and marimo examples use modern type hints
├── test_docs_taught_values.py      # Values taught in docs match the code
├── test_docs_test_imports.py       # Code blocks in docs do not import from tests/
├── test_feature_collection_feature_group_duplicate.py  # Duplicate feature names in one Features collection are rejected
├── test_gc_freeze_contract.py      # GC freeze contract around plugin loading
├── test_leave_parent_working_directory.py  # Spawned children on Windows leave the parent working directory
├── test_mkdocs_config.py           # docs/mkdocs.yml nav and plugins stay consistent
├── test_mloda_imports.py           # Public import surface of the package
├── test_packaging_metadata_guard.py  # Packaging metadata stays consistent
├── test_parallelization_modes_support.py  # Every parallelization mode is supported
├── test_project_structure.py       # Repository layout invariants
├── test_registry_isolation.py      # Plugin registry isolation between tests
├── helpers/                        # Shared stub plugins tests import (see plugin_stubs.py)
├── mixins/                         # Shared test mixins
│   └── reader_feature_groups/      # Mixins for reader feature group tests
├── test_core/                      # Tests for core functionality
│   ├── test_abstract_plugins/      # Tests for abstract plugin interfaces
│   ├── test_api/                   # Tests for API functionality
│   ├── test_artifacts/             # Tests for artifact handling
│   ├── test_core/                  # Tests for core engine
│   ├── test_filter/                # Tests for filtering mechanisms
│   ├── test_flight/                # Tests for flight server
│   ├── test_index/                 # Tests for indexing functionality
│   ├── test_integration/           # Core integration tests
│   ├── test_mask/                  # Tests for the mask engine
│   ├── test_optional_dependency/   # Behaviour when an optional dependency is absent
│   ├── test_optional_pyarrow/      # Behaviour when pyarrow is absent
│   ├── test_plugin_collector/      # Tests for plugin collection
│   ├── test_prepare/               # Tests for the planning/preparation phase
│   ├── test_resolution_parity/     # Parity between resolution paths
│   ├── test_runtime/               # Tests for runtime behaviour
│   ├── test_setup/                 # Tests for setup procedures
│   └── test_tooling/               # Tests for internal test tooling
├── test_documentation/             # Tests for documentation examples
├── test_examples/                  # Tests for example code
│   ├── mloda_basics/               # Tests for basic mloda examples
│   └── sklearn_integration/        # Tests for the sklearn integration example
├── test_interfaces/                # Tests for the MCP server, the CLI and their service layer
│   ├── cli/                        # Tests for the `mloda` command
│   ├── mcp/                        # Tests for the MCP adapter; stdio and http smoke tests run via `tox -e mcp`
│   └── service/                    # Tests for settings, requests, catalog, planner and runner
├── test_testing_kit/               # Tests for the non-public mloda._testing package
└── test_plugins/                   # Tests for plugin implementations
    ├── api/                        # Tests for plugin-facing API
    ├── compute_framework/          # Tests for compute framework plugins
    ├── extender/                   # Tests for extender plugins
    ├── feature_group/              # Tests for feature group plugins
    └── integration_plugins/        # Tests for plugin integration
```

Test dependencies are declared in the `test` extra in `pyproject.toml`.

## Module-level claimers

A module-level test subclass of a shipped source reader must narrow its claim (own `CREDENTIAL_KEY` or marker-gated
`is_valid_credentials`, own suffix, or own `match_feature_group_criteria`) or be defined inside the test,
since it stays registered for the whole worker. `test_registry_isolation.py` checks this convention over the
modules a full run imports.

A module-level `FeatureChainParserMixin` group whose configuration path needs no option besides `in_features` matches
any feature name: set `NAME_ONLY_MATCH = True`, require an option of its own, override `match_feature_group_criteria`
to narrow it, or define it inside the test. The same check covers it; `ALLOW_UNIVERSAL_MATCHER` does not exempt it.
