# Lineage and audit: what ships

What each tier records, how to turn it on, and what a plain `pip install mloda` gives you.

| Tier | Package | What it records | Turn it on |
| --- | --- | --- | --- |
| Core | `mloda` (Apache-2.0) | Before a run: `explain()` returns the plan as `PlanStep` records, and the CLI and MCP `explain` result adds a `lineage` map from each feature to its configured source columns. After a run: `RunResult.plan` holds the same records for the run that happened, plus `run_id`. A [plan lock](plan-lock.md) and its structure hash for CI diffs, `plan_content_hash` as the audit fingerprint. [Extender hooks](extenders.md) for your own records. The MCP server logs one audit record per call. | Nothing |
| Community | `mloda-community-openlineage` (Apache-2.0) | OpenLineage run events for the run and each step: inputs, outputs with schema and row count, feature group and plugin versions. Sent through any openlineage-python transport (console, file, HTTP, Kafka). | `pip install mloda-community-openlineage`, pass `OpenLineageExtender(use_sdk_defaults=True)` (or one with a `client`) as `function_extender` |
| Enterprise | `mloda-enterprise` (source-available, a license is needed for production use) | `LineageFacetsExtender`, used instead of `OpenLineageExtender`: its events plus column lineage, masking, validator outcome and structure hash facets. `AuditExtender`: tenant-scoped audit records with an identity presence gate. | `pip install "mloda-enterprise[openlineage]"`, see the [registry](https://github.com/mloda-ai/mloda-registry) |

Extenders apply to Python API runs (`run_all`, `stream_all`, a prepared session). `mloda run` and MCP server runs take
no extenders, so they emit no OpenLineage events or `AuditExtender` records; the MCP server's own per-call audit record
is described in [What stays on the server](mcp-server.md#what-stays-on-the-server).

## What a plain install returns

`run_all` returns the results and the plan of that run. No lineage or audit record is persisted or sent.

```python
from mloda.user import PluginLoader, mloda

PluginLoader.all()
result = mloda.run_all(
    ["customer_id", "income__sum_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"sales": {"customer_id": ["C1", "C2", "C3"], "income": [50000, 75000, 60000]}},
)
print(result)
for step in result.plan:
    print(step.feature_group_name, step.feature_names, dict(step.input_feature_edges), step.data_access_identity)
```

```text
[{'customer_id': ['C1', 'C2', 'C3']}, {'income__sum_aggr': [185000, 185000, 185000]}]
ApiDataFG ('customer_id', 'income') {} api_data:sales
AggregatedFeatureGroup ('income__sum_aggr',) {'income__sum_aggr': ('income',)} None
```

## Lineage map without a run

`mloda explain request.json` plans a request without reading data. With inline data allowed in `mloda.toml`
(`inline_data = true` under `[mcp]`) and this `request.json`:

```json
{"features": ["customer_id", "income__sum_aggr"],
 "data": {"sales": {"customer_id": ["C1", "C2", "C3"], "income": [50000, 75000, 60000]}}}
```

the result holds:

```json
{"lineage": {"customer_id": ["sales.customer_id"], "income__sum_aggr": ["sales.income"]}}
```

Configured sources, inline sets and database reads (as `@database.column`) are traced; a column a FeatureGroup loads
itself, or a feature derived only from such columns, maps to `[]`. See [Command line](mcp-server.md#command-line).

## Record each run with OpenLineage

```bash
pip install mloda-community-openlineage
```

```py
import logging

from mloda.community.extenders.openlineage import OpenLineageExtender
from mloda.user import PluginLoader, mloda

logging.basicConfig(level=logging.INFO)  # the console transport logs each event at INFO
PluginLoader.all()

result = mloda.run_all(
    ["customer_id", "income__sum_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"sales": {"customer_id": ["C1", "C2", "C3"], "income": [50000, 75000, 60000]}},
    function_extender={OpenLineageExtender(use_sdk_defaults=True)},
)
```

With no OpenLineage configuration the events go to the console: START and COMPLETE for the run (job `mloda.run_all`,
runId equal to `result.run_id`) and for each step (job named after the feature group, with its inputs and outputs). Set
`OPENLINEAGE_URL` or an `openlineage.yml` to send them to a backend; the registry's
[telemetry guide](https://github.com/mloda-ai/mloda-registry/blob/main/docs/guides/12-export-telemetry.md) covers
transports and comparing two runs.
