<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/logo-dark.webp">
    <img alt="mloda" src="docs/assets/readme/logo-light.webp" height="56">
  </picture>
</p>

<h1 align="center">A number with no source is a ghost.</h1>

<p align="center"><b>Answers you can trace. Numbers you can trust.</b></p>

<p align="center">
mloda is an open-source, deterministic data layer between your AI agents and your data. Instead of writing SQL and
glue code on the fly, your agent asks for what it needs, and mloda reads and transforms the data with logic your team
verified once. Every run is traceable and auditable, and everything runs on your own infrastructure.
</p>

<p align="center">
  <a href="https://pypi.org/project/mloda/"><img alt="PyPI" src="https://img.shields.io/pypi/v/mloda?logo=pypi&logoColor=white&label=PyPI"></a>
  <a href="https://pepy.tech/projects/mloda"><img alt="PyPI Downloads" src="https://static.pepy.tech/personalized-badge/mloda?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads"></a>
  <a href="https://pypi.org/project/mloda/"><img alt="Python versions" src="https://img.shields.io/pypi/pyversions/mloda?logo=python&logoColor=white"></a>
  <a href="https://github.com/mloda-ai/mloda/actions/workflows/ci.yaml"><img alt="CI" src="https://github.com/mloda-ai/mloda/actions/workflows/ci.yaml/badge.svg?branch=main"></a>
  <a href="https://github.com/mloda-ai/mloda/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <a href="https://github.com/mloda-ai/mloda/tree/main/tests"><img alt="Tests: 25,000+" src="https://img.shields.io/badge/tests-25%2C000%2B-brightgreen"></a>
</p>

<p align="center">
  <a href="https://mloda.ai">Website</a> ·
  <a href="https://mloda-ai.github.io/mloda/">Docs</a> ·
  <a href="https://www.linkedin.com/company/mloda">LinkedIn</a> ·
  <a href="https://github.com/mloda-ai/mloda-skills">Agent Skills</a> ·
  <a href="https://github.com/mloda-ai/mloda-registry">Plugin registry</a> ·
  <a href="https://pypi.org/project/mloda/">PyPI</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/layer-dark.png">
    <img alt="Diagram: databases, files, APIs and documents feed mloda inside your infrastructure. Agents, reports and notebooks request amount__sum_aggr and get 5,000 plus where it came from." src="docs/assets/readme/layer-light.png" width="820">
  </picture>
</p>

- 🤖 **Built for agents, with no LLM inside.** mloda is a deterministic tool your agent calls. The agent's LLM still chooses what to ask for; mloda makes how it is computed repeatable.
- 🛑 **Refuses instead of guessing.** If nothing can produce what was asked for, mloda stops and says why. It never improvises code.
- 🧭 **Traceable and auditable.** See the plan before anything runs, and a fingerprint of the code that ran afterwards.
- 🏠 **Runs on your infrastructure.** A Python library in your own process. The core makes no network calls and needs no hosted service.
- 🔓 **Open source.** Apache-2.0, with ready-made FeatureGroups and an open plugin ecosystem.

## Get started

```bash
pip install mloda
```

To try it without adding it to your environment, run the demo with [uv](https://docs.astral.sh/uv/):

```bash
uvx mloda demo
```

Or let your coding agent set it up. Paste this prompt into Claude Code, Cursor, Codex or Copilot:

```text
Add the Python library mloda to this project with its package manager. Install the mloda
Agent Skills from https://github.com/mloda-ai/mloda-skills. Run `mloda demo`, explain the
output, then show me how to request one of my own columns by name.
```

To let an AI assistant like Claude use mloda as a tool, see [Connect your AI assistant](#connect-your-ai-assistant).
mloda is still 0.x, so the API can change between minor versions.

## 30-Second Example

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

```python output
[{'glucose': [110, 150, None, 180]}, {'glucose__ffill_imputed': [110, 150, 150, 180]}, {'glucose__ffill_imputed__avg_aggr': [147.5, 147.5, 147.5, 147.5]}]
ApiDataFG ('glucose',)
MissingValueFeatureGroup ('glucose__ffill_imputed',)
AggregatedFeatureGroup ('glucose__ffill_imputed__avg_aggr',)
```

You asked for three *features*, named values or columns. Each `__` in a name adds one step. The third reading is
missing, `__ffill_imputed` fills it with the reading before it (forward fill), and `__avg_aggr` averages all four:
147.5. You never wrote a fill or an average; a *FeatureGroup*, the Python class behind each step, did, and both of
these ship with mloda. `result` holds one dict per group of features computed together, and an aggregate repeats on
every row. `result.plan` lists the steps that ran.

## Why mloda

> Hand-assembled context scales linearly. Agent capability does not.

Today, an agent that needs company data usually writes SQL and glue code on the fly. That code is new on every run,
nobody reviewed it, and the same question can get a different number.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/no-glue-dark.png">
    <img alt="Left: the AI writes three different queries and gets 5,000, 4,980 and 5,120. Right: the AI picks amount__sum_aggr three times and gets 5,000 every time." src="docs/assets/readme/no-glue-light.png" width="760">
  </picture>
</p>

With mloda, the agent only picks a name. The logic behind it is a FeatureGroup your team verified once, so the same
name runs the same code: on the same data it gives the same result, and if the code changes, its fingerprint in the
plan changes too.

**Why not just RAG?** Retrieval finds text that looks relevant, and the LLM still writes the number itself. mloda
computes the number with code your team verified and returns the plan that produced it.

And when nothing can produce what was asked for, mloda refuses instead of guessing, where a chatbot would still come
up with an answer. `mloda.diagnose` shows it without raising:

```python
from mloda.user import PluginLoader, mloda
PluginLoader.all()

diagnosis = mloda.diagnose(
    ["revenue__sum_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"Expenses": {"amount": [1200.0, 450.0]}},
)
print(diagnosis.complete)
print(diagnosis.message.splitlines()[0])
```

```python output
False
No feature groups found for feature name: 'revenue' (needed by revenue__sum_aggr).
```

Two honest limits: the agent still decides which name to ask for, and the plan shows exactly what it asked for, so a
person can check that too. And aggregations skip missing values, so fill gaps with a step like `__ffill_imputed` when
that matters, as in the example above.

### A suggestion that shows its work

A doctor asks the hospital assistant about a patient. Without a data trace, it answers "increase the insulin dose by
2 units", and nobody can say why. With mloda, the suggestion comes with the measurement behind it: glucose averaged
147.5 mg/dL over four readings, one of which was missing and filled in. The doctor sees the gap, orders a fresh test,
and decides.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/doctor-why-dark.png">
    <img alt="An AI suggestion for bed 12: increase insulin by 2 units, because glucose averaged 147.5 mg/dL, measured by glucose__ffill_imputed__avg_aggr. Beside it, the readings 110, 150, a filled-in 150 at 16:00, and 180. The doctor decides." src="docs/assets/readme/doctor-why-light.png" width="760">
  </picture>
</p>

An illustration, not a customer story. More stories on [mloda.ai](https://mloda.ai).

## FeatureGroups: verified once, trusted everywhere

A FeatureGroup is one piece of data logic with a name: a data source, or a calculation on top of other features. It
says what it needs and how it computes it. mloda finds the FeatureGroup for every name in a request, chains them, and
runs them on the engine you choose. Your team verifies it once, and every notebook, report and agent that asks for the
name runs that same code. Each run records a fingerprint of it in the plan.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/verified-dark.png">
    <img alt="amount__sum_aggr, reviewed once by the finance team, feeds a chat assistant, a monthly report and an analyst notebook, which all get 5,000." src="docs/assets/readme/verified-light.png" width="760">
  </picture>
</p>

**You don't start from zero.** mloda ships with FeatureGroups you can use right away:

- **Data sources:** CSV, Parquet, JSON, Feather and ORC files, SQLite and DuckDB, text, Markdown and YAML documents,
  and data you pass in directly.
- **Calculations:** aggregations, missing-value filling, time windows, text cleaning, geo distances, clustering,
  forecasting, and scaling and encoding with scikit-learn.

The [mloda-registry](https://github.com/mloda-ai/mloda-registry#plugins) adds community FeatureGroups such as grouped
aggregations, ranks, lags and leads, moving averages and resampling. See
[all built-in FeatureGroups](https://github.com/mloda-ai/mloda/tree/main/mloda_plugins/feature_group), or list what is
installed with `get_feature_group_docs()` from `mloda.steward`.

<details>
<summary><b>Write your own FeatureGroup</b></summary>

```python
from mloda.provider import FeatureGroup
from mloda.user import Feature, PluginLoader, mloda
PluginLoader.all()


class NetAmount(FeatureGroup):
    """Invoice amount without 19% VAT."""

    def input_features(self, options, feature_name):
        return {Feature("amount")}

    @classmethod
    def calculate_feature(cls, data, features):
        return {"NetAmount": [round(a / 1.19, 2) for a in data["amount"]]}


result = mloda.run_all(
    features=["NetAmount"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"Expenses": {"amount": [1190.0, 595.0]}},
)
print(result)
```

```python output
[{'NetAmount': [1000.0, 500.0]}]
```

The docstring is what agents see when they search for features over MCP. More in the
[plugin guides](https://github.com/mloda-ai/mloda-registry/tree/main/docs/guides).

</details>

## How it works: names compose

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/chain-dark.png">
    <img alt="glucose plus __ffill_imputed (fill the gaps) plus __avg_aggr (take the average) equals 147.5." src="docs/assets/readme/chain-light.png" width="760">
  </picture>
</p>

`mloda.explain` takes the same arguments as `run_all` and shows the plan without computing anything:

```python
from mloda.user import PluginLoader, mloda
PluginLoader.all()

plan = mloda.explain(
    features=["glucose__ffill_imputed__avg_aggr"],
    compute_frameworks=["PythonDictFramework"],
    api_data={"Readings": {"glucose": [110, 150, None, 180]}},
)
for step in plan:
    print(step.feature_group.__name__, step.feature_names)
```

```python output
ApiDataFG ('glucose',)
MissingValueFeatureGroup ('glucose__ffill_imputed',)
AggregatedFeatureGroup ('glucose__ffill_imputed__avg_aggr',)
```

## Connect your AI assistant

mloda ships an [MCP](https://modelcontextprotocol.io) server, so assistants like Claude can use it as a
deterministic tool in their harness. Install the extra:

```bash
pip install "mloda[mcp]"
```

You can start it without any configuration. It then runs in plan mode, and agents can look through the installed
FeatureGroups:

```bash
claude mcp add mloda -- mloda-mcp
```

To plan and run over your own data, list your sources in a `mloda.toml`. For example, a CSV of glucose readings:

```toml
[mcp]
mode = "execute"               # also offer mloda_run_request; the default "plan" never returns data
preview_allows = ["internal"]  # columns labeled "internal" may appear in results

[mcp.sources.readings]
files = ["readings.csv"]       # columns: time, glucose

[mcp.classification]
glucose = "internal"
```

```bash
claude mcp add mloda -- mloda-mcp --config /abs/path/mloda.toml
```

If `mloda-mcp` is not on the client's `PATH`, use its absolute path from your virtual environment. Now ask Claude
*"What was the average glucose today?"*. It searches the features (`mloda_search_features`), plans
`glucose__ffill_imputed__avg_aggr` (`mloda_explain_request`), runs the plan (`mloda_run_request`), and answers 147.5
with the steps behind it. The `mloda` command line calls the same functions, so you can see what the agent sees:

```bash
mloda explain glucose__ffill_imputed__avg_aggr --format text --config mloda.toml
```

```text
step 1  CsvFG                     glucose  (source readings)
step 2  MissingValueFeatureGroup  glucose__ffill_imputed  (from glucose)
step 3  AggregatedFeatureGroup    glucose__ffill_imputed__avg_aggr  (from glucose__ffill_imputed)
```

The guardrails live in the same `[mcp]` table:

- **Plan mode by default.** Running is off until you set `mode = "execute"`.
- **Limits.** `max_rows` refuses requests that may read or return more rows, and `deny_feature_groups` blocks FeatureGroups outright.
- **Classification.** Label columns `personal`, `internal` or `public`. Results show only the labels you list in `preview_allows`; unlabeled columns are withheld.
- **No plugin loading.** Over MCP, agents use what is installed when the server starts. They cannot install or load plugins.

All settings and tools: [MCP server and CLI](https://mloda-ai.github.io/mloda/in_depth/mcp-server/).

## What makes mloda different

### Answers you can trust

| | |
|---|---|
| 🤖 **A tool for agents, no LLM inside** | The computation is deterministic: the same name runs the same verified code. |
| 🛑 **Refuses instead of guessing** | If no FeatureGroup can produce a name, the request stops with the reason. |
| 🧭 **Traceable** | `mloda.explain` shows the plan before anything is computed. `result.plan` lists each step with a fingerprint of its code (`implementation_version`, `implementation_hash`). |
| 📜 **Auditable** | Add OpenLineage or OpenTelemetry events with the [mloda-community](https://github.com/mloda-ai/mloda-registry) Extenders; signed audit records and column lineage come with mloda-enterprise. |

### Logic you write once

| | |
|---|---|
| ✅ **Verified once, reused everywhere** | Data logic lives in FeatureGroups your team verifies once. No SQL or glue code written on the fly. |
| 📦 **Ready-made FeatureGroups** | Data sources and calculations ship with mloda; the registry adds more. |
| 🧩 **Names compose** | mloda resolves the chain of steps from the name. No pipeline to wire by hand. |

### Fits your stack

| | |
|---|---|
| 🏠 **On your infrastructure** | A Python library in your own process; the core makes no network calls. Only the results you hand to an agent leave it, and with a hosted LLM they go to its provider. |
| 🪶 **Any LLM, fewer tokens** | The agent sends a name and gets a result instead of raw tables. Works with any LLM and any MCP client. |
| ⚙️ **Many engines** | Nine are implemented so far, from plain Python and pandas to Spark. A FeatureGroup runs on every engine it supports. |
| 🔓 **Open source** | Apache-2.0 core and community plugins. Enterprise plugins are source-available. |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/plan-dark.png">
    <img alt="Before: mloda.explain shows three planned steps with no data returned. After: result.plan shows the same steps ticked, with a code fingerprint." src="docs/assets/readme/plan-light.png" width="49%">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/on-prem-dark.png">
    <img alt="Inside your infrastructure: data and files flow into mloda with your FeatureGroups. Outside: your agent asks by name; the core makes no network calls and has no telemetry." src="docs/assets/readme/on-prem-light.png" width="49%">
  </picture>
</p>

## Engines

An engine is a ComputeFramework, chosen with `compute_frameworks=`. Nine are implemented so far. The examples above
run on plain Python, pandas and PyArrow.

<details>
<summary><b>All engines</b></summary>

| Engine | `compute_frameworks=` | Install | Needs |
|---|---|---|---|
| Plain Python | `PythonDictFramework` | `pip install mloda` | |
| pandas | `PandasDataFrame` | `pip install "mloda[pandas]"` | |
| Polars | `PolarsDataFrame`, `PolarsLazyDataFrame` | `pip install "mloda[polars]"` | |
| PyArrow | `PyArrowTable` | `pip install "mloda[pyarrow]"` | |
| DuckDB | `DuckDBFramework` | `pip install "mloda[duckdb]"` | a connection |
| SQLite | `SqliteFramework` | `pip install "mloda[sqlite]"` | a connection |
| Spark | `SparkFramework` | `pip install "mloda[spark]"` | Java |
| Iceberg | `IcebergFramework` | `pip install "mloda[iceberg]"` | a catalog |

Each FeatureGroup runs on the engines it ships an implementation for. Need another engine? That is a plugin too.

</details>

## Ecosystem and plugins

Everything in mloda is a plugin, and anyone can write one. There are three kinds:

| Plugin | What it adds | Examples |
|---|---|---|
| **FeatureGroup** | A data source or a calculation | Read your CRM, fill gaps, aggregate, chunk documents, German government statistics |
| **ComputeFramework** | An engine to run on | Plain Python, pandas, Polars, DuckDB, Spark |
| **Extender** | Code that watches every step | Timing, OpenTelemetry, OpenLineage, audit records |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/readme/plugins-dark.png">
    <img alt="Three kinds of plugins: FeatureGroup, ComputeFramework and Extender. mloda-plugin-template leads to your plugin package, which leads to mloda-registry." src="docs/assets/readme/plugins-light.png" width="760">
  </picture>
</p>

To write your own, start from [mloda-plugin-template](https://github.com/mloda-ai/mloda-plugin-template): click
"Use this template" and you get a plugin package with folders for FeatureGroups, ComputeFrameworks and Extenders,
example code, tests and CI. Publish it to PyPI and list it in the [mloda-registry](https://github.com/mloda-ai/mloda-registry).

| Project | What it is |
|---|---|
| [mloda-registry](https://github.com/mloda-ai/mloda-registry) | Plugin guides, plus the community (Apache-2.0) and enterprise (source-available) plugins |
| [mloda-plugin-template](https://github.com/mloda-ai/mloda-plugin-template) | Start a new plugin package in one click |
| [mloda-skills](https://github.com/mloda-ai/mloda-skills) | Agent Skills, so coding agents can use mloda and write plugins |
| [rag_integration](https://github.com/mloda-ai/rag_integration) | RAG pipelines: chunking, deduplication and embeddings |
| [mloda-plugin-govdata](https://github.com/mloda-ai/mloda-plugin-govdata) | German open government data as typed, traceable tables |
| [open-kgo](https://github.com/mloda-ai/open-kgo) | Knowledge graphs and ontologies, with nine connector families |

## Is mloda right for you?

**A good fit** when AI agents or several apps need the same numbers, when results have to be explained, and when
data has to stay in your infrastructure. **Not the right tool** if you need a feature store for online serving, an
ORM for one database, or a real-time streaming engine. See the [full comparison on mloda.ai](https://mloda.ai).

## Contributing

mloda is open source under the [Apache-2.0 license](LICENSE). Issues and pull requests are welcome; start with
[CONTRIBUTING.md](CONTRIBUTING.md). The easiest way to help is to ⭐ star the repository.
