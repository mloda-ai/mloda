# Security Policy

## Supported Versions

mloda is pre-1.0 and ships frequently. Security fixes are applied to the
latest released version on [PyPI](https://pypi.org/project/mloda/) and the
`main` branch. We do not backport fixes to older releases. Please upgrade to
the latest version before reporting.

| Version        | Supported          |
| -------------- | ------------------ |
| Latest release | :white_check_mark: |
| Older releases | :x:                |

## Reporting a Vulnerability

**Please do not report security vulnerabilities through public GitHub issues,
pull requests, or discussions.** This keeps users protected while a fix is
prepared.

Instead, use one of these private channels:

1. **GitHub Private Vulnerability Reporting** (preferred): Open the
   [Security tab](https://github.com/mloda-ai/mloda/security/advisories/new)
   and click **Report a vulnerability**. This keeps the report, discussion, and
   coordinated disclosure in one place.
2. **Email**: Write to **security@mloda.ai**.

Please include as much of the following as you can:

- The type of issue (e.g. injection, path traversal, deserialization,
  dependency vulnerability).
- The affected version, module, or file path (`file.py:line` if known).
- Step-by-step reproduction or a proof of concept.
- The potential impact and any suggested mitigation.

## What to Expect

We are a small team, so these are goals, not guarantees. We aim to:

- acknowledge your report within 5 business days;
- confirm whether it is a vulnerability, and share our severity assessment
  with you, within 14 days of your report;
- release a fix within 30 days of your report for critical and high severity
  issues, and within 90 days for medium and low ones.

If we miss a goal, we tell you why and when to expect the next step.

## Advisories and CVEs

We handle a confirmed vulnerability in a private
[GitHub Security Advisory](https://docs.github.com/en/code-security/security-advisories)
on this repository, where you can follow the fix. We score severity with
CVSS. If a released version is affected, we request a CVE through GitHub and
publish the advisory together with the fixed release. We credit you in the
advisory, unless you prefer to remain anonymous.

## Disclosure

We follow coordinated disclosure. Please keep the details private until the
advisory is published, or for at most 90 days after your report, whichever
comes first. If a fix needs longer, we agree on a date with you.

## Safe Harbor

We will not pursue legal action against security research done in good faith
under this policy; we cannot speak for third parties. Good faith means you
test only installations and data that are yours, do not harm other people's
data or systems, and follow the disclosure terms above. If you are unsure whether
something is covered, ask us first at **security@mloda.ai**.

## Scope

mloda is a Python library. It runs inside your process, with your process's
rights; we run no hosted service for it.

In scope:

- The code in this repository and the packages released from it.
- Data that mloda reads or receives making it run code, read or write files,
  or reach the network beyond what the calling code asked for. Feature names,
  options and plugin configuration are trusted, like the code that sets them.
- mloda passing data to somewhere the calling code did not send it, such as
  logs or error messages.
- The release pipeline: GitHub workflows and published artifacts.

Out of scope:

- Malicious plugins. Plugins (FeatureGroups, ComputeFrameworks, Extenders)
  are Python code: installing or importing one trusts it with your process,
  like any Python package. A flaw in a plugin that ships in this repository is
  in scope.
- Attacks that require control of your Python environment, your
  configuration, or the code that calls mloda.
- Vulnerabilities in dependencies that mloda's use does not expose. Please
  report those upstream; a heads-up to us is still welcome.

Thank you for helping keep mloda and its users safe.
