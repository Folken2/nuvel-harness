# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The public API is each package's
`__all__`; a change that renames or removes one of those names is a breaking change.

## [0.1.0] - Unreleased

The first release: the production layer around an agent built on Google's Agent Development
Kit, as one `harness` package for Python 3.13 or later. Each package below has a page in
[docs/](docs/README.md).

### Added

- `approval`: a gate that pauses a run on tools with effects and asks the person, with a
  policy, a classifier for what can run unasked, a check of whether the person asked for the
  call in their own messages, and a stop after a few refusals in a row.
- `auth`: `TokenCheck` for the short-lived HS256 token a web app signs per call, with secret
  rotation, and `TokenGate`, ASGI middleware that checks it, the call's permission and a
  bound request body before the app.
- `billing`: rates, units and totals for pricing model, tool and per-unit calls.
- `clients`: `post_capped`, an HTTP post whose answer is read only up to a size.
- `context`: compaction, masking of old tool results, prompt-cache hints, progress reminders,
  a window budget, and telling a too-long request apart by its error.
- `files`: the conversation's files as a tool, their layout, and safe edits and patches.
- `ledger`: every model, tool and compaction call priced and written to a usage ledger,
  retries and fallbacks included.
- `library`: plugins read from an archive or a repository, checked against their manifests
  and skills, hashed and kept in a canonical form, and marketplace files.
- `plugins`: the ADK plugins that apply the rest to a run, among them approval, the ledger,
  loop guards and pauses, steering, tool-result limits, turn logs and timing.
- `replies`: repair of a reply the model cut off or wrote with broken arguments.
- `routing`: a per-turn route with the person's key and a fallback, and a retry policy that
  tells a rate limit from a quota, a refusal, a timeout and an overflow.
- `runs`: runs that belong to the service, survive a dropped connection and a restart, and can
  be steered or stopped; background tasks that report back; the loop guard.
- `service`: the FastAPI service that runs an agent, its stores, and erasure routes.
- `tools`: a person's MCP servers under time limits and address rules, a gateway that loads
  large toolsets on demand, MCP Apps pages, plugin skills and connectors, `ask_person`, a
  plan, background-task tools and an advisor model.
- `voice`: endpointing, clip transcription and sentence-by-sentence speech, with usage tallied.
- Modules at the top: `wire_names` (the keys a product's events carry, under its own
  namespace), `run_state`, `engine_limits`, `erasure` and `agent_without_identity`.

[0.1.0]: https://github.com/Folken2/nuvel-harness/releases/tag/v0.1.0
