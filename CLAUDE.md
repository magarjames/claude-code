# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repository Is

This is the official **Claude Code** distribution and examples repository — not the Claude Code source code. It contains plugins, example configurations, deployment templates, automation scripts, and GitHub workflows. The CLI itself is distributed separately via npm/Homebrew/installers.

## Repository Structure

- **`plugins/`** — 12 official plugins, each self-contained with commands, agents, skills, and hooks
- **`examples/`** — Example hooks (Python), settings profiles (strict/lax/sandbox), and MDM deployment templates (Jamf, Intune, Group Policy)
- **`scripts/`** — TypeScript/Bash scripts for GitHub issue lifecycle automation (triage, deduplication, sweep, auto-close)
- **`.claude/commands/`** — Custom slash commands for this repo: `/commit-push-pr`, `/triage-issue`, `/dedupe`
- **`.github/workflows/`** — GitHub Actions that run Claude Code itself to automate issue triage, PR reviews, and duplicate detection
- **`.devcontainer/`** — Sandboxed dev container (Node 20, Claude Code pre-installed, firewall-isolated)

## Plugin Architecture

Every plugin lives under `plugins/<name>/` and follows this structure:

```
plugins/<name>/
├── .claude-plugin/plugin.json   # Metadata: name, description, version, author
├── commands/                    # Slash commands as Markdown files
├── agents/                      # Specialized AI agents
├── skills/                      # Reusable capability definitions
├── hooks/                       # Event handlers (PreToolUse, SessionStart, Stop)
└── .mcp.json                    # Optional MCP server config
```

`plugin.json` schema:
```json
{
  "name": "plugin-name",
  "description": "...",
  "version": "1.0.0",
  "author": { "name": "Anthropic", "email": "support@anthropic.com" }
}
```

All bundled plugins are registered in `.claude-plugin/marketplace.json`, which follows the schema at `https://json.schemastore.org/claude-code-marketplace.json`.

## Command File Format

Commands in `commands/*.md` use YAML frontmatter followed by Markdown:

```markdown
---
allowed-tools: Bash(git status:*), Bash(git add:*)
description: Short description shown in the command picker
---

## Context
- Dynamic context: !`shell command here`

## Your task
Instructions for Claude...
```

The `!` prefix in context fields executes a shell command and inlines the output. The `allowed-tools` frontmatter restricts which tools the command can invoke.

## Settings Structure

Settings files use this shape (see `examples/settings/` for profiles):

```json
{
  "permissions": {
    "disableBypassPermissionsMode": "disable",
    "ask": ["Bash"],
    "deny": ["WebSearch", "WebFetch"]
  },
  "allowManagedPermissionRulesOnly": true,
  "allowManagedHooksOnly": true,
  "hooks": {
    "PreToolUse": [{ "matcher": "Bash", "hooks": [{ "type": "command", "command": "..." }] }]
  }
}
```

Settings cascade: enterprise managed → user `~/.claude/settings.json` → project `.claude/settings.json`.

## GitHub Automation

The repository uses Claude Code itself for automation via `anthropics/claude-code-action@v1`:

- **`@claude` mentions** (`claude.yml`) — Tag `@claude` in any issue or PR comment to invoke Claude Code. Authentication uses Workload Identity Federation (OIDC), not a static API key.
- **Issue triage** (`claude-issue-triage.yml`) — Automatically labels new issues using the `/triage-issue` command.
- **Duplicate detection** (`claude-dedupe-issues.yml`) — Runs `/dedupe` to find and mark duplicate issues.
- **Auto-close** (`auto-close-duplicates.yml`) — Closes issues marked as duplicates.

The triage command uses wrapper scripts `scripts/gh.sh` and `scripts/edit-issue-labels.sh` — it may only use labels that already exist (`gh label list`), never creates new ones.

## Hook Development

Hooks are Python or shell scripts that intercept tool calls. The pattern from `examples/hooks/bash_command_validator_example.py`:

- Hooks receive JSON on stdin, write decisions to stdout
- `PreToolUse` hooks can block or modify tool calls before execution
- Register hooks in settings under `hooks.PreToolUse[].hooks[].command`

## Dev Container

The `.devcontainer/` setup provides an isolated Claude Code sandbox:
- Base: Node 20, Claude Code pre-installed
- `NET_ADMIN`/`NET_RAW` capabilities + `init-firewall.sh` for network isolation
- `~/.claude` config persisted in a named Docker volume across rebuilds
- VS Code: Prettier (format on save), ESLint (fix on save), GitLens

## Working on This Repo

There is no build, lint, or test pipeline in this repository. Scripts in `scripts/` are TypeScript files intended to be run directly or invoked via GitHub Actions — they are not part of a compiled project.

When modifying plugins, update the corresponding entry in `.claude-plugin/marketplace.json` if metadata (version, description) changes.
