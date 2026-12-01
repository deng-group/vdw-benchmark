#!/usr/bin/env bash
# Link the skills in this repository into agent skill folders. For Claude Code, installing the plugin is the alternative: /plugin marketplace add deng-group/vdw-benchmark, then /plugin install vdw-benchmark@deng-group-vdw.
# Usage: scripts/install_skill.sh [SKILLS_DIR ...]. Without arguments it links into ~/.claude/skills and ~/.codex/skills for the agents installed on this machine.
set -euo pipefail
ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
  [ -d "$HOME/.claude" ] && targets+=("$HOME/.claude/skills")
  [ -d "$HOME/.codex" ] && targets+=("$HOME/.codex/skills")
fi
if [ ${#targets[@]} -eq 0 ]; then
  echo "No agent folders found. Pass a skills folder, e.g. scripts/install_skill.sh ~/.claude/skills" >&2
  exit 1
fi

for dir in "${targets[@]}"; do
  mkdir -p "$dir"
  for skill in "$ROOT"/skills/*/; do
    name="$(basename "$skill")"
    link="$dir/$name"
    if [ -e "$link" ] && [ ! -L "$link" ]; then
      echo "skip $link: exists and is not a link" >&2
      continue
    fi
    ln -sfn "${skill%/}" "$link"
    echo "linked $link -> ${skill%/}"
  done
done
