# Dependencies: PyYAML
# Install: python -m pip install PyYAML

"""
skills: Progressive disclosure. LLMs can list/load skill files.
Skill files live in <cwd>/_ex6/_skills/*.md or <cwd>/skills/*.md (resolved per call from ctx.cwd).
Requires yaml frontmatter with name and description fields.

Skill format uses anthropic's skill format, using progressive disclosure:


---
name: <skill-id>
description: <what it does + when to use it>
---
# Instructions...
blah blah.
blah
"""
import os
import ex6
import yaml
from pathlib import Path


def _skill_paths(ctx):
    root = Path(ctx.cwd or os.getcwd())
    return {p.stem: p for d in ("_ex6/_skills", "skills") for p in sorted((root / d).glob("*.md"))}


def _parse_frontmatter(path, text):
    """Parse yaml frontmatter from --- delimited block. Returns (name, description, body)."""
    if not text.startswith("---"):
        raise ValueError(f"{path}: missing frontmatter")
    lines = text.split("\n")
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            fm = yaml.safe_load("\n".join(lines[1:i])) or {}
            body = "\n".join(lines[i+1:]).lstrip("\n")
            if "name" not in fm:
                raise ValueError(f"{path}: frontmatter missing 'name'")
            if "description" not in fm:
                raise ValueError(f"{path}: frontmatter missing 'description'")
            return fm["name"], fm["description"], body
    raise ValueError(f"{path}: missing closing '---'")


def _list_skills(ctx):
    skills = []
    for sid, p in _skill_paths(ctx).items():
        try:
            skills.append(_parse_frontmatter(p, p.read_text(encoding="utf-8"))[:2])
        except Exception as e:
            skills.append((sid, f"(broken skill file, failed to load: {str(e).splitlines()[0]})"))
    return skills


def load_skill(ctx: ex6.Context, skill_id: str = "") -> str:
    if not skill_id:
        lines = [f"{sid}: {desc}" for sid, desc in _list_skills(ctx)]
        return "\n".join(lines) if lines else "(no skills are available!)"
    paths = _skill_paths(ctx)
    if skill_id not in paths:
        raise ValueError(f"Unknown skill '{skill_id}'. Available: {', '.join(paths)}")
    name, _, body = _parse_frontmatter(paths[skill_id], paths[skill_id].read_text(encoding="utf-8"))
    return f"[skill: {name}]\n{body}"


def _description(ctx):
    doc = "Load a skill's content into the conversation. Omit skill_id to list current skills.\n"
    skills = _list_skills(ctx)
    if not skills:
        return doc + "No skills exist."
    return doc + "Available skills:\n" + "".join(f"  {sid}: {desc}\n" for sid, desc in skills)


load_skill.get_ex6_description = _description
