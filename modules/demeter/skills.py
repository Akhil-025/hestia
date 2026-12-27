"""
modules/demeter/skills.py

Demeter's abilities, gathered from the files beside this one. Those that only count while you cook come first, so that "next" is
the next step and not something else.
"""
from __future__ import annotations

from core.skills import Skills
from modules.demeter import cook_skills, kitchen_skills, pantry_skills, plan_skills, recipe_skills

SKILLS = Skills("demeter")
for _part in (cook_skills, kitchen_skills, plan_skills, pantry_skills, recipe_skills):
    SKILLS.items.update(_part.SKILLS.items)
