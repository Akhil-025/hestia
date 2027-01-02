"""
modules/prometheus/skills.py

Prometheus's deeper abilities. Each file beside this one keeps one kind.
"""
from __future__ import annotations

from core.skills import Skills

SKILLS = Skills("prometheus")

from modules.prometheus import feeds, headline_skills, market_skills, news_skills, past_skills, pulse_skills, reader_skills, site_skills, sites  # noqa: E402  (these files use the frame above)

for _more in (feeds, market_skills, news_skills, past_skills, pulse_skills, reader_skills, site_skills, sites, headline_skills):
    SKILLS.items.update(_more.SKILLS.items)
