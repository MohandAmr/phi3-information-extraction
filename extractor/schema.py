"""Target schema: the structured fields we pull out of a job posting."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

EmploymentType = Literal["full-time", "part-time", "internship", "contract"]
WorkMode = Literal["onsite", "remote", "hybrid"]


class JobPosting(BaseModel):
    job_title: str
    company: Optional[str] = None
    location: Optional[str] = None
    employment_type: Optional[EmploymentType] = None
    work_mode: Optional[WorkMode] = None
    min_years_experience: Optional[int] = Field(default=None, ge=0, le=40)
    skills: list[str] = Field(default_factory=list)

    @field_validator("skills")
    @classmethod
    def dedupe_skills(cls, v: list[str]) -> list[str]:
        seen, out = set(), []
        for s in (x.strip() for x in v):
            if s and s.lower() not in seen:
                seen.add(s.lower())
                out.append(s)
        return out

    @field_validator("employment_type", "work_mode", mode="before")
    @classmethod
    def normalise_enum(cls, v):
        if isinstance(v, str):
            v = v.strip().lower().replace("_", "-").replace(" ", "-")
            v = {"fulltime": "full-time", "parttime": "part-time", "on-site": "onsite", "intern": "internship"}.get(v, v)
            return v or None
        return v


FIELDS = list(JobPosting.model_fields)
