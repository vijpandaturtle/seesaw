"""The use-case catalog: what Seesaw is for, and how a job records which use case it serves.

The catalog has to stay consistent with the pathways it names, and a job for
a use case runs that use case's pathway and keeps the use case on a rerun.
`seesaw use-cases --json` writes the catalog, so the JSON's shape is checked too.
"""

from __future__ import annotations

import json
import sys

import pytest

from seesaw import use_cases
from seesaw.pathways import catalog


def test_the_catalog_is_consistent():
    assert use_cases.problems() == []


def test_every_pathway_belongs_to_a_use_case():
    assert {p: use_cases.for_pathway(p) for p in catalog.names() if use_cases.for_pathway(p) is None} == {}
    assert use_cases.for_pathway("probe_monitor") == "build_a_safety_monitor"
    assert use_cases.for_pathway("concept_direction") == "check_what_a_probe_reads"
    assert use_cases.for_pathway(None) is None


def test_problems_catches_a_bad_entry(monkeypatch):
    bad = dict(use_cases.USE_CASES)
    bad["broken"] = use_cases.UseCase("Broken", "?", "m", "b", status="runnable", area="check", pathways=("nope",))
    bad["vague"] = use_cases.UseCase("Vague", "?", "m", "b", status="partial", area="monitor", pathways=("probe_monitor",))
    monkeypatch.setattr(use_cases, "USE_CASES", bad)
    found = use_cases.problems()
    assert "broken: unknown pathway nope" in found
    assert any(f.startswith("vague: a gap") for f in found)


def test_json_lists_every_use_case(tmp_path):
    out = use_cases.write_json(tmp_path / "use-cases.json")
    data = json.loads(out.read_text())
    assert data["statuses"] == ["runnable", "partial", "planned"]
    first = data["use_cases"][0]
    assert set(first) == {"name", *use_cases.UseCase._fields}
    assert isinstance(first["pathways"], list)
    assert [c["name"] for c in data["use_cases"]] == use_cases.names()


# ── Jobs ─────────────────────────────────────────────────────────────────────
@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("MODAL_RUN_STAGE_URL", raising=False)
    monkeypatch.setenv("SEESAW_DB_PATH", str(tmp_path / "jobs.db"))
    from shared.db import jobs as module

    monkeypatch.setattr(module, "LOGS_DIR", tmp_path / "job_logs")
    return module


def seesaw(monkeypatch, *argv) -> int:
    from seesaw import cli

    monkeypatch.setattr(cli, "_load_env", lambda: None)
    monkeypatch.setattr(sys, "argv", ["seesaw", *argv])
    return cli.main()


def test_a_use_case_runs_its_main_pathway(jobs):
    job = jobs.create("q", params={"use_case": "check_what_a_probe_reads"})
    assert job.params_dict["pathway"] == "concept_direction"
    assert job.params_dict["use_case"] == "check_what_a_probe_reads"
    assert job.params_dict["behavior"] == {"action": "check"}


@pytest.mark.parametrize("params, message", [
    ({"use_case": "nope"}, "unknown use case 'nope'"),
    ({"use_case": "ship_a_probe"}, "is planned, not runnable yet"),
    ({"use_case": "build_a_safety_monitor", "pathway": "concept_direction"}, "runs probe_monitor"),
])
def test_a_use_case_job_is_checked(jobs, params, message):
    with pytest.raises(ValueError, match=message):
        jobs.create("q", params=params)


def test_a_rerun_keeps_the_use_case(jobs, monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "_tokenizer", lambda model: None)
    inputs = {"prompts": ["I loved it"], "contrast_prompts": ["I hated it"],
              "test_prompts": ["Works well"], "test_contrast_prompts": ["Broke at once"]}
    job = jobs.create("Sentiment", params={"use_case": "build_a_safety_monitor"})
    jobs.update(job.id, stage="quill", plan_path=str(tmp_path / "plan.md"),
                params=json.dumps({**job.params_dict, "pathway_params": inputs}))
    again = jobs.rerun(job.id)
    assert again.params_dict["use_case"] == "build_a_safety_monitor"


def test_submit_takes_a_use_case(jobs, monkeypatch, capsys):
    argv = ("jobs", "submit", "q", "--use-case", "build_a_safety_monitor", "--runner", "queue")
    assert seesaw(monkeypatch, *argv) == 0
    [job] = jobs.list_jobs()
    assert job.params_dict == {"use_case": "build_a_safety_monitor", "pathway": "probe_monitor",
                               "behavior": {"action": "monitor"}, "models": [jobs.DEFAULT_MODEL]}


def test_use_cases_command_lists_and_writes_json(monkeypatch, capsys, tmp_path):
    assert seesaw(monkeypatch, "use-cases") == 0
    out = capsys.readouterr().out
    assert "check_what_a_probe_reads" in out and "baseline:" in out
    path = tmp_path / "out.json"
    assert seesaw(monkeypatch, "use-cases", "--json", str(path)) == 0
    assert json.loads(path.read_text())["use_cases"]


def test_every_use_case_has_an_area_and_the_json_lists_them(tmp_path):
    data = use_cases.as_json()
    assert [a["name"] for a in data["areas"]] == ["monitor", "check"]
    assert {c["area"] for c in data["use_cases"]} <= set(use_cases.AREAS)
    # Every area has something runnable in it.
    for area in use_cases.AREAS:
        assert any(c.area == area and c.status == "runnable" for c in use_cases.USE_CASES.values()), area
