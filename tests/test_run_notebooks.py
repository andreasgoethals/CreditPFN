# These pin the template contracts — notebooks discovered alphabetically, and
# `All_Results.md` sorted alphabetically with each block verbatim.
"""`src/utils/run_notebooks.py` — the runner and the two summary documents.

The end-to-end test executes a real one-cell notebook in a subprocess. It is marked `slow`
because it is, and it is here anyway: the runner's whole job is that a notebook produces
the same files whether a person or a script runs it, and only an actual execution shows that.
"""

from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.usefixtures("bare_storage_env")

from src.utils import run_notebooks as rn


def make_notebook(path, cells: list[str]) -> None:
    """Write a minimal but valid .ipynb."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cells": [
                    {"id": f"cell-{i}", "cell_type": "code", "source": [c], "metadata": {}, "outputs": [],
                     "execution_count": None}
                    for i, c in enumerate(cells)
                ],
                "metadata": {},
                "nbformat": 4,
                "nbformat_minor": 5,
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def notebook_folder(tmp_path, monkeypatch):
    folder = tmp_path / "notebooks"
    folder.mkdir()
    monkeypatch.setattr(rn, "notebooks_dir", lambda: folder)
    return folder


def save_summary(path, text):
    make_notebook(path, [f"print({text!r})"])
    nb = json.loads(path.read_text(encoding="utf-8"))
    nb["cells"][-1]["execution_count"] = 1
    nb["cells"][-1]["outputs"] = [{"output_type": "stream", "name": "stdout", "text": text}]
    path.write_text(json.dumps(nb), encoding="utf-8")


def test_discovery_is_alphabetical(tmp_path, monkeypatch) -> None:
    """Alphabetical order is also the order both summary documents use, so it has to be
    stable — and discovered rather than listed, because a hard-coded list stops covering a
    notebook someone added."""
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    for name in ("zeta", "alpha", "mid"):
        make_notebook(tmp_path / f"{name}.ipynb", ["print(1)"])
    assert rn.discover() == ("alpha", "mid", "zeta")


def test_a_selector_matches_by_substring_not_by_equality(tmp_path, monkeypatch) -> None:
    """`--only` has to accept a fragment. The real stems carry a numeric prefix and a space
    (`0.0. raw_data_exploration`), so an equality match makes the flag unusable from a shell —
    and `discover` used to return the selector verbatim, which turned `--only exploration`
    into a "notebook not found" failure instead of running the two exploration notebooks."""
    monkeypatch.setattr(rn, "notebooks_dir", lambda: tmp_path)
    for name in ("0.0. raw_data_exploration", "0.1. processed_data_exploration",
                 "1.3. results_pd"):
        make_notebook(tmp_path / f"{name}.ipynb", ["print(1)"])

    assert rn.discover(("exploration",)) == ("0.0. raw_data_exploration",
                                             "0.1. processed_data_exploration")
    assert rn.discover(("1.3",)) == ("1.3. results_pd",)
    assert rn.discover(("RAW_DATA",)) == ("0.0. raw_data_exploration",)   # case-insensitive
    assert rn.discover(("1.3", "processed")) == ("0.1. processed_data_exploration",
                                                 "1.3. results_pd")
    # A selector that matches nothing yields nothing, so `main` can say so and exit non-zero
    # rather than inventing a filename and failing deep inside execution.
    assert rn.discover(("nonexistent",)) == ()


def test_summary_reads_final_code_stdout_not_setup_messages_or_warnings(notebook_folder):
    path = notebook_folder / "nb.ipynb"
    save_summary(path, "SUMMARY: Δ = 0.1\n")
    nb = json.loads(path.read_text(encoding="utf-8"))
    setup = dict(nb["cells"][0], source=["print('setup')"], outputs=[
        {"output_type": "stream", "name": "stdout", "text": "setup diagnostic"}])
    nb["cells"].insert(0, setup)
    nb["cells"][-1]["outputs"].append(
        {"output_type": "stream", "name": "stderr", "text": "warning diagnostic"})
    nb["cells"] += [{"cell_type": "markdown", "source": ["# trailing notes"]},
                    {"cell_type": "code", "source": [], "outputs": []}]
    path.write_text(json.dumps(nb), encoding="utf-8")
    assert rn._notebook_summary("nb") == "SUMMARY: Δ = 0.1\n"


def test_captions_are_grouped_per_notebook_in_order(isolated_output, monkeypatch) -> None:
    """ONE CAPTIONS.md for the project, built from each notebook's manifest — so it can be
    regenerated after an interactive run without executing anything."""
    from src.visualize.figures import manifest_path

    for name, entries in {
        "b_second": [{"index": 1, "stem": "01_x", "name": "x", "caption": "Caption X."}],
        "a_first": [
            {"index": 1, "stem": "01_p", "name": "p", "caption": "Caption P."},
            {"index": 2, "stem": "02_q", "name": "q", "caption": "Caption Q."},
        ],
    }.items():
        folder = manifest_path(name)
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.write_text(json.dumps(entries), encoding="utf-8")

    text = rn.write_captions(("a_first", "b_second")).read_text(encoding="utf-8")
    assert text.index("## a_first") < text.index("## b_second")
    assert text.index("01_p") < text.index("02_q")
    for caption in ("Caption P.", "Caption Q.", "Caption X."):
        assert caption in text


def test_a_missing_caption_is_flagged_not_skipped(isolated_output) -> None:
    """A gap should be visible in the document that is supposed to contain it."""
    from src.visualize.figures import manifest_path

    folder = manifest_path("nb")
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.write_text(
        json.dumps([{"index": 1, "stem": "01_x", "name": "x", "caption": ""}]), encoding="utf-8"
    )
    assert "MISSING CAPTION" in rn.write_captions(("nb",)).read_text(encoding="utf-8")


def test_a_notebook_with_no_figures_still_gets_a_section(isolated_output) -> None:
    assert "_No figures produced._" in rn.write_captions(("empty",)).read_text(encoding="utf-8")


def test_all_results_is_sorted_alphabetically_by_notebook(isolated_output, notebook_folder) -> None:
    """One block per notebook, verbatim, alphabetical — even when passed out of order."""
    for name, text in (("a", "SUMMARY A"), ("b", "SUMMARY B")):
        save_summary(notebook_folder / f"{name}.ipynb", text)

    # Passed b-then-a on purpose: the file must still come out a-then-b.
    written = rn.write_all_results(("b", "a")).read_text(encoding="utf-8")
    assert written.index("SUMMARY A") < written.index("SUMMARY B")
    assert written.index("## a") < written.index("## b")


def test_a_missing_notebook_is_reported_not_raised(isolated_output, monkeypatch) -> None:
    """One bad notebook must not take the other eleven down with it."""
    result = rn.run_one("does_not_exist")
    assert result.ok is False and "not found" in result.error


def test_summarise_says_where_everything_went() -> None:
    results = [
        rn.NotebookResult("ok_one", True, 1.2, 3),
        rn.NotebookResult("broken", False, 0.4, 0, "ValueError: nope"),
    ]
    text = rn.summarise(results)
    assert "OK" in text and "FAILED" in text and "ValueError: nope" in text
    assert "1/2 notebooks OK" in text
    assert rn.summarise([]) == "No notebooks found in notebooks/."


@pytest.mark.slow
def test_end_to_end_a_notebook_saves_its_own_figure(isolated_output, monkeypatch) -> None:
    """The property the whole design rests on: the NOTEBOOK writes the files, so a runner
    execution and an interactive Run All produce the same thing.

    `run_one` plus the two writers rather than `run_all`: the process pool starts a fresh
    interpreter that does not inherit monkeypatches, so a redirected `notebooks_dir` would
    be invisible to it. Environment variables ARE inherited, which is how `isolated_output`
    still keeps the figures out of the repository. `run_all` is exactly these three calls
    plus the pool, and each is covered.
    """
    from src.utils.paths import REPO_ROOT
    from src.visualize.paths import figures_dir

    nb_dir = isolated_output / "notebooks"
    monkeypatch.setattr(rn, "notebooks_dir", lambda: nb_dir)
    make_notebook(
        nb_dir / "smoke.ipynb",
        [
            "import sys\n"
            f"sys.path.insert(0, r{str(REPO_ROOT)!r})\n"
            "import matplotlib.pyplot as plt\n"
            "from src.visualize import figures, style\n"
            "style.apply()\n"
            "save = figures.FigureSaver('smoke')\n"
            "fig, ax = plt.subplots(figsize=style.figsize(style.WIDTH_HALF))\n"
            "ax.plot([0, 1], [0, 1])\n"
            "save(fig, 'line', caption='A line from (0,0) to (1,1).')\n"
            "print('SMOKE SUMMARY: 1 figure')\n"
        ],
    )
    result = rn.run_one("smoke")
    assert result.ok, result.error
    assert result.n_figures == 1
    folder = figures_dir() / "general"
    assert (folder / "general__smoke__01_line.pdf").is_file()
    assert all(p.suffix == ".pdf" for p in folder.iterdir() if p.is_file())
    from src.utils.paths import logs_dir
    assert not logs_dir().exists()
    saved = json.loads((nb_dir / "smoke.ipynb").read_text(encoding="utf-8"))
    assert saved["cells"][0]["execution_count"] == 1

    from src.visualize.paths import all_results_path, captions_path

    rn.write_captions(("smoke",))
    rn.write_all_results(("smoke",))
    assert "A line from (0,0) to (1,1)." in captions_path().read_text(encoding="utf-8")
    assert "SMOKE SUMMARY: 1 figure" in all_results_path().read_text(encoding="utf-8")


def test_summaries_only_is_not_destructive(isolated_output, notebook_folder) -> None:
    """`--summaries-only` must rebuild `All_Results.md` in full, not gut it.

    Saved notebook output is the source, so deleting redundant transcripts cannot erase it.
    """
    save_summary(notebook_folder / "nb.ipynb", "## nb\nthe measured numbers\n")

    first = rn.write_all_results(("nb",)).read_text(encoding="utf-8")
    assert "the measured numbers" in first

    second = rn.write_all_results(("nb",)).read_text(encoding="utf-8")
    assert "the measured numbers" in second, "rebuild lost the captured summary"
    assert "(no output captured)" not in second
    assert first == second, "rebuilding from disk must be idempotent"


def test_a_partial_run_does_not_narrow_the_shared_documents(isolated_output, notebook_folder) -> None:
    """`--only` must not shrink CAPTIONS.md / All_Results.md to the notebooks it ran.

    Both are single project-wide documents assembled from caption metadata and notebook
    output. `run_all` used to write them over the SUBSET it executed, so
    `--only 2.0 2.1` cut CAPTIONS.md from 435 lines to 191 — deleting four notebooks' captions
    from a file that is now tracked in git.
    """
    from src.visualize.figures import manifest_path
    from src.visualize.paths import figure_prefix

    for name in ("a_first", "b_second"):
        folder = manifest_path(name)
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.write_text(
            json.dumps([{"index": 1, "stem": figure_prefix(name) + "01_x", "name": "x",
                         "caption": f"Caption of {name}."}]), encoding="utf-8")
        save_summary(notebook_folder / f"{name}.ipynb", f"SUMMARY OF {name}")

    # Run only ONE of the two; both must still appear in both documents.
    ran = rn.run_all(("a_first",), max_workers=1)
    assert ran[0].ok, ran[0].error

    captions = rn.captions_path().read_text(encoding="utf-8")
    results = rn.all_results_path().read_text(encoding="utf-8")
    for name in ("a_first", "b_second"):
        assert f"## {name}" in captions, f"{name} vanished from CAPTIONS.md"
        assert f"SUMMARY OF {name}" in results, f"{name} vanished from All_Results.md"


@pytest.mark.slow
def test_failed_rerun_cannot_publish_a_previous_success(isolated_output, notebook_folder):
    path = notebook_folder / "fails.ipynb"
    save_summary(path, "OLD SUCCESS")
    nb = json.loads(path.read_text(encoding="utf-8"))
    nb["cells"].insert(0, {"id": "failure", "cell_type": "code", "metadata": {},
                           "source": ["raise ValueError('current failure')"],
                           "outputs": [], "execution_count": None})
    path.write_text(json.dumps(nb), encoding="utf-8")
    result = rn.run_one("fails")
    assert not result.ok and "current failure" in result.error
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["cells"][-1]["outputs"] == []
    assert saved["cells"][-1]["execution_count"] is None
    summary = rn.write_all_results(("fails",)).read_text(encoding="utf-8")
    assert "OLD SUCCESS" not in summary
    assert "Notebook execution failed" in summary


def test_full_run_invalidates_old_outputs_before_starting_workers(isolated_output, notebook_folder, monkeypatch):
    import matplotlib.pyplot as plt

    from src.visualize.figures import FigureSaver
    save_summary(notebook_folder / "nb.ipynb", "OLD SUCCESS")
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    saver = FigureSaver("nb")
    saver(fig, "old", caption="Old caption.")
    plt.close(fig)
    rn.write_all_results(("nb",))
    rn.write_captions(("nb",))

    def stop_before_workers(**kwargs):
        assert not rn.all_results_path().exists()
        assert not rn.captions_path().exists()
        assert not saver.last_path.exists()
        assert rn._notebook_summary("nb") == ""
        raise RuntimeError("cancelled before workers")

    monkeypatch.setattr(rn, "ThreadPoolExecutor", stop_before_workers)
    with pytest.raises(RuntimeError, match="cancelled before workers"):
        rn.run_all()


def test_invalid_worker_count_preserves_previous_outputs(isolated_output, notebook_folder):
    save_summary(notebook_folder / "nb.ipynb", "OLD SUCCESS")
    with pytest.raises(ValueError, match="workers"):
        rn.run_all(max_workers=0)
    assert rn._notebook_summary("nb") == "OLD SUCCESS"


def test_previous_runtime_ignores_missing_or_invalid_timestamps():
    notebook = {"cells": [{"metadata": {"execution": timing}} for timing in (
        {"iopub.status.busy": "2026-10-01T10:00:00Z",
         "iopub.status.idle": "2026-10-01T10:00:12Z"},
        {}, {"iopub.status.busy": "invalid"},
    )]}
    assert rn._previous_seconds(notebook) == 12


def test_auto_workers_respect_memory_affinity_threads_and_selection(monkeypatch):
    from types import SimpleNamespace

    import psutil

    monkeypatch.setattr(rn.os, "process_cpu_count", lambda: 16, raising=False)
    monkeypatch.setattr(psutil, "Process", lambda: SimpleNamespace(cpu_affinity=lambda: range(8)))
    memory = SimpleNamespace(available=16 * 1024**3)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: memory)
    assert rn._worker_count(17, None, 1) == 6
    assert rn._worker_count(17, None, 2) == 4
    assert rn._worker_count(17, 3, 1) == 3
    assert rn._worker_count(2, 8, 1) == 2
    memory.available = 512 * 1024**2
    assert rn._worker_count(17, None, 1) == 1


def test_auto_workers_overlap_and_share_a_pinned_snapshot(isolated_output, notebook_folder, monkeypatch):
    """Exercise scheduling, failure isolation and output order without opening a kernel."""
    from threading import Barrier

    from src.utils import result_store

    for name in ("rq1/a", "rq2/b", "appendix/c"):
        make_notebook(notebook_folder / f"{name}.ipynb", ["print(1)"])
    snapshot = "b" * 64
    wait_for_peer = Barrier(2, timeout=10)
    started = []

    def fake_run(name, timeout, **kwargs):
        started.append((name, kwargs["_snapshot"]))
        if name != "rq1/a":
            wait_for_peer.wait()
        if name == "rq2/b":
            raise RuntimeError("expected failure")
        return rn.NotebookResult(name, True, 0, 0)

    monkeypatch.setattr(result_store, "selected_snapshot", lambda: snapshot)
    monkeypatch.setattr(rn, "_worker_count", lambda count, limit, threads: 2)
    monkeypatch.setattr(rn, "run_one", fake_run)
    results = rn.run_all()
    assert sorted(started) == [(name, snapshot) for name in ("appendix/c", "rq1/a", "rq2/b")]
    assert [r.name for r in results] == ["rq1/a", "rq2/b", "appendix/c"]
    assert [r.ok for r in results] == [True, False, True]
    assert "expected failure" in results[1].error


def test_missing_pinned_snapshot_fails_before_clearing(isolated_output, notebook_folder, monkeypatch):
    save_summary(notebook_folder / "nb.ipynb", "PREVIOUS")
    monkeypatch.setenv("CREDITPFN_REPORT_SHA256", "a" * 64)
    with pytest.raises(FileNotFoundError):
        rn.run_all()
    assert rn._notebook_summary("nb") == "PREVIOUS"


@pytest.mark.slow
def test_two_real_workers_overlap_and_report_progress(isolated_output, notebook_folder, capsys):
    """The supervisors must launch distinct kernel processes with limited BLAS threads."""
    import sys
    for name in ("a", "b"):
        make_notebook(notebook_folder / f"{name}.ipynb", [
            "import os, sys, time, json, numpy\n"
            "from threadpoolctl import threadpool_info\n"
            "started = time.time()\n"
            "time.sleep(4)\n"
            "print(json.dumps(dict(start=started, end=time.time(), pid=os.getpid(), "
            "python=sys.executable, threads=os.environ['OPENBLAS_NUM_THREADS'], "
            "native_threads=[pool['num_threads'] for pool in threadpool_info()])))",
        ])
    results = rn.run_all(max_workers=2, progress_interval=.5)
    assert all(result.ok for result in results), [r.error for r in results]
    saved = [json.loads(rn._notebook_summary(name)) for name in ("a", "b")]
    assert saved[0]["pid"] != saved[1]["pid"]
    assert max(row["start"] for row in saved) < min(row["end"] for row in saved)
    assert all(row["python"].casefold() == sys.executable.casefold() for row in saved)
    assert all(row["threads"] == "1" for row in saved)
    assert all(row["native_threads"] and set(row["native_threads"]) == {1} for row in saved)
    output = capsys.readouterr().out
    for marker in ("[start] a", "[start] b", "cell 1/1", "[progress]", "[finished 2/2]"):
        assert marker in output


def test_failed_notebook_does_not_stop_other_workers(isolated_output, notebook_folder, capsys):
    make_notebook(notebook_folder / "a_fails.ipynb", ["raise ValueError('expected failure')"])
    make_notebook(notebook_folder / "b_ok.ipynb", ["print('CURRENT SUCCESS')"])
    results = rn.run_all(max_workers=2)
    assert [result.ok for result in results] == [False, True]
    assert "expected failure" in results[0].error
    assert "CURRENT SUCCESS" in rn.all_results_path().read_text(encoding="utf-8")
    assert "[finished 2/2]" in capsys.readouterr().out


@pytest.mark.parametrize("full", [True, False])
def test_changed_pdf_aborts_before_any_output_is_cleared(isolated_output, notebook_folder, full):
    import matplotlib.pyplot as plt

    from src.visualize import figures

    saved = []
    for name in ("a", "b", "c"):
        notebook = notebook_folder / f"{name}.ipynb"
        save_summary(notebook, "last successful run")
        saver = figures.FigureSaver(name)
        fig = plt.figure()
        try:
            saver(fig, "first", caption="Prior figure.")
        finally:
            plt.close(fig)
        saved.extend([notebook, figures.manifest_path(name), saver.last_path])
    figures.owned_pdfs("b")[0].write_bytes(b"edited outside the notebook")
    before = {p: p.read_bytes() for p in saved}
    with pytest.raises(ValueError, match="Preserving changed"):
        rn.run_all(None if full else ("a", "b"), max_workers=1)
    assert {p: p.read_bytes() for p in saved} == before


def test_expensive_notebooks_start_first_but_reports_stay_sorted(isolated_output, notebook_folder, monkeypatch):
    calls = []
    for name, seconds in (("a_short", 5), ("b_long", 30)):
        path = notebook_folder / f"{name}.ipynb"
        make_notebook(path, ["print('summary')"])
        notebook = json.loads(path.read_text(encoding="utf-8"))
        notebook['cells'][0]['metadata']['execution'] = {
            "iopub.status.busy": "2026-10-01T10:00:00Z",
            "iopub.status.idle": f"2026-10-01T10:00:{seconds:02d}Z",
        }
        path.write_text(json.dumps(notebook), encoding="utf-8")

    def fake_run(name, timeout, **kwargs):
        calls.append(name)
        return rn.NotebookResult(name, True, 0, 0)

    monkeypatch.setattr(rn, "run_one", fake_run)
    results = rn.run_all(max_workers=1)
    assert calls == ["b_long", "a_short"]
    assert [result.name for result in results] == ["a_short", "b_long"]
    summary = rn.all_results_path().read_text(encoding="utf-8")
    assert summary.index("## a_short") < summary.index("## b_long")
