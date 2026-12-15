"""benchmarks/history.py: which commits it names, what it leaves out, and what it writes.

The benchmark itself isn't run here: the measurement is replaced with made-up figures.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

_BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"


def _loaded() -> Any:
    # By its path: benchmarks/ is a folder of scripts, not a package on the path.
    spec = importlib.util.spec_from_file_location("benchmark_history", _BENCHMARKS / "history.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


history = _loaded()
check = history.check


def _figures(billed: int, loop: float) -> dict[str, dict[str, Any]]:
    return {"with the harness": {"billed_input_tokens": billed, "prompt_tokens": billed * 4, "loop_ms_per_step": loop}}


def _log(*records: tuple[str, str, str, str]) -> str:
    return "".join("\x1f".join(record) + "\x1e\n" for record in records)


def test_commits_come_oldest_first_and_a_merge_is_named_by_its_pull_request() -> None:
    log = _log(
        ("b" * 40, "2026-01-02", "Merge pull request #7 from someone/a-branch", "Send less on a tool load\n\nMore."),
        ("a" * 40, "2026-01-01", "fix: a plain commit (#6)", ""),
    )
    commits = history.parsed(log)
    assert [commit.sha[0] for commit in commits] == ["a", "b"]
    assert commits[0].title == "fix: a plain commit (#6)"
    assert commits[1].title == "Send less on a tool load (#7)"
    assert commits[1].date == "2026-01-02"


def test_a_merge_with_no_body_keeps_its_subject() -> None:
    (commit,) = history.parsed(_log(("c" * 40, "2026-01-03", "Merge pull request #8 from someone/b", "")))
    assert commit.title == "Merge pull request #8 from someone/b"


def test_a_commit_the_benchmark_cannot_run_on_is_left_out_and_not_tried_again(monkeypatch: Any, tmp_path: Path) -> None:
    old, new = history.Commit("a" * 40, "2026-01-01", "old"), history.Commit("b" * 40, "2026-01-02", "new")
    tried: list[str] = []

    def measured(package: Path, repeats: int) -> Any:
        tried.append(package.name)
        if package.name == old.sha:
            raise check.CannotCompare("the benchmark didn't run on /somewhere/src: ImportError: no such name")
        # The second round is the faster one: the fastest of each time counts.
        return _figures(100, 9.0 if tried.count(package.name) == 1 else 7.0)

    monkeypatch.setattr(check, "package_at", lambda sha, into: into)
    monkeypatch.setattr(check, "measured", measured)
    points, left_out = history.history([old, new], repeats=1, rounds=2)
    assert [point.commit for point in points] == [new]
    assert points[0].figures["with the harness"]["loop_ms_per_step"] == 7.0
    assert left_out == [(old, "no such name")]
    assert tried.count(old.sha) == 1


def test_the_table_ends_with_the_change_from_the_first_commit_to_the_last() -> None:
    points = [
        history.Point(history.Commit("a" * 40, "2026-01-01", "before | after"), _figures(200, 10.0)),
        history.Point(history.Commit("b" * 40, "2026-01-02", "cheaper"), _figures(150, 8.0)),
    ]
    plain = history.table(points, markdown=False).splitlines()
    assert plain[1].startswith("aaaaaaa  2026-01-01") and "200" in plain[1]
    assert "-25.0%" in plain[-1] and "-20.0%" in plain[-1]
    marked = history.table(points, markdown=True).splitlines()
    # A bar in a title would end the cell.
    assert "before \\| after" in marked[2]
    assert all(line.count(" | ") == marked[0].count(" | ") for line in (marked[3], marked[4]))


def test_the_page_carries_the_history_and_a_title_cannot_close_its_script() -> None:
    points = [history.Point(history.Commit("a" * 40, "2026-01-01", "</script><b>hello"), _figures(200, 10.0))]
    data = history.as_data(points)
    assert data["assemblies"] == ["with the harness"]
    assert set(data["labels"]) == set(history.SHOWN)
    html = history.page(data)
    assert "/*DATA*/null" not in html
    assert "</script><b>hello" not in html
    inside = html.split("const DATA = ", 1)[1].split(";\n", 1)[0]
    assert json.loads(inside)["commits"][0]["title"] == "</script><b>hello"


def test_every_figure_shown_has_a_label_and_the_checker_knows_it() -> None:
    known = {*check.WORK, *check.SIZES, *check.TIMES, *check.PARTS}
    assert set(history.SHOWN) <= known
    assert set(history.ONCE) <= set(history.SHOWN)
