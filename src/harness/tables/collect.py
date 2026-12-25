"""A tool's list, read to its end.

The first page says how the rest is asked for. Where the answer gives a total, or a
number of pages, the pages left are asked for at once, a few at a time; otherwise one
after the other, until the answer says there are no more or a page comes back empty.
What was read is called whole only when the answers show it is.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Optional

from .grid import Header, asks_to_a_row
from .records import NotRecords, Page, Paging, Row, page_of

# A tool's arguments -> what the tool returned.
Call = Callable[[dict[str, Any]], Awaitable[Any]]
_ERROR_CHARS = 600


@dataclass(frozen=True)
class CollectLimits:
    """How much one collection may read. Past any of these it stops and says so."""

    max_calls: int = 200
    max_rows: int = 50_000
    max_seconds: float = 90
    # Calls under way at once.
    at_once: int = 6


class ToolFailed(RuntimeError):
    """The tool answered with an error; its text is for the model."""


@dataclass
class Collected:
    rows: list[Row] = field(default_factory=list)
    where: str = ""
    calls: int = 0
    # Why the list may not be whole; None when it is.
    cut: Optional[str] = None
    # What the model should check about how a spreadsheet's cells were read.
    notes: tuple[str, ...] = ()


def failure_of(result: Any) -> Optional[str]:
    """The text of an answer that is an error, else None."""
    if not isinstance(result, dict):
        return None
    if result.get("isError"):
        items = result.get("content")
        texts = [item["text"] for item in items if isinstance(item, dict) and isinstance(item.get("text"), str)] if isinstance(items, list) else []
        return (" ".join(texts) or "the tool failed")[:_ERROR_CHARS]
    if result.get("error") and not any(isinstance(value, list) for value in result.values()):
        return json.dumps(result, default=str, ensure_ascii=False)[:_ERROR_CHARS]
    return None


class Collector:
    """Reads lists through one tool, all its calls under the same limits."""

    def __init__(self, call: Call, paging: Paging, limits: CollectLimits) -> None:
        self._call, self._paging, self._limits = call, paging, limits
        self._ends = time.monotonic() + limits.max_seconds
        self._slots = asyncio.Semaphore(limits.at_once)
        self._calls = 0
        self._rows = 0

    async def _page(self, arguments: dict[str, Any], header: Optional[Header] = None) -> Optional[Page]:
        """One page; None when a limit was reached before it was asked for."""
        async with self._slots:
            left = self._ends - time.monotonic()
            if self._calls >= self._limits.max_calls or self._rows >= self._limits.max_rows or left <= 0:
                return None
            self._calls += 1
            try:
                result = await asyncio.wait_for(self._call(arguments), left)
            except TimeoutError:
                return None
        failed = failure_of(result)
        if failed is None:
            page = await asyncio.to_thread(page_of, result, header)
            # A tool can put an error in its text without marking the answer as one.
            failed = failure_of(page.rows[0]) if len(page.rows) == 1 and not page.where and page.cell_rows is None else None
            if failed is None:
                self._rows += len(page.rows)
                return page
        raise ToolFailed(failed)

    def _stopped(self) -> str:
        limits = self._limits
        return f"stopped at a limit ({limits.max_calls} calls, {limits.max_rows:,} records or {limits.max_seconds:.0f} seconds)"

    async def all_of(self, arguments: dict[str, Any]) -> Collected:
        """Every record the tool lists for these arguments."""
        paging, asked = self._paging, dict(arguments)
        if paging.size and paging.size not in asked and paging.largest:
            asked[paging.size] = paging.largest
        before = self._calls
        first = await self._page(asked)
        if first is None:
            return Collected(cut=self._stopped())
        out = Collected(rows=list(first.rows), where=first.where, calls=1, notes=first.notes)
        if first.is_full and asks_to_a_row(asked):
            out.cut = "the range asked for is full, so the sheet may go on below it; leave the last row out of the range, as in Sheet1!A:F, to read to the end"
        if first.more is False or not first.rows:
            return out
        if first.total is not None and first.total <= self._start(asked) + len(first.rows):
            return out
        if paging.token and self._next(first):
            await self._by_token(asked, first, out)
        elif paging.page or paging.offset:
            await self._by_number(asked, first, out)
        elif first.more or first.total is not None:
            out.cut = "the tool says there are more records and takes no argument for the next page; narrow it with its filters"
        elif self._may_be_full(asked, first):
            out.cut = "this may be only the first page: the answer doesn't say whether there are more; ask for a larger page or narrow it with its filters"
        out.calls = self._calls - before
        return out

    def _next(self, page: Page) -> Optional[str]:
        """What the page after this one is asked for with."""
        if self._paging.by_last_id:
            return page.last_id if page.more else None
        return page.token

    def _may_be_full(self, asked: dict[str, Any], page: Page) -> bool:
        """Whether an answer that says nothing of more records has as many as a page holds,
        or holds an unknown number in a tool that pages."""
        paging = self._paging
        if page.more is not None or page.total is not None:
            return False
        size = self._number(asked, paging.size, paging.usual or 0)
        return len(page.rows) >= size if size else paging.token is not None

    @staticmethod
    def _number(arguments: dict[str, Any], name: Optional[str], otherwise: int) -> int:
        value = arguments.get(name) if name else None
        try:
            return int(value) if value is not None else otherwise
        except (TypeError, ValueError):
            return otherwise

    def _start(self, asked: dict[str, Any]) -> int:
        return self._number(asked, self._paging.offset, 0)

    async def _by_token(self, asked: dict[str, Any], first: Page, out: Collected) -> None:
        name = self._paging.token
        assert name is not None
        seen: set[str] = set()
        page = first
        while (token := self._next(page)) is not None and page.more is not False:
            if token in seen:
                out.cut = "the tool gave the same next page twice"
                return
            seen.add(token)
            following = await self._page({**asked, name: token}, first.header)
            if following is None:
                out.cut = self._stopped()
                return
            page = following
            out.rows.extend(page.rows)
        if page.more:
            out.cut = "the tool says there are more records and gave no next page"

    async def _by_number(self, asked: dict[str, Any], first: Page, out: Collected) -> None:
        paging, size = self._paging, first.cell_rows or len(first.rows)
        if paging.page:
            begins = first.number if first.number is not None else paging.first_page if paging.first_page is not None else 1
            name, start, step = paging.page, self._number(asked, paging.page, begins), 1
        else:
            assert paging.offset is not None
            name, start, step = paging.offset, self._start(asked), size
        known = self._pages_left(asked, first, start, size)
        if known is not None:
            pages = await asyncio.gather(*(self._page({**asked, name: start + step * index}, first.header) for index in range(1, known + 1)))
            for page in pages:
                if page is None:
                    out.cut = self._stopped()
                elif page.rows == first.rows:
                    out.cut = "the tool gave the first page again for a later one"
                else:
                    out.rows.extend(page.rows)
            if out.cut is None and first.total is not None and start in (0, 1) and len(out.rows) < first.total:
                out.cut = f"the tool counts {first.total:,} records and gave {len(out.rows):,}"
            return
        previous, index = first, 0
        while True:
            index += 1
            page = await self._page({**asked, name: start + step * index}, first.header)
            if page is None:
                out.cut = self._stopped()
                return
            if not page.rows:
                return
            if page.rows == previous.rows:
                out.cut = "the tool gave the same page twice"
                return
            out.rows.extend(page.rows)
            if page.more is False:
                return
            previous = page

    def _pages_left(self, asked: dict[str, Any], first: Page, start: int, size: int) -> Optional[int]:
        """How many pages follow the first, when its answer says."""
        if self._paging.page:
            pages = first.last_page if first.last_page is not None else -(-first.total // size) if first.total is not None else None
            # Counting from 0, the last page's number is one less than how many there are.
            return None if pages is None else max(0, pages - start - (1 if start == 0 else 0))
        if first.total is None:
            return None
        return max(0, -(-(first.total - start) // size) - 1)


__all__ = ["Call", "CollectLimits", "Collected", "Collector", "NotRecords", "ToolFailed", "failure_of"]
