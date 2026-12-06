"""Persistence for run inputs, events, metrics and status."""

import csv
import gzip
import io
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Callable, Iterator, TextIO


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"{path}: no rows to write")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class ResultWriter:
    def __init__(self, out: Path):
        self.out = out
        self._events: TextIO | None = None

    def json(self, name: str, data) -> None:
        write_json(self.out / name, data)

    def csv(self, name: str, rows: list[dict]) -> None:
        write_csv(self.out / name, rows)

    @contextmanager
    def event_stream(self) -> Iterator[None]:
        with (self.out / "events.jsonl.gz").open("wb") as file:
            with gzip.GzipFile(fileobj=file, filename="", mode="wb", compresslevel=3, mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8") as events:
                    self._events = events
                    try:
                        yield
                    finally:
                        self._events = None

    def emit(self, case_id: str, row: dict) -> None:
        if self._events is None:
            raise RuntimeError("event stream is not open")
        self._events.write(json.dumps({**row, "case_id": case_id}, separators=(",", ":")) + "\n")

    def logger(self, case_id: str) -> Callable[[dict], None]:
        return partial(self.emit, case_id)
