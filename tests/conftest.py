import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

SHOP_ITEMS = [
    (1, "Blue Pen", 1.5, "stationery"),
    (2, "Desk Lamp", 20.0, "furniture"),
    (3, "Notebook", 3.25, "stationery"),
    (4, "Stapler", 7.0, "stationery"),
    (5, "Paper Clip", 0.1, "stationery"),
    (6, "Mystery", 9.0, None),
    (7, "Notebook", 4.0, "stationery"),  # duplicate name, to test DISTINCT samples
]


@pytest.fixture
def shop_path(tmp_path: Path) -> Path:
    """A tiny database whose path contains a space (and backslashes on Windows)."""
    path = tmp_path / "dir with space" / "shop.sqlite"
    path.parent.mkdir()
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE items (
            id INTEGER PRIMARY KEY,
            name TEXT,
            price REAL,
            category TEXT
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            item_id INTEGER REFERENCES items(id),
            qty INTEGER
        );
        """
    )
    con.executemany("INSERT INTO items VALUES (?, ?, ?, ?)", SHOP_ITEMS)
    con.executemany("INSERT INTO orders VALUES (?, ?, ?)", [(1, 1, 2), (2, 3, 1)])
    con.commit()
    con.close()
    return path


@pytest.fixture
def db_path(shop_path: Path) -> Callable[[str], Path]:
    def resolve(db_id: str) -> Path:
        assert db_id == "shop", f"unexpected db_id {db_id}"
        return shop_path

    return resolve
