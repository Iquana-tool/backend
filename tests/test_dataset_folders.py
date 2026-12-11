"""A new dataset never reuses a folder that a deleted dataset left behind or another dataset owns."""
import asyncio
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import database, import_models
from app.database.users import Users
from app.services.database_access import datasets as datasets_db

import_models()


def _session(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_db, "DATASETS_DIR", str(tmp_path))
    engine = create_engine(f"sqlite:///{tmp_path / 'f.db'}")
    database.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    db.add(Users(username="ann", hashed_password="x"))
    db.commit()
    return engine, db


def _create(db, name):
    return asyncio.run(datasets_db.create_new_dataset(name=name, description="", owner_username="ann", db=db))


def test_a_leftover_folder_with_files_is_not_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets_db, "DATASETS_DIR", str(tmp_path))
    engine = create_engine(f"sqlite:///{tmp_path / 'f.db'}")
    database.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    db.add(Users(username="ann", hashed_password="x"))
    db.commit()
    leftover = tmp_path / "Reef" / "images"
    leftover.mkdir(parents=True)
    (leftover / "frag.JPG").write_bytes(b"x")
    (tmp_path / "Empty").mkdir()

    reef = asyncio.run(datasets_db.create_new_dataset(name="Reef", description="", owner_username="ann", db=db))
    empty = asyncio.run(datasets_db.create_new_dataset(name="Empty", description="", owner_username="ann", db=db))

    assert reef.folder_path == os.path.join(str(tmp_path), "Reef (2)")
    assert empty.folder_path == os.path.join(str(tmp_path), "Empty")  # an empty folder is fine
    db.close()
    engine.dispose()


def test_an_empty_folder_another_dataset_owns_is_not_reused(tmp_path, monkeypatch):
    engine, db = _session(tmp_path, monkeypatch)
    # "Reef (2)" gets the fallback folder of "Reef"; a dataset later called "Reef (2)" must not share it.
    (tmp_path / "Reef" / "images").mkdir(parents=True)
    (tmp_path / "Reef" / "images" / "frag.JPG").write_bytes(b"x")
    reef = _create(db, "Reef")
    named = _create(db, "Reef (2)")
    assert reef.folder_path == os.path.join(str(tmp_path), "Reef (2)")
    assert named.folder_path not in (reef.folder_path, os.path.join(str(tmp_path), "Reef"))

    db.close()
    engine.dispose()


def test_a_renamed_datasets_empty_folder_is_not_reused_by_its_old_name(tmp_path, monkeypatch):
    engine, db = _session(tmp_path, monkeypatch)
    lagoon = _create(db, "Lagoon")
    lagoon.name = "Lagoon 2025"  # a rename keeps the folder
    db.commit()

    again = _create(db, "Lagoon")
    assert lagoon.folder_path == os.path.join(str(tmp_path), "Lagoon")
    assert again.folder_path == os.path.join(str(tmp_path), "Lagoon (2)")
    db.close()
    engine.dispose()


def test_deleting_a_dataset_keeps_a_folder_another_dataset_still_uses(tmp_path, monkeypatch):
    engine, db = _session(tmp_path, monkeypatch)
    first = _create(db, "Corals")
    second = _create(db, "Corals copy")
    second.folder_path = first.folder_path  # as an older instance could have left it
    db.commit()
    (tmp_path / "Corals" / "frag.JPG").write_bytes(b"x")

    asyncio.run(datasets_db.delete_dataset(first.id, db))
    assert (tmp_path / "Corals" / "frag.JPG").exists()

    asyncio.run(datasets_db.delete_dataset(second.id, db))
    assert not (tmp_path / "Corals").exists()
    db.close()
    engine.dispose()
