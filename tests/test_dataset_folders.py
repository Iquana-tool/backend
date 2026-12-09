"""A new dataset never reuses a folder that a deleted dataset of the same name left behind."""
import asyncio
import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database import database, import_models
from app.database.users import Users
from app.services.database_access import datasets as datasets_db

import_models()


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
