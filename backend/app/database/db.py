"""Async SQLite database layer powered by aiosqlite."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncGenerator, Mapping, Optional, Sequence, Union

import aiosqlite

from app.config import DATABASE_PATH, REFERENCE_POSES_DIR, ensure_directories

JsonSerializable = Union[str, Sequence[Any], Mapping[str, Any]]


@asynccontextmanager
async def _get_connection(
    db: Optional[aiosqlite.Connection] = None,
    db_path: Optional[Path] = None,
) -> AsyncGenerator[aiosqlite.Connection, None]:
    """Yield an existing aiosqlite connection or open a temporary configured connection."""
    if db is not None:
        db.row_factory = aiosqlite.Row
        yield db
        return

    target_path = Path(db_path) if db_path is not None else DATABASE_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await aiosqlite.connect(str(target_path))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        await conn.close()


async def get_db() -> AsyncGenerator[aiosqlite.Connection, None]:
    """FastAPI dependency yielding an async SQLite connection."""
    ensure_directories()
    conn = await aiosqlite.connect(str(DATABASE_PATH))
    conn.row_factory = aiosqlite.Row
    await conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        await conn.close()


def _serialize_json(value: JsonSerializable) -> str:
    """Serialize Python objects to JSON string while passing through existing JSON strings."""
    if isinstance(value, str):
        return value
    return json.dumps(value)


def _deserialize_json(raw: Optional[str], default: Any) -> Any:
    """Safely parse a JSON column into Python objects."""
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return default


def _row_to_evaluation(row: aiosqlite.Row) -> dict[str, Any]:
    """Convert an evaluations SQLite row into a clean dictionary."""
    data = dict(row)
    result: dict[str, Any] = {
        "id": data["id"],
        "image_path": data["image_path"],
        "landmarks": _deserialize_json(data.get("landmarks_json"), []),
        "pose_score": float(data["pose_score"]),
        "suggestions": _deserialize_json(data.get("suggestions_json"), []),
        "recommended_pose_id": data.get("recommended_pose_id"),
        "outline_image_path": data.get("outline_image_path"),
        "created_at": data["created_at"],
    }
    if "recommended_pose_name" in data:
        result["recommended_pose_name"] = data["recommended_pose_name"]
    if "recommended_pose_category" in data:
        result["recommended_pose_category"] = data["recommended_pose_category"]
    if "recommended_pose_description" in data:
        result["recommended_pose_description"] = data["recommended_pose_description"]
    return result


def _row_to_reference_pose(row: aiosqlite.Row) -> dict[str, Any]:
    """Convert a reference_poses SQLite row into a clean dictionary."""
    data = dict(row)
    return {
        "id": data["id"],
        "name": data["name"],
        "category": data["category"],
        "keypoints": _deserialize_json(data.get("keypoints_json"), []),
        "description": data.get("description", ""),
        "image_path": data.get("image_path", ""),
    }


async def init_db(
    db_path: Optional[Path] = None,
    reference_poses_dir: Optional[Path] = None,
) -> None:
    """Initialize SQLite tables, indexes, and seed reference poses."""
    ensure_directories()
    async with _get_connection(db_path=db_path) as conn:
        await conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS reference_poses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                keypoints_json TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                image_path TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                landmarks_json TEXT NOT NULL,
                pose_score REAL NOT NULL,
                suggestions_json TEXT NOT NULL,
                recommended_pose_id INTEGER,
                outline_image_path TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                FOREIGN KEY (recommended_pose_id) REFERENCES reference_poses(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_evaluations_created_at
                ON evaluations(created_at DESC, id DESC);

            CREATE INDEX IF NOT EXISTS idx_reference_poses_category
                ON reference_poses(category);
            """
        )
        await conn.commit()
        await seed_reference_poses(
            db=conn,
            reference_poses_dir=reference_poses_dir or REFERENCE_POSES_DIR,
        )


async def seed_reference_poses(
    db: Optional[aiosqlite.Connection] = None,
    reference_poses_dir: Optional[Path] = None,
) -> int:
    """Load reference pose JSON files from disk and upsert them into SQLite."""
    poses_dir = Path(reference_poses_dir) if reference_poses_dir else REFERENCE_POSES_DIR
    if not poses_dir.exists():
        return 0

    pose_entries: list[dict[str, Any]] = []
    for json_file in sorted(poses_dir.glob("*.json")):
        try:
            with json_file.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            continue

        if isinstance(payload, list):
            pose_entries.extend(item for item in payload if isinstance(item, dict))
        elif isinstance(payload, dict):
            if "poses" in payload and isinstance(payload["poses"], list):
                pose_entries.extend(
                    item for item in payload["poses"] if isinstance(item, dict)
                )
            else:
                pose_entries.append(payload)

    if not pose_entries:
        return 0

    inserted_or_updated = 0
    async with _get_connection(db=db) as conn:
        for entry in pose_entries:
            name = entry.get("name")
            category = entry.get("category", "general")
            keypoints = entry.get("keypoints") or entry.get("landmarks") or []
            if not name or not keypoints:
                continue

            keypoints_json = _serialize_json(keypoints)
            description = str(entry.get("description", ""))
            image_path = str(entry.get("image_path", ""))
            pose_id = entry.get("id")

            if isinstance(pose_id, int):
                await conn.execute(
                    """
                    INSERT INTO reference_poses (id, name, category, keypoints_json, description, image_path)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        category = excluded.category,
                        keypoints_json = excluded.keypoints_json,
                        description = excluded.description,
                        image_path = excluded.image_path
                    """,
                    (pose_id, name, category, keypoints_json, description, image_path),
                )
            else:
                await conn.execute(
                    """
                    INSERT INTO reference_poses (name, category, keypoints_json, description, image_path)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(name) DO UPDATE SET
                        category = excluded.category,
                        keypoints_json = excluded.keypoints_json,
                        description = excluded.description,
                        image_path = excluded.image_path
                    """,
                    (name, category, keypoints_json, description, image_path),
                )
            inserted_or_updated += 1

        await conn.commit()
    return inserted_or_updated


async def save_evaluation(
    image_path: str,
    landmarks_json: JsonSerializable,
    pose_score: float,
    suggestions_json: JsonSerializable,
    recommended_pose_id: Optional[int] = None,
    outline_image_path: Optional[str] = None,
    created_at: Optional[str] = None,
    db: Optional[aiosqlite.Connection] = None,
) -> int:
    """Insert a pose evaluation record and return its newly created row ID."""
    serialized_landmarks = _serialize_json(landmarks_json)
    serialized_suggestions = _serialize_json(suggestions_json)

    async with _get_connection(db=db) as conn:
        if recommended_pose_id is not None:
            cursor = await conn.execute(
                "SELECT id FROM reference_poses WHERE id = ?",
                (recommended_pose_id,),
            )
            exists = await cursor.fetchone()
            await cursor.close()
            if exists is None:
                recommended_pose_id = None

        if created_at is not None:
            cursor = await conn.execute(
                """
                INSERT INTO evaluations (
                    image_path,
                    landmarks_json,
                    pose_score,
                    suggestions_json,
                    recommended_pose_id,
                    outline_image_path,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_path,
                    serialized_landmarks,
                    float(pose_score),
                    serialized_suggestions,
                    recommended_pose_id,
                    outline_image_path,
                    created_at,
                ),
            )
        else:
            cursor = await conn.execute(
                """
                INSERT INTO evaluations (
                    image_path,
                    landmarks_json,
                    pose_score,
                    suggestions_json,
                    recommended_pose_id,
                    outline_image_path
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    image_path,
                    serialized_landmarks,
                    float(pose_score),
                    serialized_suggestions,
                    recommended_pose_id,
                    outline_image_path,
                ),
            )
        evaluation_id = int(cursor.lastrowid)
        await cursor.close()
        await conn.commit()
        return evaluation_id


async def get_evaluations(
    limit: int = 50,
    offset: int = 0,
    db: Optional[aiosqlite.Connection] = None,
) -> list[dict[str, Any]]:
    """Retrieve paginated pose evaluations ordered from newest to oldest."""
    async with _get_connection(db=db) as conn:
        cursor = await conn.execute(
            """
            SELECT
                e.id,
                e.image_path,
                e.landmarks_json,
                e.pose_score,
                e.suggestions_json,
                e.recommended_pose_id,
                e.outline_image_path,
                e.created_at,
                r.name AS recommended_pose_name,
                r.category AS recommended_pose_category,
                r.description AS recommended_pose_description
            FROM evaluations e
            LEFT JOIN reference_poses r ON e.recommended_pose_id = r.id
            ORDER BY e.created_at DESC, e.id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [_row_to_evaluation(row) for row in rows]


async def get_evaluation_by_id(
    evaluation_id: int,
    db: Optional[aiosqlite.Connection] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single pose evaluation record by ID."""
    async with _get_connection(db=db) as conn:
        cursor = await conn.execute(
            """
            SELECT
                e.id,
                e.image_path,
                e.landmarks_json,
                e.pose_score,
                e.suggestions_json,
                e.recommended_pose_id,
                e.outline_image_path,
                e.created_at,
                r.name AS recommended_pose_name,
                r.category AS recommended_pose_category,
                r.description AS recommended_pose_description
            FROM evaluations e
            LEFT JOIN reference_poses r ON e.recommended_pose_id = r.id
            WHERE e.id = ?
            """,
            (evaluation_id,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            return None
        return _row_to_evaluation(row)


async def delete_evaluation(
    evaluation_id: int,
    db: Optional[aiosqlite.Connection] = None,
) -> bool:
    """Delete an evaluation record by ID, returning True if a row was deleted."""
    async with _get_connection(db=db) as conn:
        cursor = await conn.execute(
            "DELETE FROM evaluations WHERE id = ?",
            (evaluation_id,),
        )
        deleted = cursor.rowcount > 0
        await cursor.close()
        await conn.commit()
        return deleted


async def get_reference_poses(
    db: Optional[aiosqlite.Connection] = None,
) -> list[dict[str, Any]]:
    """Fetch all reference poses ordered by category and ID."""
    async with _get_connection(db=db) as conn:
        cursor = await conn.execute(
            """
            SELECT id, name, category, keypoints_json, description, image_path
            FROM reference_poses
            ORDER BY category ASC, id ASC
            """
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [_row_to_reference_pose(row) for row in rows]


async def get_reference_poses_by_category(
    category: str,
    db: Optional[aiosqlite.Connection] = None,
) -> list[dict[str, Any]]:
    """Fetch reference poses belonging to a specific category (case-insensitive)."""
    normalized = category.strip().lower()
    if normalized == "all":
        return await get_reference_poses(db=db)

    async with _get_connection(db=db) as conn:
        cursor = await conn.execute(
            """
            SELECT id, name, category, keypoints_json, description, image_path
            FROM reference_poses
            WHERE LOWER(category) = ?
            ORDER BY id ASC
            """,
            (normalized,),
        )
        rows = await cursor.fetchall()
        await cursor.close()
        return [_row_to_reference_pose(row) for row in rows]


async def get_reference_pose_by_id(
    pose_id: int,
    db: Optional[aiosqlite.Connection] = None,
) -> Optional[dict[str, Any]]:
    """Fetch a single reference pose by ID."""
    async with _get_connection(db=db) as conn:
        cursor = await conn.execute(
            """
            SELECT id, name, category, keypoints_json, description, image_path
            FROM reference_poses
            WHERE id = ?
            """,
            (pose_id,),
        )
        row = await cursor.fetchone()
        await cursor.close()
        if row is None:
            return None
        return _row_to_reference_pose(row)
