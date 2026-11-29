#!/usr/bin/env python3
"""Relocate local acoustic-data paths after moving the project to another PC.

The script can update both:

* ``config/data_config.json`` -> ``DATA_SOURCES.*.file/files``
* PostgreSQL ``datasetFileCatalog.filePath``

It is dry-run by default.  Pass ``--apply`` to write changes.  Before an
applied change, the original values are saved as a timestamped JSON backup.
Files are matched below ``--data-root`` by their file name, so changing drive
letters or parent directories does not require machine-specific code edits.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Iterable


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "data_config.json"
SCOPES = ("config", "postgres", "all")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Relocate DATA_SOURCES and datasetFileCatalog paths to a new data root."
    )
    parser.add_argument(
        "--data-root",
        required=True,
        type=Path,
        help="Directory containing the data files on this computer.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"Path to data_config.json (default: {DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--scope",
        choices=SCOPES,
        default="all",
        help="Update JSON config paths, PostgreSQL paths, or both (default: all).",
    )
    parser.add_argument(
        "--old-root",
        type=Path,
        help="Optional old data root. Preserves each path relative to this directory before filename matching.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write changes. Without this option the script only previews them.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Rewrite unresolved paths under data-root instead of treating them as errors.",
    )
    return parser.parse_args(argv)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration root must be an object: {path}")
    return value


def portable_basename(value: str) -> str:
    """Return a basename for Windows or POSIX paths on either operating system."""
    text = str(value).strip().replace("/", "\\")
    return PureWindowsPath(text).name


def normalized_parts(value: str | os.PathLike[str]) -> tuple[str, ...]:
    text = str(value).replace("\\", "/").strip("/")
    return tuple(part.casefold() for part in text.split("/") if part not in ("", "."))


def build_file_index(root: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = defaultdict(list)
    for path in root.rglob("*"):
        if path.is_file():
            index[path.name.casefold()].append(path.resolve())
    return dict(index)


def suffix_score(candidate: Path, original: str) -> int:
    candidate_parts = normalized_parts(candidate)
    original_parts = normalized_parts(original)
    score = 0
    for left, right in zip(reversed(candidate_parts), reversed(original_parts)):
        if left != right:
            break
        score += 1
    return score


def relative_to_old_root(original: str, old_root: Path | None) -> Path | None:
    if old_root is None:
        return None
    original_parts = tuple(
        part for part in str(original).replace("\\", "/").strip("/").split("/")
        if part not in ("", ".")
    )
    root_parts = tuple(
        part for part in str(old_root).replace("\\", "/").strip("/").split("/")
        if part not in ("", ".")
    )
    if len(original_parts) < len(root_parts) or tuple(
        part.casefold() for part in original_parts[: len(root_parts)]
    ) != tuple(part.casefold() for part in root_parts):
        return None
    remaining = original_parts[len(root_parts) :]
    return Path(*remaining) if remaining else Path()


def resolve_new_path(
    original: str,
    *,
    data_root: Path,
    old_root: Path | None,
    index: dict[str, list[Path]],
    allow_missing: bool,
) -> tuple[Path | None, str | None]:
    relative = relative_to_old_root(original, old_root)
    if relative is not None:
        exact = (data_root / relative).resolve()
        if exact.is_file() or allow_missing:
            return exact, None if exact.is_file() else "target does not exist"

    name = portable_basename(original)
    if not name:
        return None, "path has no file name"
    candidates = index.get(name.casefold(), [])
    if len(candidates) == 1:
        return candidates[0], None
    if len(candidates) > 1:
        ranked = sorted(
            ((suffix_score(candidate, original), candidate) for candidate in candidates),
            key=lambda item: (-item[0], str(item[1]).casefold()),
        )
        if len(ranked) == 1 or ranked[0][0] > ranked[1][0]:
            return ranked[0][1], None
        return None, f"ambiguous file name ({len(candidates)} matches)"

    fallback = (data_root / name).resolve()
    if allow_missing:
        return fallback, "target does not exist"
    return None, "file not found below data-root"


def iter_config_paths(config: dict[str, Any]) -> Iterable[tuple[str, Any, str | int, str]]:
    sources = config.get("DATA_SOURCES")
    if not isinstance(sources, dict):
        raise ValueError("data_config.json does not contain a DATA_SOURCES object")
    for source_name, source in sources.items():
        if not isinstance(source, dict):
            continue
        file_value = source.get("file")
        if isinstance(file_value, str) and file_value.strip():
            yield f"DATA_SOURCES.{source_name}.file", source, "file", file_value
        files = source.get("files")
        if isinstance(files, dict):
            for timestamp, value in files.items():
                if isinstance(value, str) and value.strip():
                    yield f"DATA_SOURCES.{source_name}.files[{timestamp}]", files, timestamp, value


def backup_path(config_path: Path, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = config_path.parent / "path_backups"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{label}_{stamp}.json"


def print_change(label: str, old: str, new: Path, warning: str | None = None) -> None:
    suffix = f"  [WARNING: {warning}]" if warning else ""
    print(f"[{label}]\n  - {old}\n  + {new}{suffix}")


def relocate_config(
    config: dict[str, Any],
    config_path: Path,
    *,
    data_root: Path,
    old_root: Path | None,
    index: dict[str, list[Path]],
    allow_missing: bool,
    apply: bool,
) -> tuple[int, int]:
    changes: list[tuple[str, Any, str | int, str, Path, str | None]] = []
    unresolved = 0
    for label, container, key, old in iter_config_paths(config):
        new, warning = resolve_new_path(
            old,
            data_root=data_root,
            old_root=old_root,
            index=index,
            allow_missing=allow_missing,
        )
        if new is None:
            unresolved += 1
            print(f"[UNRESOLVED {label}] {old} ({warning})", file=sys.stderr)
            continue
        if os.path.normcase(os.path.abspath(old)) == os.path.normcase(str(new)):
            continue
        print_change(label, old, new, warning)
        changes.append((label, container, key, old, new, warning))

    if apply and changes:
        backup = backup_path(config_path, "data_config")
        shutil.copy2(config_path, backup)
        for _label, container, key, _old, new, _warning in changes:
            container[key] = str(new)
        temporary = config_path.with_suffix(config_path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temporary, config_path)
        print(f"Config backup: {backup}")
    return len(changes), unresolved


def postgres_options(config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    service = ((config.get("DATA_SERVICES") or {}).get("api1") or {})
    if not isinstance(service, dict):
        raise ValueError("data_config.json does not contain DATA_SERVICES.api1")
    table = str(service.get("table") or "datasetFileCatalog").strip()
    if table != "datasetFileCatalog":
        raise ValueError("Only the datasetFileCatalog table is supported")
    options = {
        "host": str(service.get("host") or "127.0.0.1"),
        "port": int(service.get("port") or 5432),
        "dbname": str(service.get("dbname") or "postgres"),
        "user": str(service.get("user") or "postgres"),
        "password": os.environ.get("PGPASSWORD", str(service.get("password") or "")),
        "connect_timeout": int(service.get("connect_timeout") or 10),
    }
    return options, table


def relocate_postgres(
    config: dict[str, Any],
    config_path: Path,
    *,
    data_root: Path,
    old_root: Path | None,
    index: dict[str, list[Path]],
    allow_missing: bool,
    apply: bool,
) -> tuple[int, int]:
    try:
        import psycopg2
    except ImportError as exc:
        raise RuntimeError("PostgreSQL scope requires psycopg2 (install requirements.txt)") from exc

    options, table = postgres_options(config)
    connection = psycopg2.connect(**options)
    connection.autocommit = False
    try:
        with connection.cursor() as cursor:
            cursor.execute(f'SELECT "id", "fileName", "filePath" FROM "{table}" ORDER BY "id"')
            rows = cursor.fetchall()

        changes: list[dict[str, Any]] = []
        unresolved = 0
        for row_id, file_name, old_path in rows:
            old = str(old_path or "").strip()
            if not old:
                unresolved += 1
                print(f"[UNRESOLVED PostgreSQL id={row_id}] empty filePath", file=sys.stderr)
                continue
            lookup_value = old
            if file_name and portable_basename(old).casefold() != str(file_name).casefold():
                lookup_value = str(Path(old) / str(file_name))
            new, warning = resolve_new_path(
                lookup_value,
                data_root=data_root,
                old_root=old_root,
                index=index,
                allow_missing=allow_missing,
            )
            if new is None:
                unresolved += 1
                print(f"[UNRESOLVED PostgreSQL id={row_id}] {old} ({warning})", file=sys.stderr)
                continue
            if os.path.normcase(os.path.abspath(old)) == os.path.normcase(str(new)):
                continue
            print_change(f"PostgreSQL id={row_id}", old, new, warning)
            changes.append({"id": row_id, "old": old, "new": str(new)})

        if apply and changes:
            backup = backup_path(config_path, "datasetFileCatalog")
            backup.write_text(json.dumps(changes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            with connection.cursor() as cursor:
                cursor.executemany(
                    f'UPDATE "{table}" SET "filePath" = %s WHERE "id" = %s',
                    [(item["new"], item["id"]) for item in changes],
                )
            connection.commit()
            print(f"PostgreSQL backup: {backup}")
        else:
            connection.rollback()
        return len(changes), unresolved
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config_path = args.config.expanduser().resolve()
    data_root = args.data_root.expanduser().resolve()
    old_root = args.old_root.expanduser().resolve() if args.old_root else None
    if not config_path.is_file():
        print(f"Configuration file not found: {config_path}", file=sys.stderr)
        return 2
    if not data_root.is_dir():
        print(f"Data root is not a directory: {data_root}", file=sys.stderr)
        return 2

    config = load_config(config_path)
    print(f"Mode: {'APPLY' if args.apply else 'DRY RUN'}")
    print(f"Data root: {data_root}")
    print("Indexing files...")
    index = build_file_index(data_root)
    print(f"Indexed {sum(len(paths) for paths in index.values())} files.")

    total_changes = 0
    total_unresolved = 0
    try:
        if args.scope in ("config", "all"):
            changed, unresolved = relocate_config(
                config,
                config_path,
                data_root=data_root,
                old_root=old_root,
                index=index,
                allow_missing=args.allow_missing,
                apply=args.apply,
            )
            total_changes += changed
            total_unresolved += unresolved
        if args.scope in ("postgres", "all"):
            changed, unresolved = relocate_postgres(
                config,
                config_path,
                data_root=data_root,
                old_root=old_root,
                index=index,
                allow_missing=args.allow_missing,
                apply=args.apply,
            )
            total_changes += changed
            total_unresolved += unresolved
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    action = "Applied" if args.apply else "Would update"
    print(f"{action} {total_changes} paths; unresolved: {total_unresolved}.")
    if not args.apply and total_changes:
        print("Run the same command with --apply after reviewing the preview.")
    return 3 if total_unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
