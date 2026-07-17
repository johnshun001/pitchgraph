"""Download and verify the official SoccerTrack v2 release.

The official Hugging Face repository is currently empty, so this command uses
the public Google Drive mirror linked by the project.  Annotations are fetched
by default; videos must be requested explicitly and are staged one match at a
time while preserving a configurable amount of free disk space.

Run from the repository parent directory::

    python -m pitchgraph.scripts.prepare_soccertrack_v2
    python -m pitchgraph.scripts.prepare_soccertrack_v2 --video-match 117092
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import gdown

DRIVE_URL = (
    "https://drive.google.com/drive/folders/"
    "1N2Qx2qkFgRtpbHitl2Vh6sLVYGgqkWwn?usp=sharing"
)
DEFAULT_ROOT = Path("data/soccertrack_v2")


@dataclass(frozen=True)
class RemoteFile:
    file_id: str
    path: str


def remote_manifest(url: str = DRIVE_URL) -> list[RemoteFile]:
    """List the public Drive release without downloading it."""
    rows = gdown.download_folder(
        url=url,
        output=str(DEFAULT_ROOT),
        quiet=True,
        use_cookies=False,
        skip_download=True,
    )
    return [RemoteFile(str(row.id), str(row.path)) for row in rows]


def _wanted(path: str, video_matches: set[str]) -> bool:
    if path.startswith("gsr/") or path.startswith("bas/"):
        return path.endswith(".json")
    if path.startswith("videos/") and video_matches:
        parts = Path(path).parts
        return len(parts) >= 3 and parts[1] in video_matches and path.endswith(".mp4")
    return False


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_release(
    root: Path = DEFAULT_ROOT,
    video_matches: set[str] | None = None,
    reserve_gb: float = 20.0,
    url: str = DRIVE_URL,
) -> dict:
    """Download requested files and write a content-hash manifest."""
    video_matches = video_matches or set()
    listing = remote_manifest(url)
    selected = [row for row in listing if _wanted(row.path, video_matches)]
    if not selected:
        raise RuntimeError("the official mirror returned no matching release files")

    root.mkdir(parents=True, exist_ok=True)
    downloaded = []
    failures = []
    for row in selected:
        destination = root / row.path
        try:
            if destination.exists() and destination.stat().st_size:
                status = "existing"
            else:
                free = shutil.disk_usage(root).free
                if free < reserve_gb * (1024**3):
                    raise RuntimeError(
                        f"disk reserve reached before {row.path}: "
                        f"{free / 1024**3:.1f} GiB free"
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                result = gdown.download(
                    id=row.file_id,
                    output=str(destination),
                    quiet=False,
                    use_cookies=False,
                    resume=True,
                )
                if not result or not destination.exists():
                    raise RuntimeError(f"failed to download {row.path}")
                status = "downloaded"
            downloaded.append(
                {
                    "path": row.path,
                    "drive_file_id": row.file_id,
                    "bytes": destination.stat().st_size,
                    "sha256": _sha256(destination),
                    "status": status,
                }
            )
        except Exception as exc:  # preserve a resumable partial manifest
            failures.append(
                {"path": row.path, "drive_file_id": row.file_id, "error": str(exc)}
            )

    match_ids = sorted(
        p.parent.name for p in (root / "gsr").glob("*/*.json")
    )
    match_ids = sorted(set(match_ids))
    manifest = {
        "schema": "pitchgraph.soccertrack_v2_release.v1",
        "status": "partial" if failures else "complete",
        "source": url,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "match_ids": match_ids,
        "files": downloaded,
        "failures": failures,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_local_manifest(root: Path = DEFAULT_ROOT) -> dict:
    """Recheck every recorded byte count and SHA-256 content hash."""
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    failures = list(manifest.get("failures", []))
    for row in manifest.get("files", []):
        path = root / row["path"]
        if not path.exists():
            failures.append({"path": row["path"], "reason": "missing"})
            continue
        if path.stat().st_size != row["bytes"]:
            failures.append({"path": row["path"], "reason": "byte_count"})
            continue
        if _sha256(path) != row["sha256"]:
            failures.append({"path": row["path"], "reason": "sha256"})
    return {
        "valid": not failures and manifest.get("status", "complete") == "complete",
        "checked_files": len(manifest.get("files", [])),
        "failures": failures,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--video-match", action="append", default=[])
    parser.add_argument("--reserve-gb", type=float, default=20.0)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)
    if args.verify_only:
        print(json.dumps(verify_local_manifest(args.root), indent=2))
        return
    manifest = download_release(
        root=args.root,
        video_matches=set(args.video_match),
        reserve_gb=args.reserve_gb,
    )
    total = sum(row["bytes"] for row in manifest["files"])
    print(
        f"{manifest['status']}: verified {len(manifest['files'])} files for "
        f"{len(manifest['match_ids'])} matches ({total / 1024**2:.1f} MiB)"
    )


if __name__ == "__main__":
    main()
