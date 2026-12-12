"""Shared runtime locations and model references without image-library imports."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCALIGNER_MODEL_NAME = "fastvit_sa24_h_e_bifpn_256_fp32.onnx"


@dataclass(frozen=True)
class RestorePaths:
    repo_root: Path
    base_dir: Path
    workspace_dir: Path
    repos_dir: Path
    models_dir: Path
    weights_dir: Path
    input_dir: Path
    output_dir: Path
    venv_dir: Path
    venv_python: Path
    extract_venv_dir: Path
    extract_venv_python: Path
    codeformer_dir: Path
    gfpgan_dir: Path
    realesrgan_dir: Path
    ddcolor_dir: Path
    docaligner_cache: Path


def default_workspace_dir(
    home: Path | None = None,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    slug = "opl-photo-restore"
    resolved_home = (home or Path.home()).expanduser()
    resolved_env = os.environ if env is None else env
    resolved_platform = sys.platform if platform is None else platform

    opl_data_home = resolved_env.get("OPL_DATA_HOME", "").strip()
    if opl_data_home:
        return Path(opl_data_home).expanduser() / slug
    opl_home = resolved_env.get("OPL_HOME", "").strip()
    if opl_home:
        return Path(opl_home).expanduser() / "data" / slug

    if resolved_platform == "darwin":
        return resolved_home / "Library" / "Application Support" / "OPL" / "data" / slug
    if resolved_platform.startswith("win"):
        appdata = resolved_env.get("APPDATA", "").strip()
        base = Path(appdata).expanduser() if appdata else (resolved_home / "AppData" / "Roaming")
        return base / "OPL" / "data" / slug
    xdg_data_home = resolved_env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data_home).expanduser() if xdg_data_home else (resolved_home / ".local" / "share")
    return base / "opl" / slug


def legacy_workspace_dir(
    home: Path | None = None,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> Path:
    legacy_name = "agent-old-photo-workflow"
    resolved_home = (home or Path.home()).expanduser()
    resolved_env = os.environ if env is None else env
    resolved_platform = sys.platform if platform is None else platform

    if resolved_platform == "darwin":
        return resolved_home / "Library" / "Application Support" / legacy_name
    if resolved_platform.startswith("win"):
        appdata = resolved_env.get("APPDATA", "").strip()
        base = Path(appdata).expanduser() if appdata else (resolved_home / "AppData" / "Roaming")
        return base / legacy_name
    xdg_data_home = resolved_env.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg_data_home).expanduser() if xdg_data_home else (resolved_home / ".local" / "share")
    return base / legacy_name


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_durably(target_path: Path, payload: dict[str, object]) -> None:
    import json
    import uuid

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".{target_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    raw = (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, target_path)
    try:
        dir_fd = os.open(str(target_path.parent), os.O_RDONLY)
    except OSError:
        dir_fd = -1
    if dir_fd >= 0:
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)


def _merge_legacy_tree(source: Path, destination: Path) -> tuple[int, int, list[str]]:
    import shutil

    destination.mkdir(parents=True, exist_ok=True)
    moved_entries = 0
    moved_bytes = 0
    conflicts: list[str] = []

    for child in list(source.iterdir()):
        if child.name == ".DS_Store":
            try:
                child.unlink()
            except OSError:
                pass
            continue
        target = destination / child.name
        if not target.exists() and not target.is_symlink():
            if child.is_dir() and not child.is_symlink():
                sub_entries = 1
                sub_bytes = 0
                for item in child.rglob("*"):
                    sub_entries += 1
                    if item.is_file() and not item.is_symlink():
                        try:
                            sub_bytes += item.stat().st_size
                        except OSError:
                            pass
            else:
                sub_entries = 1
                sub_bytes = child.lstat().st_size if (child.is_file() and not child.is_symlink()) else 0
            shutil.move(str(child), str(target))
            moved_entries += sub_entries
            moved_bytes += sub_bytes
        elif child.is_dir() and not child.is_symlink() and target.is_dir() and not target.is_symlink():
            sub_e, sub_b, sub_c = _merge_legacy_tree(child, target)
            moved_entries += sub_e
            moved_bytes += sub_b
            conflicts.extend(sub_c)
            try:
                remaining = [p for p in child.iterdir() if p.name != ".DS_Store"]
                if not remaining:
                    for ds in list(child.glob(".DS_Store")):
                        ds.unlink(missing_ok=True)
                    child.rmdir()
                    moved_entries += 1
            except OSError:
                pass
        elif child.is_file() and not child.is_symlink() and target.is_file() and not target.is_symlink():
            if _file_sha256(child) == _file_sha256(target):
                size = child.stat().st_size
                child.unlink()
                moved_entries += 1
                moved_bytes += size
            else:
                conflicts.append(str(child))
        else:
            conflicts.append(str(child))
    return moved_entries, moved_bytes, conflicts


def adopt_legacy_workspace_dir(
    home: Path | None = None,
    env: dict[str, str] | None = None,
    platform: str | None = None,
) -> dict[str, object] | None:
    import contextlib
    import datetime
    import json
    import shutil

    try:
        import fcntl
    except ImportError:
        fcntl = None  # type: ignore[assignment]

    destination = default_workspace_dir(home=home, env=env, platform=platform)
    receipt_path = destination / "migration-receipt.json"
    conflict_path = destination / "migration-conflict.json"
    legacy = legacy_workspace_dir(home=home, env=env, platform=platform)

    def _legacy_active() -> bool:
        return legacy.exists() and not legacy.is_symlink() and legacy.is_dir()

    if not _legacy_active() and receipt_path.is_file():
        try:
            return json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass

    if not _legacy_active():
        return None
    if legacy.resolve() == destination.resolve():
        return None

    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / ".opl-photo-restore.migration.lock"

    @contextlib.contextmanager
    def _migration_lock():
        with lock_path.open("a+", encoding="utf-8") as lock_file:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    with _migration_lock():
        if not _legacy_active() and receipt_path.is_file():
            try:
                return json.loads(receipt_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
        if not _legacy_active():
            return None

        conflicts: list[str] = []
        if not destination.exists():
            migrated_entries = 0
            migrated_bytes = 0
            for item in legacy.rglob("*"):
                migrated_entries += 1
                if item.is_file() and not item.is_symlink():
                    try:
                        migrated_bytes += item.stat().st_size
                    except OSError:
                        pass
            shutil.move(str(legacy), str(destination))
        else:
            migrated_entries, migrated_bytes, conflicts = _merge_legacy_tree(legacy, destination)
            try:
                remaining = [p for p in legacy.iterdir() if p.name != ".DS_Store"]
                if not remaining:
                    for ds in list(legacy.glob(".DS_Store")):
                        ds.unlink(missing_ok=True)
                    legacy.rmdir()
            except OSError:
                pass

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        if conflicts or _legacy_active():
            _write_json_durably(
                conflict_path,
                {
                    "schema_version": 1,
                    "slug": "opl-photo-restore",
                    "kind": "data",
                    "status": "partial_conflict",
                    "source_paths": [str(legacy)],
                    "destination_path": str(destination),
                    "migrated_entries": migrated_entries,
                    "migrated_bytes": migrated_bytes,
                    "conflict_paths": conflicts,
                    "recorded_at": now_iso,
                },
            )
            return None

        conflict_path.unlink(missing_ok=True)
        receipt: dict[str, object] = {
            "schema_version": 1,
            "slug": "opl-photo-restore",
            "kind": "data",
            "source_paths": [str(legacy)],
            "destination_path": str(destination),
            "migrated_entries": migrated_entries,
            "migrated_bytes": migrated_bytes,
            "compatibility_symlink_created": False,
            "adopted_at": now_iso,
        }
        _write_json_durably(receipt_path, receipt)
        return receipt


def resolve_workspace_dir(repo_root: Path = REPO_ROOT, workspace_root: Path | None = None) -> Path:
    if workspace_root is not None:
        candidate = Path(workspace_root).expanduser()
    else:
        configured_env = os.environ.get("OPL_PHOTO_RESTORE_HOME") or os.environ.get("OLD_PHOTO_HOME")
        if configured_env:
            candidate = Path(configured_env).expanduser()
        else:
            adopt_legacy_workspace_dir()
            candidate = default_workspace_dir()

    if not candidate.is_absolute():
        candidate = Path(repo_root) / candidate
    return candidate.resolve()


def build_paths(repo_root: Path = REPO_ROOT, workspace_root: Path | None = None) -> RestorePaths:
    repo_root = Path(repo_root).resolve()
    workspace_dir = resolve_workspace_dir(repo_root, workspace_root)
    repos_dir = workspace_dir / "repos"
    models_dir = workspace_dir / "models"
    return RestorePaths(
        repo_root=repo_root,
        base_dir=repo_root,
        workspace_dir=workspace_dir,
        repos_dir=repos_dir,
        models_dir=models_dir,
        weights_dir=workspace_dir / "weights",
        input_dir=workspace_dir / "input",
        output_dir=workspace_dir / "output",
        venv_dir=repo_root / ".venv",
        venv_python=repo_root / ".venv" / "bin" / "python",
        extract_venv_dir=repo_root / ".venv-extract",
        extract_venv_python=repo_root / ".venv-extract" / "bin" / "python",
        codeformer_dir=repos_dir / "CodeFormer",
        gfpgan_dir=repos_dir / "GFPGAN",
        realesrgan_dir=repos_dir / "Real-ESRGAN",
        ddcolor_dir=repos_dir / "DDColor",
        docaligner_cache=models_dir / "docaligner" / DOCALIGNER_MODEL_NAME,
    )



def build_weight_downloads(paths: RestorePaths) -> list[tuple[str, Path]]:
    return [
        (
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
            paths.codeformer_dir / "weights" / "CodeFormer" / "codeformer.pth",
        ),
        (
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/detection_Resnet50_Final.pth",
            paths.codeformer_dir / "weights" / "facelib" / "detection_Resnet50_Final.pth",
        ),
        (
            "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/parsing_parsenet.pth",
            paths.codeformer_dir / "weights" / "facelib" / "parsing_parsenet.pth",
        ),
    ]


def canonical_ddcolor_repo_id(model_name: str) -> str:
    return model_name if "/" in model_name else f"piddnad/{model_name}"


def build_ddcolor_model_dir(repo_root: Path, model_name: str) -> Path:
    return repo_root / "models" / "ddcolor" / canonical_ddcolor_repo_id(model_name).split("/")[-1]
