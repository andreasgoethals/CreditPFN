"""Checkout ownership and external cache routing adapted from the project template."""

import hashlib
import os
import stat
import subprocess
import time
from pathlib import Path

from src.utils.paths import REPO_ROOT, on_vsc


def _relative_parts(name: str) -> tuple[str, ...]:
    parts = tuple(name.split("/"))
    if (
        any(p in {"", ".", ".."} or p.endswith((" ", ".")) for p in parts)
        or "\\" in name
        or ":" in name
    ):
        raise ValueError("Use a relative identifier with / separators and no traversal.")
    return parts


def _contained(root: Path, *parts: str) -> Path:
    for part in parts:
        _relative_parts(part)
    folder = root.joinpath(*parts)
    if folder.resolve() != root.resolve().joinpath(*parts):
        raise ValueError("Path escapes its location through a link.")
    return folder


def reject_links(path: Path) -> None:
    for item in (path, *path.parents):
        if os.path.lexists(item) and (
            item.is_symlink()
            or getattr(item.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError(f"Refusing linked path: {item}")


def checked_child(root: Path, *parts: str) -> Path:
    child = _contained(root, *parts)
    reject_links(child)
    return child


def _owner(folder: Path) -> Path | None:
    marker = checked_child(folder, ".project-root")
    if not marker.exists():
        return None
    if not marker.is_file() or marker.stat().st_nlink != 1:
        raise ValueError("Unsafe work directory ownership marker.")
    # An exclusive creator can be between open('x') and close.
    for _ in range(25):
        raw = marker.read_text(encoding="utf-8").strip()
        if raw:
            owner = Path(raw)
            if owner.is_absolute() and ".." not in owner.parts and len(raw.splitlines()) == 1:
                return owner
            break
        time.sleep(0.01)
    raise ValueError("Invalid checkout owner.")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8", timeout=10
    )
    return result.stdout.strip() if not result.returncode else ""


def _same_origin(main: Path, repo: Path) -> bool:
    if not (main / ".git").is_dir() or not (repo / ".git").is_dir():
        return False
    args = ("config", "--local", "--no-includes", "--get", "remote.origin.url")
    origin = _git(main, *args)
    return bool(origin) and origin == _git(repo, *args)


def _checkout_location(base: Path) -> tuple[Path, Path | None]:
    """Mirror project-uv's key for build checkouts, clones and linked Git worktrees."""
    default = base / REPO_ROOT.name
    main = None
    if (REPO_ROOT / ".git").is_file():
        common = Path(_git(REPO_ROOT, "rev-parse", "--path-format=absolute", "--git-common-dir"))
        if not common.is_absolute() or common.name != ".git" or not common.is_dir():
            raise ValueError("Cannot verify the main checkout.")
        reject_links(common)
        main = common.parent
    if REPO_ROOT.is_relative_to(base):
        parts = REPO_ROOT.relative_to(base).parts
        if len(parts) < 2 or parts[0].startswith("_"):
            raise ValueError("Missing or reserved parent project.")
        parent = base / parts[0]
    elif main is not None:
        parent = base / main.name
    else:
        parent = base / "CreditPFN"
        primary = _owner(parent)
        if not primary or primary == REPO_ROOT or not _same_origin(primary, REPO_ROOT):
            return default, None
    registered = _owner(parent)
    if (
        not registered
        or not registered.is_dir()
        or registered == REPO_ROOT
        or (main is not None and registered != main)
        or parent.name.startswith("_")
    ):
        raise ValueError("Register the main checkout before using a secondary checkout.")
    reject_links(registered)
    if default != parent and _owner(default) == REPO_ROOT:
        raise ValueError("Review the existing top-level checkout environment before rebuilding.")
    key = hashlib.sha256(os.path.normcase(str(REPO_ROOT)).encode()).hexdigest()[:12]
    return checked_child(parent, "checkouts", key), parent


def _ancestors(path: Path):
    for ancestor in path.parents:
        yield ancestor
        if ancestor == Path.home():
            break


def work_dir(*, claim: bool = False) -> Path:
    """A local checkout owns one disjoint tree. Share the project-uv marker protocol."""
    if on_vsc():
        raise ValueError("Use VSC scratch and the PROJECT SIF on VSC.")
    base = Path.home() / "Project Work"
    default, parent = _checkout_location(base)
    root = Path(os.environ.get("PROJECT_WORK_DIR", default)).expanduser()
    if parent is not None and root != default:
        raise ValueError("A secondary checkout requires its own registered work directory.")
    if root != default and _owner(default) == REPO_ROOT:
        raise ValueError("This checkout already has a registered work directory.")
    if (
        not root.is_absolute()
        or ".." in root.parts
        or root.is_relative_to(REPO_ROOT)
        or REPO_ROOT.is_relative_to(root)
        or root == base
        or any(p.casefold() == "_shared" for p in root.parts)
    ):
        raise ValueError("Choose an absolute, separate project work directory.")
    marker = checked_child(root, ".project-root")
    if any(os.path.lexists(p / ".git") for p in (root, *root.parents)):
        raise ValueError("Do not nest work inside a repository.")
    if any(p != parent and os.path.lexists(p / ".project-root") for p in _ancestors(root)):
        raise ValueError("Do not nest work inside another project.")
    # Check the marker after listing in case a simultaneous claim created the first entry.
    if root.exists() and any(root.iterdir()) and not marker.exists():
        raise ValueError("Refusing to claim nonempty unmanaged work directory.")
    if claim and not marker.exists():
        root.mkdir(parents=True, exist_ok=True)
        reject_links(root)
        try:
            with marker.open("x", encoding="utf-8") as handle:
                handle.write(str(REPO_ROOT) + "\n")
        except FileExistsError:
            pass  # Another invocation won the exclusive create. Verify its claim below.
    if (claim or marker.exists()) and _owner(root) != REPO_ROOT:
        raise ValueError("Work directory belongs to another checkout.")
    return root


def uv_cache_dir(work: Path) -> Path:
    """One external package cache can serve unrelated, independently locked environments."""
    default = Path.home() / "Project Work" / "_Shared" / "Package Cache" / "uv"
    cache = default
    if not cache.is_absolute() or ".." in cache.parts:
        raise ValueError("UV_CACHE_DIR must be an absolute path without traversal.")
    reject_links(cache)
    if any(cache.is_relative_to(p) or p.is_relative_to(cache) for p in (work, REPO_ROOT)):
        raise ValueError("UV_CACHE_DIR must be separate from the checkout and project work.")
    if any(
        (p / ".git").exists() or (p / ".project-root").exists() for p in (cache, *_ancestors(cache))
    ):
        raise ValueError("Keep UV_CACHE_DIR outside repositories and project work folders.")
    return cache
