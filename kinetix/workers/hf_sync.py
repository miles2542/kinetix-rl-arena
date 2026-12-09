"""Stateless Hugging Face Hub CAS registry and artifact sync."""

from __future__ import annotations

import copy
import json
import random
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, runtime_checkable


class CASConflictError(RuntimeError):
    """Raised when an optimistic CAS commit fails due to a stale parent_commit."""


@dataclass(frozen=True)
class FileCommitOp:
    """Single file addition/update or deletion in an atomic Hub commit."""

    path_in_repo: str
    content: bytes | None = None
    delete: bool = False

    def __post_init__(self) -> None:
        if not self.delete and self.content is None:
            raise ValueError(f"Non-delete FileCommitOp for '{self.path_in_repo}' requires content bytes")


@runtime_checkable
class HubBackend(Protocol):
    """Abstract Hub storage backend supporting optimistic CAS commits."""

    def get_tip_sha(self, repo_id: str, repo_type: str = "model") -> str: ...

    def read_file_bytes(
        self,
        repo_id: str,
        path_in_repo: str,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> bytes | None: ...

    def commit_files(
        self,
        repo_id: str,
        operations: list[FileCommitOp],
        *,
        commit_message: str,
        parent_commit: str,
        repo_type: str = "model",
    ) -> str: ...

    def upload_folder(
        self,
        repo_id: str,
        folder_path: Path,
        path_in_repo: str,
        *,
        commit_message: str,
        repo_type: str = "model",
    ) -> str: ...

    def download_file(
        self,
        repo_id: str,
        path_in_repo: str,
        local_dir: Path,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> Path: ...


def _is_cas_conflict_http_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if status_code == 412:
        return True
    msg = str(exc).lower()
    return (
        "precondition failed" in msg
        or "parent_commit" in msg
        or ("412" in msg and "commit" in msg)
    )


def _is_not_found_http_error(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    return getattr(response, "status_code", None) == 404


class HfHubBackend:
    """Production HubBackend backed by huggingface_hub.HfApi."""

    def __init__(self, token: str | None = None) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi(token=token)

    def get_tip_sha(self, repo_id: str, repo_type: str = "model") -> str:
        info = self._api.repo_info(repo_id, repo_type=repo_type)
        if not info.sha:
            raise RuntimeError(f"Repository '{repo_id}' ({repo_type}) returned empty tip SHA")
        return str(info.sha)

    def read_file_bytes(
        self,
        repo_id: str,
        path_in_repo: str,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> bytes | None:
        from huggingface_hub.errors import (
            EntryNotFoundError,
            HfHubHTTPError,
            RemoteEntryNotFoundError,
        )

        with tempfile.TemporaryDirectory() as tmp:
            try:
                local_path = self._api.hf_hub_download(
                    repo_id=repo_id,
                    filename=path_in_repo,
                    revision=revision,
                    repo_type=repo_type,
                    local_dir=tmp,
                    force_download=True,
                )
            except (EntryNotFoundError, RemoteEntryNotFoundError):
                return None
            except HfHubHTTPError as exc:
                if _is_not_found_http_error(exc):
                    return None
                raise
            return Path(local_path).read_bytes()

    def commit_files(
        self,
        repo_id: str,
        operations: list[FileCommitOp],
        *,
        commit_message: str,
        parent_commit: str,
        repo_type: str = "model",
    ) -> str:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from huggingface_hub.errors import HfHubHTTPError

        hf_ops = []
        for op in operations:
            if op.delete:
                hf_ops.append(CommitOperationDelete(path_in_repo=op.path_in_repo))
            else:
                assert op.content is not None
                hf_ops.append(
                    CommitOperationAdd(
                        path_in_repo=op.path_in_repo,
                        path_or_fileobj=op.content,
                    )
                )

        try:
            info = self._api.create_commit(
                repo_id=repo_id,
                operations=hf_ops,
                commit_message=commit_message,
                parent_commit=parent_commit,
                repo_type=repo_type,
            )
        except HfHubHTTPError as exc:
            if _is_cas_conflict_http_error(exc):
                raise CASConflictError(
                    f"CAS conflict on '{repo_id}' at parent_commit={parent_commit}: {exc}"
                ) from exc
            raise
        return str(info.oid)

    def upload_folder(
        self,
        repo_id: str,
        folder_path: Path,
        path_in_repo: str,
        *,
        commit_message: str,
        repo_type: str = "model",
    ) -> str:
        info = self._api.upload_folder(
            repo_id=repo_id,
            folder_path=str(folder_path),
            path_in_repo=path_in_repo,
            commit_message=commit_message,
            repo_type=repo_type,
        )
        return str(info.oid)

    def download_file(
        self,
        repo_id: str,
        path_in_repo: str,
        local_dir: Path,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> Path:
        local_dir = Path(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded = self._api.hf_hub_download(
            repo_id=repo_id,
            filename=path_in_repo,
            local_dir=local_dir,
            revision=revision,
            repo_type=repo_type,
        )
        return Path(downloaded)


@dataclass
class _InMemoryRepoState:
    tip_sha: str
    commits: dict[str, dict[str, bytes]]


class InMemoryHubBackend:
    """Thread-safe in-memory HubBackend implementing strict parent_commit CAS checks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._repos: dict[tuple[str, str], _InMemoryRepoState] = {}
        self.upload_folder_calls: int = 0
        self.commit_calls: int = 0

    def _get_or_init_repo(self, repo_id: str, repo_type: str) -> _InMemoryRepoState:
        key = (repo_type, repo_id)
        repo = self._repos.get(key)
        if repo is None:
            init_sha = uuid.uuid4().hex
            repo = _InMemoryRepoState(tip_sha=init_sha, commits={init_sha: {}})
            self._repos[key] = repo
        return repo

    def get_tip_sha(self, repo_id: str, repo_type: str = "model") -> str:
        with self._lock:
            return self._get_or_init_repo(repo_id, repo_type).tip_sha

    def read_file_bytes(
        self,
        repo_id: str,
        path_in_repo: str,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> bytes | None:
        with self._lock:
            repo = self._get_or_init_repo(repo_id, repo_type)
            rev = revision or repo.tip_sha
            snapshot = repo.commits.get(rev)
            if snapshot is None:
                raise KeyError(f"Unknown revision '{rev}' for '{repo_id}'")
            return snapshot.get(path_in_repo.lstrip("/"))

    def commit_files(
        self,
        repo_id: str,
        operations: list[FileCommitOp],
        *,
        commit_message: str,  # noqa: ARG002 - kept for HubBackend signature parity
        parent_commit: str,
        repo_type: str = "model",
    ) -> str:
        with self._lock:
            repo = self._get_or_init_repo(repo_id, repo_type)
            if parent_commit != repo.tip_sha:
                raise CASConflictError(
                    f"CAS conflict on '{repo_id}': parent_commit={parent_commit} != tip={repo.tip_sha}"
                )
            next_files = dict(repo.commits[repo.tip_sha])
            for op in operations:
                norm_path = op.path_in_repo.lstrip("/")
                if op.delete:
                    next_files.pop(norm_path, None)
                else:
                    assert op.content is not None
                    next_files[norm_path] = op.content
            new_sha = uuid.uuid4().hex
            repo.commits[new_sha] = next_files
            repo.tip_sha = new_sha
            self.commit_calls += 1
            return new_sha

    def upload_folder(
        self,
        repo_id: str,
        folder_path: Path,
        path_in_repo: str,
        *,
        commit_message: str,
        repo_type: str = "model",
    ) -> str:
        folder = Path(folder_path)
        if not folder.is_dir():
            raise FileNotFoundError(f"Folder does not exist: {folder}")
        prefix = path_in_repo.strip("/")
        ops: list[FileCommitOp] = []
        for file_path in sorted(folder.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(folder).as_posix()
                target = f"{prefix}/{rel}" if prefix else rel
                ops.append(FileCommitOp(path_in_repo=target, content=file_path.read_bytes()))
        with self._lock:
            self.upload_folder_calls += 1
            tip = self.get_tip_sha(repo_id, repo_type=repo_type)
            return self.commit_files(
                repo_id,
                ops,
                commit_message=commit_message,
                parent_commit=tip,
                repo_type=repo_type,
            )

    def download_file(
        self,
        repo_id: str,
        path_in_repo: str,
        local_dir: Path,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> Path:
        data = self.read_file_bytes(
            repo_id, path_in_repo, revision=revision, repo_type=repo_type
        )
        if data is None:
            raise FileNotFoundError(f"'{path_in_repo}' not found in '{repo_id}'")
        dest = Path(local_dir) / path_in_repo.lstrip("/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalDirHubBackend:
    """Filesystem-backed HubBackend for offline workers (e.g. Kaggle without HF secrets)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._commit_counter = 0

    def _sha(self) -> str:
        return f"local-{self._commit_counter:08d}"

    def get_tip_sha(self, repo_id: str, repo_type: str = "model") -> str:
        return self._sha()

    def read_file_bytes(
        self,
        repo_id: str,
        path_in_repo: str,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> bytes | None:
        p = self.root_dir / path_in_repo.strip("/")
        return p.read_bytes() if p.is_file() else None

    def commit_files(
        self,
        repo_id: str,
        operations: list[FileCommitOp],
        *,
        commit_message: str,
        parent_commit: str,
        repo_type: str = "model",
    ) -> str:
        for op in operations:
            dst = self.root_dir / op.path_in_repo.strip("/")
            if op.delete:
                dst.unlink(missing_ok=True)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(op.content)
        self._commit_counter += 1
        return self._sha()

    def upload_folder(
        self,
        repo_id: str,
        folder_path: Path,
        path_in_repo: str,
        *,
        commit_message: str,
        repo_type: str = "model",
    ) -> str:
        import shutil

        src_root = Path(folder_path)
        dst_root = self.root_dir / path_in_repo.strip("/")
        dst_root.mkdir(parents=True, exist_ok=True)
        for src in src_root.rglob("*"):
            if src.is_file():
                rel = src.relative_to(src_root)
                dst = dst_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        self._commit_counter += 1
        return self._sha()

    def download_file(
        self,
        repo_id: str,
        path_in_repo: str,
        local_dir: Path,
        *,
        revision: str | None = None,
        repo_type: str = "model",
    ) -> Path:
        import shutil

        src = self.root_dir / path_in_repo.strip("/")
        if not src.is_file():
            raise FileNotFoundError(f"Local registry missing {path_in_repo}")
        dst = Path(local_dir) / Path(path_in_repo).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return dst


class LeagueRegistryClient:
    """Optimistic CAS client for shared league_registry.json and artifact bundles."""

    REGISTRY_PATH = "league_registry.json"

    def __init__(
        self,
        repo_id: str,
        backend: HubBackend | None = None,
        *,
        repo_type: str = "model",
        token: str | None = None,
        namespace: str = "",
    ) -> None:
        self.repo_id = repo_id
        self.repo_type = repo_type
        ns = namespace.strip("/")
        self.registry_path = f"{ns}/{self.REGISTRY_PATH}" if ns else self.REGISTRY_PATH
        if backend is not None:
            self.backend: HubBackend = backend
        elif repo_id.startswith("local://"):
            self.backend = LocalDirHubBackend(Path(repo_id[len("local://") :]))
        else:
            self.backend = HfHubBackend(token=token)

    @staticmethod
    def default_registry() -> dict[str, Any]:
        return {
            "version": 1,
            "generation": 0,
            "updated_at": _utc_now_iso(),
            "snapshots": {},
            "active_anchors": [],
            "active_exploiters": [],
            "eval_history": [],
        }

    def load_registry(self) -> tuple[dict[str, Any], str]:
        tip_sha = self.backend.get_tip_sha(self.repo_id, repo_type=self.repo_type)
        raw = self.backend.read_file_bytes(
            self.repo_id,
            self.registry_path,
            revision=tip_sha,
            repo_type=self.repo_type,
        )
        if raw is None:
            return self.default_registry(), tip_sha
        return json.loads(raw.decode("utf-8")), tip_sha

    def update_registry_cas(
        self,
        mutator: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        commit_message: str,
        max_retries: int = 8,
        base_backoff_s: float = 0.05,
    ) -> tuple[dict[str, Any], str]:
        last_exc: CASConflictError | None = None
        for attempt in range(max_retries + 1):
            reg, tip_sha = self.load_registry()
            updated = mutator(copy.deepcopy(reg))
            updated["updated_at"] = _utc_now_iso()
            payload = json.dumps(updated, indent=2, sort_keys=True).encode("utf-8")
            try:
                new_sha = self.backend.commit_files(
                    self.repo_id,
                    [FileCommitOp(path_in_repo=self.registry_path, content=payload)],
                    commit_message=commit_message,
                    parent_commit=tip_sha,
                    repo_type=self.repo_type,
                )
                return updated, new_sha
            except CASConflictError as exc:
                last_exc = exc
                if attempt >= max_retries:
                    break
                delay = base_backoff_s * (2 ** min(attempt, 5)) * random.uniform(0.5, 1.5)
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def register_snapshot(
        self,
        snapshot_id: str,
        metadata: dict[str, Any],
        *,
        is_anchor: bool = False,
        is_exploiter: bool = False,
        bump_generation: bool = True,
    ) -> dict[str, Any]:
        def _mutate(reg: dict[str, Any]) -> dict[str, Any]:
            snapshots = reg.setdefault("snapshots", {})
            snapshots[snapshot_id] = copy.deepcopy(metadata)
            if is_anchor:
                anchors = reg.setdefault("active_anchors", [])
                if snapshot_id not in anchors:
                    anchors.append(snapshot_id)
            if is_exploiter:
                exploiters = reg.setdefault("active_exploiters", [])
                if snapshot_id not in exploiters:
                    exploiters.append(snapshot_id)
            if bump_generation:
                reg["generation"] = int(reg.get("generation", 0)) + 1
            return reg

        updated, _ = self.update_registry_cas(
            _mutate,
            commit_message=f"Register snapshot {snapshot_id}",
        )
        return updated

    def record_eval_report(self, eval_summary: dict[str, Any]) -> dict[str, Any]:
        def _mutate(reg: dict[str, Any]) -> dict[str, Any]:
            history = reg.setdefault("eval_history", [])
            history.append(copy.deepcopy(eval_summary))
            return reg

        updated, _ = self.update_registry_cas(
            _mutate,
            commit_message="Record 15x15 league evaluation report",
        )
        return updated

    def upload_artifact_bundle(
        self,
        local_dir: str | Path,
        remote_prefix: str,
        *,
        commit_message: str,
    ) -> str:
        return self.backend.upload_folder(
            self.repo_id,
            Path(local_dir),
            remote_prefix.strip("/"),
            commit_message=commit_message,
            repo_type=self.repo_type,
        )

    def delete_paths(self, paths_in_repo: list[str], *, commit_message: str) -> str:
        if not paths_in_repo:
            return self.backend.get_tip_sha(self.repo_id, repo_type=self.repo_type)
        tip_sha = self.backend.get_tip_sha(self.repo_id, repo_type=self.repo_type)
        ops = [FileCommitOp(path_in_repo=p.lstrip("/"), delete=True) for p in paths_in_repo]
        return self.backend.commit_files(
            self.repo_id,
            ops,
            commit_message=commit_message,
            parent_commit=tip_sha,
            repo_type=self.repo_type,
        )
