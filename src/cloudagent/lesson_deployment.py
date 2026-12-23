"""Application-owned lesson deployment, independent of model/learning strategy.

The lesson journal is the activation authority. Cached immutable views only
restore admitted runs; their file order never selects the current publication.
Register program bytes before activating their reference in the lesson journal.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from copy import deepcopy
from pathlib import Path

from .common import DomainError, canonical, digest, private_dir
from .experience import Scope
from .lesson_collection import LessonCollectionReader
from .lesson_reader import LessonKnowledgeReader
from .lesson_store import LessonProposal
from .recipe_contracts import RecipeCheckContext, RecipeCheckDescription, RecipeReference
from .recipe_reader import RecipeBundle, RecipeKnowledgeReader


def _put_immutable(path, value):
    """Create-if-absent, including separate publishers racing on the same file."""
    private_dir(path.parent)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            file.write(canonical(value))
            file.flush()
            os.fsync(file.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if json.loads(path.read_text()) != value:
                raise DomainError("LESSON_ARTIFACT_CONFLICT", "Immutable deployment artifact already differs") from None
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class _HistoryLease:
    """Views borrow one already-verified immutable history; source owns close."""
    def __init__(self, base):
        self.base = base
        self.tools = deepcopy(base.tools)

    @property
    def manifest(self):
        return self.base.manifest

    def call(self, name, args, expected):
        return self.base.call(name, args, expected)

    def close(self):
        pass


class LessonReleaseSource:
    def __init__(self, directory: Path, store, base_factory, *, scope: Scope, topic: str,
                 owner: str, environment_hash: str, generation: str | None = None,
                 reader_mode: str = "single", collection_topics: list[str] | None = None):
        if reader_mode not in {"single", "collection"} or (reader_mode == "single" and collection_topics is not None):
            raise ValueError("Explicitly select a single topic or a scoped text collection")
        self.directory = private_dir(directory)
        self.store = store
        self.scope, self.topic, self.owner = scope, topic, owner
        self.generation, self.environment_hash = generation, environment_hash
        self.reader_mode = reader_mode
        self.collection_topics = deepcopy(collection_topics)
        self.lock = threading.RLock()
        self._base = base_factory()
        self._closed = False
        try:
            self.binding = {"schema": "lesson-deployment/1", "scope": scope.model_dump(), "topic": topic,
                "owner": owner, "generation": generation, "environment_hash": environment_hash,
                "base_manifest": self._base.manifest}
            if reader_mode == "collection":
                self.binding["reader"] = {"mode": "collection", "topics": deepcopy(collection_topics),
                    "selector": "sqlite-fts5-bm25/1", "default_page_size": 3, "prefetch_record_bytes": 32768}
            identity = self.directory / "binding.json"
            if identity.exists():
                if json.loads(identity.read_text()) != self.binding:
                    raise DomainError("LESSON_DEPLOYMENT_CHANGED", "Use a separate deployment for changed authority or history")
            else:
                _put_immutable(identity, self.binding)
        except BaseException:
            self.close()
            raise

    def close(self):
        with self.lock:
            if not self._closed:
                self._closed = True
                self._base.close()

    def register_bundle(self, bundle: RecipeBundle):
        """Operator/learner artifact staging; this alone does not publish a lesson."""
        bundle = RecipeBundle.model_validate(bundle.model_dump())
        if bundle.environment_hash != self.environment_hash:
            raise DomainError("RECIPE_ENVIRONMENT_CHANGED", "Bundle belongs to a different deployment environment")
        key = digest(bundle.policy.model_dump())
        path = self.directory / "bundles" / (key + ".json")
        with self.lock:
            if path.exists() and json.loads(path.read_text()) != bundle.model_dump():
                raise DomainError("RECIPE_BUNDLE_CHANGED", "A published policy cannot silently change its bytes")
            if not path.exists():
                _put_immutable(path, bundle.model_dump())
        return digest(bundle.model_dump())

    def _bundle_for(self, snapshot):
        if self.reader_mode == "collection":
            return None  # Text collection; executable bundles keep the single-topic resolver.
        lesson = snapshot.get("overrides", {}).get(self.topic, snapshot["lessons"].get(self.topic))
        if lesson is None or lesson["action"] != "upsert":
            return None
        try:
            value = json.loads(lesson["text"])
        except ValueError:
            return None  # Ordinary text experience uses the same source/catalog.
        if not isinstance(value, dict) or value.get("kind") != "recipe-reference/1":
            return None
        reference = RecipeReference.model_validate(value)
        path = self.directory / "bundles" / (reference.recipe_hash + ".json")
        if not path.is_file():
            raise DomainError("PUBLISHED_RECIPE_UNAVAILABLE", "Stage program content before activating its reference")
        bundle = RecipeBundle.model_validate_json(path.read_text())
        if (bundle.environment_hash != self.environment_hash or reference.format != bundle.policy.kind
                or reference.recipe_hash != digest(bundle.policy.model_dump())):
            raise DomainError("PUBLISHED_RECIPE_CHANGED", "Staged content differs from the active reference")
        return bundle.model_dump()

    def _check_context_for(self, snapshot, bundle, validation):
        """Materialize public check meaning, never private cases or pass scores."""
        lesson = snapshot.get("overrides", {}).get(self.topic, snapshot["lessons"].get(self.topic))
        identity = lesson.get("validation_id")
        if identity is None:
            if validation is not None:
                raise DomainError("PUBLISHED_CHECK_CHANGED", "An unvalidated lesson cannot borrow another check")
            return RecipeCheckContext()
        proposal = LessonProposal(action=lesson["action"],
            duration="once" if self.topic in snapshot.get("overrides", {}) else "persistent",
            text=lesson["text"], references=lesson["references"])
        if (not isinstance(validation, dict) or digest(validation) != identity
                or validation.get("schema") != "lesson-validation/1"
                or validation.get("event_hash") != lesson["source_event_hash"]
                or validation.get("candidate_hash") != digest(proposal.model_dump())
                or validation.get("disposition") != "accept"):
            raise DomainError("PUBLISHED_CHECK_CHANGED", "Check evidence does not bind this published lesson")
        evidence = validation["evidence"]
        if not isinstance(evidence, dict) or evidence.get("schema") != "empirical-scope-validation/2":
            return RecipeCheckContext()  # Older verifiers lack a public semantic contract.
        description = RecipeCheckDescription.model_validate(evidence["check_description"])
        if (description.contract_hash != evidence["check_contract_hash"]
                or evidence["environment_hash"] != bundle.environment_hash
                or evidence["policy_hash"] != digest(bundle.policy.model_dump())):
            raise DomainError("PUBLISHED_CHECK_CHANGED", "Check meaning belongs to another policy or environment")
        return RecipeCheckContext(description=description)

    def _reader(self, view):
        if (view.get("schema") not in {"lesson-deployment-view/1", "lesson-deployment-view/2"}
                or view.get("binding") != self.binding):
            raise DomainError("LESSON_DEPLOYMENT_CHANGED", "Cached view belongs to a different deployment")
        if view["schema"] == "lesson-deployment-view/2" and "validation" not in view:
            raise DomainError("PUBLISHED_CHECK_CHANGED", "The pinned view is missing its check evidence")
        if self._closed:
            raise DomainError("KNOWLEDGE_UNAVAILABLE", "Lesson deployment is closed")
        base = _HistoryLease(self._base)
        try:
            if base.manifest != self.binding["base_manifest"]:
                raise DomainError("KNOWLEDGE_SNAPSHOT_MISMATCH", "Restore the pinned original history")
            snapshot = view["snapshot"]
            if self.reader_mode == "collection":
                if view["bundle"] is not None:
                    raise DomainError("LESSON_DEPLOYMENT_CHANGED", "Text collection cannot borrow a single-topic bundle")
                reader = LessonCollectionReader(base, snapshot, scope=self.scope, owner=self.owner,
                    topics=self.collection_topics, generation=self.generation, run_id=snapshot.get("run_id"))
            else:
                reader = LessonKnowledgeReader(base, snapshot, scope=self.scope, topic=self.topic, owner=self.owner,
                    generation=self.generation, run_id=snapshot.get("run_id"))
            if view["bundle"] is not None:
                bundle = RecipeBundle.model_validate(view["bundle"])
                checks = (self._check_context_for(snapshot, bundle, view["validation"])
                          if view["schema"] == "lesson-deployment-view/2" else None)
                reader = RecipeKnowledgeReader(reader, bundle, expected_bundle_hash=digest(view["bundle"]),
                    check_context=checks, legacy_contract=view["schema"] == "lesson-deployment-view/1")
                # Check reference/content agreement before admitting a run, not after a write.
                reader.call("search_knowledge", {"query": "published procedure"}, reader.manifest)
            return reader
        except BaseException:
            base.close()
            raise

    def current(self, *, run_id: str | None = None):
        with self.lock, self.store.lock:
            # A consistent SQLite read includes both the persistent head and
            # run-specific overrides, even when a different connection writes.
            if self.store.db.in_transaction:
                raise DomainError("LESSON_PUBLICATION_PENDING", "Deploy only after the journal commit")
            self.store.db.execute("BEGIN")
            try:
                snapshot = self.store.snapshot(self.scope, run_id=run_id)
                bundle = self._bundle_for(snapshot)
                lesson = snapshot.get("overrides", {}).get(self.topic, snapshot["lessons"].get(self.topic))
                validation = (self.store.validation(lesson["validation_id"])
                              if bundle is not None and lesson.get("validation_id") else None)
            finally:
                self.store.db.rollback()
            if not snapshot.get("overrides"):
                snapshot = {k: v for k, v in snapshot.items() if k not in {"run_id", "overrides"}}
            view = {"schema": "lesson-deployment-view/2", "binding": self.binding,
                    "snapshot": snapshot, "bundle": bundle, "validation": validation}
            reader = self._reader(view)
            key = digest(view)
            path = self.directory / "views" / (key + ".json")
            try:
                if path.exists():
                    if json.loads(path.read_text()) != view:
                        raise DomainError("LESSON_VIEW_CORRUPT", "Existing immutable view differs")
                else:
                    # Durable before the caller can register/admit its release.
                    _put_immutable(path, view)
            except BaseException:
                reader.close()
                raise
            return key, reader

    def restore(self):
        """Recreate every cached release, including old and run-specific views."""
        with self.lock:
            for path in sorted((self.directory / "views").glob("*.json")):
                view = json.loads(path.read_text())
                if digest(view) != path.stem:
                    raise DomainError("LESSON_VIEW_CORRUPT", "Cached view differs from its content identity")
                yield path.stem, self._reader(view)
