"""Environment-aware admission over the existing lesson publication journal.

Discovery and reference fetching are application ports, not model assertions.
This module selects experience; it neither generates nor approves new lessons.
"""
from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field, model_validator

from .common import DomainError, canonical, connect, digest, private_dir, transaction
from .contracts import Contract
from .lesson_deployment import _put_immutable

CONTRACT_META = "io.cloudagent/tool-contract"


class ToolContract(Contract):
    implementation: str = Field(pattern=r"^[a-f0-9]{64}$")
    semantic_version: str = Field(min_length=1, max_length=200)
    schema_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    documentation_hash: str = Field(pattern=r"^[a-f0-9]{64}$")


class Environment(Contract):
    sequence: int = Field(ge=0, strict=True)
    contracts: dict[str, ToolContract] = Field(min_length=1)


class BoundMemory(Contract):
    kind: Literal["user-facts/1", "tool-procedure/1"]
    content: dict | str
    dependencies: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def explicit_dependencies(self):
        if self.kind == "user-facts/1":
            if self.dependencies or not isinstance(self.content, dict):
                raise ValueError("User facts are structured fields, independent of tool encodings")
        elif not self.dependencies or not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("A procedure requires text and application-assigned tool dependencies")
        if any(len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in self.dependencies.values()):
            raise ValueError("Dependencies must identify exact tool contracts")
        return self


class EnvironmentProvider(Protocol):
    async def observe(self) -> Environment: ...
    async def documentation(self, name: str, contract: ToolContract) -> str: ...


class MCPContractProvider:
    """Use an authenticated catalog callable; never follow model-provided URLs.

    Each tool carries a small reference in application-specific MCP metadata.
    Large reference stores can replace this port without changing admission.
    """
    def __init__(self, catalog):
        self.catalog = catalog
        self.references = {}

    async def observe(self):
        contracts, sequences = {}, set()
        references = {}
        for tool in await self.catalog():
            if tool.name == "environment_finalize":
                continue
            item = (tool.meta or {}).get(CONTRACT_META)
            if not isinstance(item, dict):
                raise DomainError("TOOL_CONTRACT_UNAVAILABLE", "Every product tool needs an explicit semantic contract")
            contract = ToolContract.model_validate(item["contract"])
            if contract.schema_hash != digest(tool.input_schema):
                raise DomainError("TOOL_CONTRACT_MISMATCH", "Metadata and actual tool schema disagree")
            if tool.name in contracts:
                raise DomainError("TOOL_CONTRACT_MISMATCH", "Duplicate tool names")
            contracts[tool.name] = contract
            sequences.add(item["sequence"])
            references[(tool.name, digest(contract.model_dump()))] = item["documentation"]
        if len(sequences) != 1:
            raise DomainError("TOOL_CONTRACT_MISMATCH", "Catalog must describe one atomic deployment")
        observation = Environment(sequence=sequences.pop(), contracts=contracts)
        self.references = references
        return observation

    async def documentation(self, name, contract):
        return self.references[(name, digest(contract.model_dump()))]


class EnvironmentReader:
    tools = [{"type": "function", "function": {"name": "search_knowledge",
        "description": "Read current tool references and applicable, fallible user experience.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"], "additionalProperties": False}}}]

    def __init__(self, view):
        self._view = deepcopy(view)
        self._manifest = {"schema": "environment-memory-reader/1", "view_hash": digest(view),
            "access": view["binding"]["access"],
            "tool_environment": {name: digest(contract) for name, contract in view["environment"]["contracts"].items()}}

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def call(self, name, args, expected):
        if expected != self.manifest or digest(self._view) != expected["view_hash"]:
            raise DomainError("KNOWLEDGE_SNAPSHOT_MISMATCH", "Pinned environment memory differs")
        if name != "search_knowledge" or set(args) != {"query"} or not isinstance(args["query"], str):
            raise DomainError("INVALID_KNOWLEDGE_QUERY", "Expected a search_knowledge query")
        return {"ok": True, "representation": "environment-bound-experience", "knowledge_snapshot": digest(expected),
            **deepcopy(self._view["context"]), "hint": "Current references supersede old tool usage in the conversation. "
            "Preserve explicit user facts. Excluded procedures are not usable; active procedures remain fallible. "
            "Verify actual business state before reporting completion."}

    def close(self):
        pass  # Fully materialized immutable data, no borrowed live connection.


class EnvironmentLessonSource:
    requires_environment_refresh = True

    def __init__(self, directory: Path, store, provider: EnvironmentProvider, *, scope, owner, device_id, generation):
        if not owner or not device_id or not generation:
            raise ValueError("Bind environment discovery to an owner, device and project incarnation")
        self.directory = private_dir(directory)
        self.store, self.provider, self.scope = store, provider, scope
        self.lock = asyncio.Lock()
        self.binding = {"schema": "environment-memory-source/1", "scope": scope.model_dump(), "device_id": device_id,
            "access": {"owner": owner, "project": scope.project, "generation": generation, "run_id": None}}
        _put_immutable(directory / "binding.json", self.binding)
        self.db = connect(directory / "environment.sqlite")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS observations(sequence INTEGER PRIMARY KEY, body TEXT NOT NULL, hash TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS documents(hash TEXT PRIMARY KEY, body TEXT NOT NULL);
        """)
        self.ready = False  # Restart must observe the device again before admitting new work.

    def _latest(self):
        row = self.db.execute("SELECT * FROM observations ORDER BY sequence DESC LIMIT 1").fetchone()
        if row is None:
            return None
        value = json.loads(row["body"])
        if digest(value) != row["hash"] or value["sequence"] != row["sequence"]:
            raise DomainError("ENVIRONMENT_JOURNAL_CORRUPT", "Environment record has changed")
        return value

    async def refresh_for(self, owner, target):
        access = self.binding["access"]
        if (owner != access["owner"] or target.get("kind") != "device"
                or target.get("device_id") != self.binding["device_id"] or target.get("generation") != access["generation"]):
            raise DomainError("KNOWLEDGE_ACCESS_DENIED", "Environment belongs to another owner or device", 403)
        async with self.lock:
            self.ready = False
            observation = Environment.model_validate(await self.provider.observe()).model_dump()
            with transaction(self.db):
                previous = self._latest()
                if previous and observation["sequence"] < previous["sequence"]:
                    raise DomainError("STALE_ENVIRONMENT_OBSERVATION", "Reject an out-of-order deployment observation")
                if previous and observation["sequence"] == previous["sequence"] and previous != observation:
                    raise DomainError("ENVIRONMENT_SEQUENCE_CONFLICT", "One deployment sequence cannot change its meaning")
                self.db.execute("INSERT OR IGNORE INTO observations VALUES (?,?,?)",
                                (observation["sequence"], canonical(observation), digest(observation)))
            # Commit the changed environment BEFORE fetching references. A failed
            # fetch cannot leave the prior environment eligible for new tasks.
            for name, value in observation["contracts"].items():
                contract = ToolContract.model_validate(value)
                row = self.db.execute("SELECT body FROM documents WHERE hash=?", (contract.documentation_hash,)).fetchone()
                text = row[0] if row else await self.provider.documentation(name, contract)
                if not isinstance(text, str) or not text.strip() or digest(text) != contract.documentation_hash:
                    raise DomainError("REFERENCE_CONTENT_MISMATCH", "Current reference is absent or has different content")
                with transaction(self.db):
                    self.db.execute("INSERT OR IGNORE INTO documents VALUES (?,?)", (contract.documentation_hash, text))
            self.ready = True

    def current(self, *, run_id=None):
        if not self.ready:
            raise DomainError("ENVIRONMENT_REFRESH_REQUIRED", "Observe the assigned device before selecting experience")
        environment = self._latest()
        contracts = {name: digest(value) for name, value in environment["contracts"].items()}
        with self.store.lock:
            if self.store.db.in_transaction:
                raise DomainError("LESSON_PUBLICATION_PENDING", "Select only committed experience")
            self.store.db.execute("BEGIN")
            try:
                snapshot = self.store.snapshot(self.scope, run_id=run_id)
            finally:
                self.store.db.rollback()
        context = {"current_contracts": contracts, "current_documentation": {}, "user_facts": {},
                   "procedures": {}, "excluded": {}, "revoked": sorted(snapshot["tombstones"])}
        for name, contract in environment["contracts"].items():
            row = self.db.execute("SELECT body FROM documents WHERE hash=?", (contract["documentation_hash"],)).fetchone()
            if row is None or digest(row[0]) != contract["documentation_hash"]:
                raise DomainError("REFERENCE_CONTENT_MISMATCH", "Pinned reference unavailable")
            context["current_documentation"][name] = row[0]
        records = {**snapshot["lessons"], **snapshot.get("overrides", {})}
        for topic, lesson in records.items():
            if lesson["action"] == "revoke":
                context["revoked"].append(topic)
                continue
            if lesson["admission"] != "governed" or not lesson.get("validation_id"):
                context["excluded"][topic] = "unvalidated"
                continue
            try:
                memory = BoundMemory.model_validate_json(lesson["text"])
            except ValueError:
                context["excluded"][topic] = "unbound_legacy_memory"
                continue
            if any(contracts.get(name) != identity for name, identity in memory.dependencies.items()):
                context["excluded"][topic] = "tool_contract_changed"
                continue
            field = "user_facts" if memory.kind == "user-facts/1" else "procedures"
            if topic in context["revoked"]:
                context["revoked"].remove(topic)
            context[field][topic] = {"content": memory.content, "references": lesson["references"]}
        binding = deepcopy(self.binding)
        if snapshot.get("overrides"):
            binding["access"]["run_id"] = run_id
        view = {"schema": "environment-memory-view/1", "binding": binding, "environment": environment,
                "lesson_snapshot": snapshot, "context": context}
        key = digest(view)
        _put_immutable(self.directory / "views" / (key + ".json"), view)
        return key, EnvironmentReader(view)

    def restore(self):
        for path in sorted((self.directory / "views").glob("*.json")):
            view = json.loads(path.read_text())
            binding = deepcopy(view["binding"])
            binding["access"]["run_id"] = None
            if path.stem != digest(view) or binding != self.binding or view.get("schema") != "environment-memory-view/1":
                raise DomainError("ENVIRONMENT_VIEW_CORRUPT", "Cached view changed its content or authority")
            yield path.stem, EnvironmentReader(view)

    def close(self):
        self.db.close()
