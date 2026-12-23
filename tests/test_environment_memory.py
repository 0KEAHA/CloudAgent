"""Real HTTP/MCP boundary tests; fixture verification is not model efficacy."""
import asyncio
import json
from copy import deepcopy
from uuid import uuid4

import httpx
import httpx2
import pytest

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, canonical, digest, now
from cloudagent.config import initialize
from cloudagent.device import create_device_app
from cloudagent.environment_memory import (
    BoundMemory,
    Environment,
    EnvironmentLessonSource,
    MCPContractProvider,
    ToolContract,
)
from cloudagent.evidence import operation_fact, verify_final
from cloudagent.experience import Scope
from cloudagent.lesson_store import LessonProposal, LessonStore
from cloudagent.mcp_pool import MCPPool
from cloudagent.mcp_tools import FINALIZE_TOOL, ProductMCP, product_session
from cloudagent.product import Product
from cloudagent.runtime import Releases
from cloudagent.serving import ThreadServer

SCOPE = Scope(tenant="org", user="user", project="project")
TARGET = {"kind": "device", "device_id": "device", "generation": "generation", "grant_id": "grant"}


class Provider:
    def __init__(self):
        self.text = "Retention accepts seconds."
        self.environment = Environment(sequence=1, contracts={"set_retention": ToolContract(
            implementation=digest("seconds"), semantic_version="seconds/1", schema_hash=digest({"type": "object"}),
            documentation_hash=digest(self.text))})
        self.observed = self.fetched = 0
        self.fail = False

    def change(self):
        self.text = "Retention accepts milliseconds."
        self.environment = Environment(sequence=2, contracts={"set_retention": ToolContract(
            implementation=digest("milliseconds"), semantic_version="milliseconds/1", schema_hash=digest({"type": "object"}),
            documentation_hash=digest(self.text))})

    async def observe(self):
        self.observed += 1
        return self.environment

    async def documentation(self, name, contract):
        self.fetched += 1
        if self.fail:
            raise DomainError("REFERENCE_UNAVAILABLE", "Injected outage")
        return self.text


def source_at(path, store, provider, **kwargs):
    return EnvironmentLessonSource(path, store, provider, scope=SCOPE, owner="demo-user",
        device_id=kwargs.get("device_id", TARGET["device_id"]), generation=kwargs.get("generation", TARGET["generation"]))


def publish(store, topic, memory, *, action="upsert", governed=True, disposition="accept", duration="persistent", run_id=None):
    identity = uuid4().hex
    text = canonical(memory.model_dump())
    event = store.append_event(SCOPE, identity, topic, text, kind="feedback")
    proposal = LessonProposal(action=action, duration=duration, text=text,
        references=[{"source_id": identity, "source_hash": digest(text), "quote": text}])
    parent = digest(store.snapshot(SCOPE))
    validation = store.record_validation(event_hash=digest(event), candidate_hash=digest(proposal.model_dump()),
        parent_hash=parent, disposition=disposition,
        evidence={"fixture": "trusted test verifier; not a semantic quality claim"}) if governed else None
    return store.apply(SCOPE, identity, proposal, expected_parent=parent, governed=governed,
                       validation_id=validation, run_id=run_id)


def procedure(provider, text="Use seconds"):
    return BoundMemory(kind="tool-procedure/1", content=text,
        dependencies={k: digest(v.model_dump()) for k, v in provider.environment.contracts.items()})


def read(reader):
    return reader.call("search_knowledge", {"query": "retention"}, reader.manifest)


async def test_change_excludes_only_dependent_memory_and_keeps_original_facts(tmp_path):
    store, provider = LessonStore(tmp_path / "lessons.sqlite"), Provider()
    source = source_at(tmp_path / "source", store, provider)
    try:
        facts = BoundMemory(kind="user-facts/1", content={"retention_seconds": 7200, "owner": "support"})
        publish(store, "policy", facts)
        publish(store, "retention", procedure(provider))
        publish(store, "unverified", procedure(provider), governed=False)
        await source.refresh_for("demo-user", TARGET)
        key, old = source.current(run_id="old")
        assert read(old)["procedures"]["retention"]["content"] == "Use seconds"
        provider.change()
        await source.refresh_for("demo-user", TARGET)
        _, new = source.current(run_id="new")
        result = read(new)
        assert result["excluded"] == {"retention": "tool_contract_changed", "unverified": "unvalidated"}
        assert result["user_facts"]["policy"]["content"] == facts.content
        assert result["current_documentation"]["set_retention"] == provider.text
        assert read(old)["procedures"]["retention"]["content"] == "Use seconds"
        assert dict(source.restore())[key].manifest == old.manifest
        # The old, accepted version is not erased, nor automatically selected.
        assert store.snapshot(SCOPE)["lessons"]["retention"]["text"]
        publish(store, "retention", procedure(provider, "Multiply seconds by 1000"), disposition="reject")
        assert "retention" in read(source.current()[1])["excluded"]
        publish(store, "retention", procedure(provider, "Multiply seconds by 1000"))
        assert read(source.current()[1])["procedures"]["retention"]["content"] == "Multiply seconds by 1000"
        # Software rollback does not resurrect a superseded old lesson.
        old_environment = Provider().environment.model_copy(update={"sequence": 3})
        provider.environment, provider.text = old_environment, Provider().text
        await source.refresh_for("demo-user", TARGET)
        assert "retention" in read(source.current()[1])["excluded"]
    finally:
        source.close()
        store.close()


async def test_failed_reference_fetch_commits_change_restarts_and_never_falls_back(tmp_path):
    store, provider = LessonStore(tmp_path / "lessons.sqlite"), Provider()
    source = source_at(tmp_path / "source", store, provider)
    try:
        await source.refresh_for("demo-user", TARGET)
        old_key, old = source.current()
        await source.refresh_for("demo-user", TARGET)
        assert (provider.observed, provider.fetched) == (2, 1)
        provider.change()
        provider.fail = True
        with pytest.raises(DomainError, match="Injected outage"):
            await source.refresh_for("demo-user", TARGET)
        with pytest.raises(DomainError, match="Observe"):
            source.current()
        source.close()
        source = source_at(tmp_path / "source", store, provider)
        assert read(dict(source.restore())[old_key]) == read(old)
        assert source._latest()["sequence"] == 2
        provider.fail = False
        await source.refresh_for("demo-user", TARGET)
        assert read(source.current()[1])["current_documentation"]["set_retention"] == provider.text
        assert source.db.execute("SELECT count(*) FROM observations").fetchone()[0] == 2
        provider.environment = Provider().environment
        with pytest.raises(DomainError, match="out-of-order"):
            await source.refresh_for("demo-user", TARGET)
    finally:
        source.close()
        store.close()


async def test_scope_conflict_and_corrupt_documents_cannot_admit_new_tasks(tmp_path):
    store, provider = LessonStore(tmp_path / "lessons.sqlite"), Provider()
    source = source_at(tmp_path / "source", store, provider)
    try:
        with pytest.raises(DomainError, match="another owner"):
            await source.refresh_for("intruder", TARGET)
        assert provider.observed == 0
        await source.refresh_for("demo-user", TARGET)
        original = provider.environment
        provider.change()
        provider.environment = provider.environment.model_copy(update={"sequence": 1})
        with pytest.raises(DomainError, match="sequence"):
            await source.refresh_for("demo-user", TARGET)
        provider.environment = original
        source.db.execute("UPDATE documents SET body='tampered'")
        with pytest.raises(DomainError, match="reference"):
            await source.refresh_for("demo-user", TARGET)
    finally:
        source.close()
        store.close()


async def test_unrelated_tool_change_does_not_invalidate_matching_dependency(tmp_path):
    store, provider = LessonStore(tmp_path / "lessons.sqlite"), Provider()
    source = source_at(tmp_path / "source", store, provider)
    try:
        publish(store, "retention", procedure(provider))
        await source.refresh_for("demo-user", TARGET)
        added = provider.environment.model_copy(deep=True)
        added.sequence = 2
        added.contracts["other_tool"] = added.contracts["set_retention"].model_copy(update={"implementation": digest("other")})
        provider.environment = added
        await source.refresh_for("demo-user", TARGET)
        result = read(source.current()[1])
        assert "retention" in result["procedures"] and not result["excluded"]
    finally:
        source.close()
        store.close()


async def test_once_and_revoke_stay_scoped_and_survive_new_reader(tmp_path):
    store, provider = LessonStore(tmp_path / "lessons.sqlite"), Provider()
    source = source_at(tmp_path / "source", store, provider)
    try:
        await source.refresh_for("demo-user", TARGET)
        memory = procedure(provider)
        publish(store, "retention", memory)
        publish(store, "retention", memory, action="revoke", duration="once", run_id="one")
        _, once = source.current(run_id="one")
        assert "retention" not in read(once)["procedures"]
        assert once.manifest["access"]["run_id"] == "one"
        assert "retention" in read(source.current(run_id="other")[1])["procedures"]
        publish(store, "retention", memory, action="revoke")
        assert "retention" in read(source.current()[1])["revoked"]
        publish(store, "retention", memory, duration="once", run_id="override")
        result = read(source.current(run_id="override")[1])
        assert "retention" in result["procedures"]
        assert "retention" not in result["revoked"]
    finally:
        source.close()
        store.close()


async def test_http_admission_automatically_refreshes_without_user_reminder(tmp_path):
    settings = initialize(tmp_path)
    store, provider = LessonStore(tmp_path / "lessons.sqlite"), Provider()
    source = source_at(tmp_path / "source", store, provider, device_id=settings["device_id"])
    app = create_app(tmp_path / "cloud", settings, run_scheduler=False)
    release = app.state.releases.register_device_product("retention", tools=[{"type": "function", "function": {
        "name": "set_retention", "description": "Set retention", "parameters": {"type": "object"}}}],
        system_prompt="Complete the user's task.", product_schema=5, tool_schema="retention/1", implementation_hash=digest("adapter"))
    app.state.releases.register_lesson_source("adaptive", source, base_release=release["id"], prefetch=True)
    publish(store, "retention", procedure(provider))
    request = {"run_id": str(uuid4()), "idempotency_key": "first", "profile": "interactive", "release": "adaptive",
        "target": {**TARGET, "device_id": settings["device_id"]}, "prompt": "Set the retention as usual."}
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            headers = {"Authorization": "Bearer " + settings["user_token"]}
            response = await client.post("/v1/runs", headers=headers, json=request)
            assert response.status_code == 201, response.text
            first = app.state.store.load(request["run_id"])
            provider.change()
            response = await client.post("/v1/runs", headers=headers, json=request)
            assert response.status_code == 200
            assert provider.observed == 1  # Idempotent retry never rebinds a run.
            request = {**request, "run_id": str(uuid4()), "idempotency_key": "second"}
            response = await client.post("/v1/runs", headers=headers, json=request)
            assert response.status_code == 201, response.text
            second = app.state.store.load(request["run_id"])
            assert first["release"]["tool_environment"] != second["release"]["tool_environment"]
            runtime = app.state.releases.runtimes.resolve(second["release"])
            step = runtime.next(second["runtime_state"], second["release"], 200)
            assert step.kind == "tool"  # No model or user has to request the reference.
            await app.state.engine.tool_step(second, runtime, step.call)
            after = app.state.store.load(request["run_id"])
            messages = runtime.next(after["runtime_state"], after["release"], 200).body["messages"]
            assert "milliseconds" in messages[-1]["content"]
            assert "tool_contract_changed" in messages[-1]["content"]
            assert after["knowledge_receipts"]
    finally:
        await app.state.engine.close()
        app.state.store.close()
        store.close()


class VersionedProduct(Product):
    sequence = 1

    @staticmethod
    def model_tools():
        return [{"type": "function", "function": {"name": "project_describe", "description": "Describe project",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}]

    def tool_contracts(self):
        return {"sequence": self.sequence, "tools": {"project_describe": {
            "implementation": digest(str(self.sequence)), "semantic_version": str(self.sequence),
            "documentation": f"Describe project using contract {self.sequence}."}}}


async def test_actual_mcp_discovery_and_cached_catalog_cannot_authorize_stale_execution(tmp_path):
    product = VersionedProduct(tmp_path / "product")
    service = ProductMCP(product, "secret", sandbox=True)
    pool = MCPPool(lambda: RuntimeError("closed"))
    try:
        async with service.http_app.router.lifespan_context(service.http_app):
            peer = pool.get("product", 1, lambda: product_session(httpx2.ASGITransport(app=service.app), "secret"))

            async def catalog():
                await peer.request(None, refresh=True)
                return deepcopy(peer.catalog)

            provider = MCPContractProvider(catalog)
            observed = await provider.observe()
            assert await provider.documentation("project_describe", observed.contracts["project_describe"])
            releases = Releases()
            release = releases.register_device_product("versioned", tools=product.model_tools(), system_prompt="Use tools",
                product_schema=3, tool_schema="describe/1", implementation_hash=digest("adapter"))
            release["tool_environment"] = {k: digest(v.model_dump()) for k, v in observed.contracts.items()}
            context = {"operation_id": "first", "run_id": "run", "generation": product.generation,
                "grant_id": product.grant("run", True), "expires_at": now() + 60}
            result = await peer.request(release, "project_describe", {}, context)
            assert result["ok"]
            product.sequence = 2
            # Same SDK session and cached tools/list: local final guard still rejects.
            result = await peer.request(release, "project_describe", {}, {**context, "operation_id": "second"})
            assert result["error"]["code"] == "TOOL_ENVIRONMENT_CHANGED"
            with pytest.raises(DomainError, match="not a policy mistake"):
                operation_fact(None, result)
            assert product.db.execute("SELECT count(*) FROM operations").fetchone()[0] == 1
            updated = await provider.observe()
            assert updated.sequence == 2 and updated.contracts != observed.contracts
            with pytest.raises(DomainError, match="semantics"):
                await peer.request(release, "project_describe", {}, {**context, "operation_id": "third"})
            final = await peer.request(release, FINALIZE_TOOL, {},
                {k: context[k] for k in ("run_id", "generation", "grant_id")})
            assert final["frozen"] and len(final["snapshot"]["operations"]) == 1
            # If the earlier reply was lost, reconciliation retains its effect;
            # it must not be declared a completed run with no observed actions.
            lost_reply = {"id": "run", "target": {"generation": product.generation},
                          "operation_receipts": [], "termination": "infrastructure_error"}
            verify_final(lost_reply, final)
            with pytest.raises(DomainError, match="unobserved"):
                verify_final({**lost_reply, "termination": "completed"}, final)
    finally:
        await pool.close()
        product.close()


async def test_release_restart_keeps_old_context_and_refreshes_only_new_admissions(tmp_path):
    provider = Provider()
    store = LessonStore(tmp_path / "lessons.sqlite")
    source = source_at(tmp_path / "source", store, provider)

    def register(source):
        releases = Releases()
        base = releases.register_device_product("retention", tools=[{"type": "function", "function": {
            "name": "set_retention", "description": "Set retention", "parameters": {"type": "object"}}}],
            system_prompt="Use tools", product_schema=5, tool_schema="retention/1", implementation_hash=digest("adapter"))
        releases.register_lesson_source("adaptive", source, base_release=base["id"], prefetch=True)
        return releases

    releases = register(source)
    try:
        publish(store, "retention", procedure(provider))
        await source.refresh_for("demo-user", TARGET)
        old = releases.resolve("adaptive", run_id="old")
        source.close()
        store.close()
        provider.change()
        store = LessonStore(tmp_path / "lessons.sqlite")
        source = source_at(tmp_path / "source", store, provider)
        restored = register(source)
        assert restored.resolve(old["id"]) == old
        with pytest.raises(DomainError, match="Observe"):
            restored.resolve("adaptive", run_id="new")
        binding = old["knowledge_provider"]
        prior = read(restored.readers[binding["key"]])
        assert "retention" in prior["procedures"]
        await source.refresh_for("demo-user", TARGET)
        new = restored.resolve("adaptive", run_id="new")
        assert new["id"] != old["id"]
        assert "retention" in read(restored.readers[new["knowledge_provider"]["key"]])["excluded"]
        assert read(restored.readers[binding["key"]]) == prior
    finally:
        source.close()
        store.close()


class DescribeFixture:
    def __init__(self):
        self.contexts = []

    async def sample(self, binding, body, call_id):
        self.contexts.append(deepcopy(body["messages"]))
        results = [json.loads(m["content"]) for m in body["messages"] if m["role"] == "tool"]
        message = {"role": "assistant", "content": "Protocol fixture completed."}
        if len(results) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{"id": "describe", "type": "function",
                "function": {"name": "project_describe", "arguments": "{}"}}]}
        response = {"choices": [{"message": message}]}
        return response, {"call_id": call_id, "kind": "fixture", "response_digest": digest(response), "raw_trace_available": False}

    async def close(self):
        pass


async def test_live_cloud_device_tunnel_detects_upgrade_without_changing_user_request(tmp_path):
    settings = initialize(tmp_path)
    store = LessonStore(tmp_path / "lessons.sqlite")
    product = VersionedProduct(tmp_path / "device/project")
    model = DescribeFixture()
    app = create_app(tmp_path / "cloud", settings, model=model)
    base = app.state.releases.register_device_product("versioned", tools=product.model_tools(), system_prompt="Use current tools.",
        product_schema=3, tool_schema="describe/1", implementation_hash=digest("adapter"))

    async def catalog():
        return await app.state.engine.executions["device"].read_catalog(settings["device_id"])

    source = source_at(tmp_path / "source", store, MCPContractProvider(catalog),
        device_id=settings["device_id"], generation=product.generation)
    app.state.releases.register_lesson_source("adaptive", source, base_release=base["id"], prefetch=True)
    try:
        with ThreadServer(app) as cloud:
            settings["cloud_url"] = f"http://127.0.0.1:{cloud.port}"
            local = create_device_app(tmp_path / "device", settings, product=product)
            with ThreadServer(local):
                for _ in range(150):
                    if local.state.device.connected:
                        break
                    await asyncio.sleep(.02)
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    releases = []
                    for sequence in (1, 2):
                        with product.lock:
                            product.sequence = sequence
                        identity = str(uuid4())
                        request = {"run_id": identity, "idempotency_key": identity, "profile": "interactive",
                            "release": "adaptive", "prompt": "Describe the project as usual.", "target": {
                            "kind": "device", "device_id": settings["device_id"], "generation": product.generation,
                            "grant_id": product.grant(identity, True)}}
                        await client.request("POST", "/v1/runs", json=request)
                        receipt = (await client.wait(identity, 15))["receipt"]
                        assert receipt["termination"] == "completed", receipt
                        assert len(receipt["knowledge_receipts"]) == len(receipt["operation_receipts"]) == 1
                        releases.append(receipt["release_id"])
                        first_model = model.contexts[-2]
                        current = json.loads(first_model[-1]["content"])
                        assert current["current_documentation"]["project_describe"].endswith(f"{sequence}.")
                    assert releases[0] != releases[1]
                finally:
                    await client.close()
    finally:
        store.close()
