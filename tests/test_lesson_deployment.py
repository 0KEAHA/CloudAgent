"""Live lesson selection and restart recovery; no model efficacy claims."""
import asyncio
import json
from uuid import uuid4

import pytest
from test_knowledge_reader import archive_file
from test_recipe_knowledge import RecipeConsumerFixture
from test_recipe_reader import bundle, publish
from test_workflow_product import seed

from cloudagent.client import CloudClient
from cloudagent.cloud import create_app
from cloudagent.common import DomainError, canonical, digest
from cloudagent.config import initialize
from cloudagent.contracts import RunRequest
from cloudagent.device import create_device_app
from cloudagent.experience import Scope
from cloudagent.knowledge_reader import FrozenKnowledgeReader, authorize_knowledge
from cloudagent.lesson_deployment import LessonReleaseSource, _put_immutable
from cloudagent.lesson_store import LessonStore
from cloudagent.long_memory import EvidenceArchive
from cloudagent.recipe_contracts import RecipeReference
from cloudagent.recipe_dispatch import ConditionalRecipe, RecipeObservation, ScopedRecipe, select_recipe
from cloudagent.recipe_reader import RecipeBundle
from cloudagent.runtime import Releases
from cloudagent.serving import ThreadServer
from cloudagent.tool_procedure import ToolProcedure
from cloudagent.workflow_contracts import workflow_tools
from cloudagent.workflow_product import WorkflowProduct


def source_at(root, store, scope, environment, generation=None, opened=None):
    def factory():
        if opened is not None:
            opened.append(True)
        return FrozenKnowledgeReader(EvidenceArchive(root / "archive.sqlite", "history", readonly=True))
    return LessonReleaseSource(root / "deployment", store, factory,
        scope=scope, topic="parser", owner="demo-user", environment_hash=environment, generation=generation)


def read_release(releases, manifest):
    binding = manifest["knowledge_provider"]
    return releases.readers[binding["key"]].call("search_knowledge", {"query": "procedure"}, binding["snapshot"])


def close_readers(releases):
    for reader in releases.readers.values():
        reader.close()
    for source in releases.lesson_sources.values():
        source.close()


class RestrictedWorkflowProduct(WorkflowProduct):
    """A reduced real MCP catalog: fallback to the default release must fail."""
    @staticmethod
    def model_tools():
        return [t for t in workflow_tools() if t["function"]["name"] in {"workflow_update", "workflow_delete"}]


def configured_app(directory, settings, source, custom_product, **kwargs):
    if not custom_product:
        return create_app(directory, settings, lesson_sources={"live-experience": source}, **kwargs)
    app = create_app(directory, settings, **kwargs)
    base = app.state.releases.register_device_product("limited-workbench",
        tools=RestrictedWorkflowProduct.model_tools(), system_prompt="Use the assigned local record capabilities.",
        product_schema=4, tool_schema="limited-workflow/1", implementation_hash=digest("limited-workflow-test/1"))
    app.state.releases.register_lesson_source("live-experience", source, base_release=base["id"], prefetch=True)
    return app


def test_source_pins_product_id_despite_alias_move_and_failed_install_cleans_up(tmp_path):
    archive_file(tmp_path / "archive.sqlite")
    store = LessonStore(tmp_path / "lessons.sqlite")
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    source = source_at(tmp_path, store, scope, artifact.environment_hash)
    releases = Releases()
    before = (set(releases.items), set(releases.aliases), set(releases.readers))
    try:
        with pytest.raises(ValueError, match="does not support"):
            releases.register_lesson_source("custom", source, base_release="procedure", prefetch=True)
        assert "custom" not in releases.lesson_sources and "custom" not in releases.lesson_source_options
        assert (set(releases.items), set(releases.aliases), set(releases.readers)) == before
        # The supplied source still belongs to the caller and can be reused.
        releases.register_lesson_source("custom", source, base_release="workflow", prefetch=True)
        original = releases.resolve("custom")
        releases.aliases["workflow"] = releases.aliases["v3"]
        source.register_bundle(artifact)
        publish(store, scope, "new", artifact.policy)
        changed = releases.resolve("custom")
        assert changed["id"] != original["id"]
        assert changed["tool_schema"] == original["tool_schema"] == "workflow-tools/1"
        assert changed["knowledge_prefetch"] == original["knowledge_prefetch"]
        # Identical lesson bytes do not authorize reusing a cached view with a
        # different consumer configuration, even inside this trusted process.
        releases.lesson_source_options["custom"]["prefetch"] = False
        with pytest.raises(DomainError, match="consumption contract"):
            releases.resolve("custom")
    finally:
        close_readers(releases)
        store.close()


def test_latest_publication_once_scope_and_old_release_survive_restart(tmp_path):
    archive_file(tmp_path / "archive.sqlite")
    store = LessonStore(tmp_path / "lessons.sqlite")
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    opened = []
    source = source_at(tmp_path, store, scope, artifact.environment_hash, "device-generation", opened)
    releases = Releases(lesson_sources={"team-memory": source})
    try:
        empty = releases.resolve("team-memory")
        source.register_bundle(artifact)
        assert releases.resolve("team-memory")["id"] == empty["id"]  # staging is not activation
        publish(store, scope, "first", artifact.policy)
        first = releases.resolve("team-memory")
        assert read_release(releases, first)["recipe_bundle"] == artifact.model_dump()
        changed_policy = artifact.policy.model_copy(update={"branches": []})
        changed = RecipeBundle(environment_hash=artifact.environment_hash, policy=changed_policy,
            leaves={changed_policy.fallback.recipe_hash: artifact.leaves[changed_policy.fallback.recipe_hash]})
        source.register_bundle(changed)
        publish(store, scope, "once", changed.policy, duration="once", run_id="special")
        special = releases.resolve("team-memory", run_id="special")
        assert read_release(releases, special)["temporary"]
        assert read_release(releases, special)["recipe_bundle"] == changed.model_dump()
        assert releases.resolve("team-memory", run_id="other")["id"] == first["id"]
        with pytest.raises(DomainError, match="another owner or run"):
            authorize_knowledge(special, "demo-user", {"run_id": "other", "target": {
                "kind": "device", "generation": "device-generation"}})
        publish(store, scope, "second", changed.policy)
        second = releases.resolve("team-memory")
        assert second["id"] != first["id"] and second["runtime_build"] == first["runtime_build"]
        assert read_release(releases, releases.resolve(first["id"]))["recipe_bundle"] == artifact.model_dump()
        assert len(opened) == 1  # Neither publication nor new runs rescan the complete history.
    finally:
        close_readers(releases)
        store.close()
    store = LessonStore(tmp_path / "lessons.sqlite")
    restored = Releases(lesson_sources={"team-memory": source_at(tmp_path, store, scope,
        artifact.environment_hash, "device-generation")})
    try:
        assert restored.resolve("team-memory")["id"] == second["id"]
        assert read_release(restored, restored.resolve(first["id"]))["recipe_bundle"] == artifact.model_dump()
        assert read_release(restored, restored.resolve(special["id"]))["temporary"]
        publish(store, scope, "revoke", changed.policy, action="revoke")
        revoked = restored.resolve("team-memory")
        assert read_release(restored, revoked)["revoked"]
        assert "recipe_bundle" not in read_release(restored, revoked)
        assert read_release(restored, restored.resolve(first["id"]))["recipe_bundle"] == artifact.model_dump()
    finally:
        close_readers(restored)
        store.close()


def test_missing_artifact_and_corrupt_view_do_not_fall_back_to_stale_publication(tmp_path):
    archive_file(tmp_path / "archive.sqlite")
    store = LessonStore(tmp_path / "lessons.sqlite")
    scope, artifact = Scope(tenant="org", user="user", project="project"), bundle()
    source = source_at(tmp_path, store, scope, artifact.environment_hash)
    releases = Releases(lesson_sources={"team-memory": source})
    try:
        publish(store, scope, "unstaged", artifact.policy)
        with pytest.raises(DomainError) as error:
            releases.resolve("team-memory")
        assert error.value.code == "PUBLISHED_RECIPE_UNAVAILABLE"
        source.register_bundle(artifact)
        active = releases.resolve("team-memory")
        view_id = active["knowledge_provider"]["key"].split("@", 1)[1]
        path = source.directory / "views" / (view_id + ".json")
        original = json.loads(path.read_text())
        with pytest.raises(DomainError, match="already differs"):
            _put_immutable(path, {**original, "schema": "corrupt"})
        assert json.loads(path.read_text()) == original
        path.write_text(canonical({**original, "schema": "corrupt"}))
        with pytest.raises(DomainError, match="content identity"):
            for _, reader in source.restore():
                reader.close()
    finally:
        close_readers(releases)
        store.close()


def test_live_source_materializes_and_restores_a_policy_without_fallback(tmp_path):
    archive_file(tmp_path / "archive.sqlite")
    store = LessonStore(tmp_path / "lessons.sqlite")
    scope, original = Scope(tenant="org", user="user", project="project"), bundle()
    branch = original.policy.branches[0]
    artifact = RecipeBundle(environment_hash=original.environment_hash,
        policy=ScopedRecipe(observer_hash=original.policy.observer_hash, branches=[branch]),
        leaves={branch.recipe.recipe_hash: original.leaves[branch.recipe.recipe_hash]})
    source = source_at(tmp_path, store, scope, artifact.environment_hash)
    source.register_bundle(artifact)
    publish(store, scope, "scoped-publication", artifact.policy)
    releases = Releases(lesson_sources={"scoped-memory": source})
    try:
        admitted = releases.resolve("scoped-memory")
        assert read_release(releases, admitted)["recipe_bundle"] == artifact.model_dump()
        catalog = releases.readers[admitted["knowledge_provider"]["key"]].tools
        description = next(t["function"]["description"] for t in catalog
                           if t["function"]["name"] == "search_knowledge")
        assert "no fallback" in description
    finally:
        close_readers(releases)
        store.close()
    store = LessonStore(tmp_path / "lessons.sqlite")
    releases = Releases(lesson_sources={"scoped-memory": source_at(tmp_path, store, scope, artifact.environment_hash)})
    try:
        assert releases.resolve("scoped-memory") == admitted
        restored = RecipeBundle.model_validate(read_release(releases, admitted)["recipe_bundle"])
        result = select_recipe(restored.policy, RecipeObservation(input_hash=digest("different input"),
            environment_hash=restored.environment_hash, observer_hash=restored.policy.observer_hash,
            values={"grammar": "unsupported"}))
        assert result["kind"] == "recipe-abstention/1" and result["selected_recipe"] is None
    finally:
        close_readers(releases)
        store.close()


def program(tool):
    fields = ["record", "expected_revision"] if tool == "workflow_update" else ["id", "expected_revision"]
    schema = next(t["function"]["parameters"] for t in workflow_tools() if t["function"]["name"] == tool)
    procedure = ToolProcedure(tool=tool, schema_hash=digest(schema), argument_fields=fields,
        shared_fields=["expected_revision"], steps=[fields])
    reference = RecipeReference(format=procedure.kind, recipe_hash=digest(procedure.model_dump()))
    return RecipeBundle(environment_hash=digest("workflow-deployment-test/1"),
        policy=ConditionalRecipe(observer_hash=digest("explicit-fixture/1"), fallback=reference),
        leaves={reference.recipe_hash: procedure.model_dump()})


async def run_session(app, settings, core, bundle, arguments, *, wait=True):
    client = CloudClient(settings["cloud_url"], settings["user_token"])
    try:
        session = await client.request("POST", "/v1/sessions", json={"release": "live-experience",
            "session_id": str(uuid4()), "device_id": settings["device_id"], "generation": core.generation})
        identity = uuid4()
        observation = RecipeObservation(input_hash=digest(arguments), environment_hash=bundle.environment_hash,
            observer_hash=bundle.policy.observer_hash, values={})
        request = RunRequest(run_id=identity, idempotency_key=str(identity), profile="interactive",
            session_id=session["session_id"],  # no explicit release: follow the logical session selector
            prompt=canonical({"arguments": arguments, "observation": observation.model_dump()}),
            target={"kind": "device", "device_id": settings["device_id"], "generation": core.generation,
                    "grant_id": core.grant(str(identity), True)})
        admitted = await client.http.post("/v1/runs", json=request.model_dump(mode="json", exclude={"release"}))
        assert admitted.status_code in (200, 201), admitted.text
        if not wait:
            return app.state.store.load(str(identity)), None
        receipt = (await client.wait(str(identity), 20))["receipt"]
        assert receipt["termination"] == "completed", receipt
        assert not receipt["raw_trace_candidate"]
        doc = app.state.store.load(str(identity))
        assert len(receipt["knowledge_receipts"]) == 1
        return doc, receipt
    finally:
        await client.close()


async def connected(device):
    for _ in range(100):
        if device.connected:
            return
        await asyncio.sleep(.05)
    raise AssertionError("Local device did not connect")


@pytest.mark.parametrize("custom_product", [False, True])
async def test_live_publication_during_run_and_new_session_after_cloud_restart(tmp_path, custom_product):
    settings, initial = initialize(tmp_path), seed()
    archive_file(tmp_path / "archive.sqlite")
    scope = Scope(tenant="org", user="operator", project=initial.project_id)
    first_program, second_program = program("workflow_update"), program("workflow_delete")
    store = LessonStore(tmp_path / "lessons.sqlite")
    product_type = RestrictedWorkflowProduct if custom_product else WorkflowProduct
    core = product_type(tmp_path / "local/project", initial)
    source = source_at(tmp_path, store, scope, first_program.environment_hash, core.generation)
    source.register_bundle(first_program)
    publish(store, scope, "initial", first_program.policy)

    class PublishWhileRunning(RecipeConsumerFixture):
        async def sample(self, binding, body, call_id):
            response = await super().sample(binding, body, call_id)
            if len(self.requests) == 1:
                source.register_bundle(second_program)
                publish(store, scope, "during-run", second_program.policy)
            return response

    app = configured_app(tmp_path / "cloud", settings, source, custom_product, model=PublishWhileRunning())
    try:
        with ThreadServer(app) as cloud:
            port = cloud.port
            settings["cloud_url"] = f"http://127.0.0.1:{port}"
            local = create_device_app(tmp_path / "local", settings, product=core)
            with ThreadServer(local):
                await connected(local.state.device)
                task = next(r for r in initial.model_dump(mode="json")["records"] if r["id"] == "job")
                old_doc, first_receipt = await run_session(app, settings, core, first_program,
                    {"record": {**task, "status": "in_progress"}, "expected_revision": 0})
                assert core.inspect()["revision"] == 1
                assert read_release(app.state.releases, old_doc["release"])["recipe_bundle"] == first_program.model_dump()
                assert len(first_receipt["operation_receipts"]) == 1
                if custom_product:
                    assert old_doc["release"]["tool_schema"] == "limited-workflow/1"
                    assert old_doc["release"]["knowledge_prefetch"]["name"] == "search_knowledge"
                    assert old_doc["release"]["execution_targets"] == ["device"]
                    assert first_receipt["call_count"] == 2  # No model call is used to request prefetch.
    finally:
        store.close()

    # New service, source, journal connection, local product and model objects.
    store = LessonStore(tmp_path / "lessons.sqlite")
    core = product_type(tmp_path / "local/project", initial, create=False)
    source = source_at(tmp_path, store, scope, first_program.environment_hash, core.generation)
    restarted = configured_app(tmp_path / "cloud", settings, source, custom_product, model=RecipeConsumerFixture())
    try:
        assert restarted.state.releases.resolve(old_doc["release"]["id"]) == old_doc["release"]
        with ThreadServer(restarted, port=port):
            local = create_device_app(tmp_path / "local", settings, product=core)
            with ThreadServer(local):
                await connected(local.state.device)
                new_doc, second_receipt = await run_session(restarted, settings, core, second_program,
                    {"id": "unlinked", "expected_revision": 1})
                assert new_doc["release"]["id"] != old_doc["release"]["id"]
                assert new_doc["release"]["runtime_build"] == old_doc["release"]["runtime_build"]
                assert len(second_receipt["operation_receipts"]) == 1 and core.inspect()["revision"] == 2
                assert "unlinked" not in {r["id"] for r in core.inspect()["workflow"]["records"]}
                publish(store, scope, "revocation", second_program.policy, action="revoke")
                _, third_receipt = await run_session(restarted, settings, core, second_program,
                    {"id": "background", "expected_revision": 2})
                assert third_receipt["operation_receipts"] == [] and core.inspect()["revision"] == 2
    finally:
        store.close()


@pytest.mark.parametrize("custom_product", [False, True])
async def test_admitted_old_view_executes_after_restart_despite_new_publication(tmp_path, custom_product):
    settings, initial = initialize(tmp_path), seed()
    archive_file(tmp_path / "archive.sqlite")
    scope = Scope(tenant="org", user="operator", project=initial.project_id)
    old, new = program("workflow_update"), program("workflow_delete")
    store = LessonStore(tmp_path / "lessons.sqlite")
    product_type = RestrictedWorkflowProduct if custom_product else WorkflowProduct
    core = product_type(tmp_path / "local/project", initial)
    source = source_at(tmp_path, store, scope, old.environment_hash, core.generation)
    source.register_bundle(old)
    publish(store, scope, "first", old.policy)
    dormant = configured_app(tmp_path / "cloud", settings, source, custom_product,
                             run_scheduler=False, model=RecipeConsumerFixture())
    try:
        with ThreadServer(dormant) as server:
            port = server.port
            settings["cloud_url"] = f"http://127.0.0.1:{port}"
            task = next(r for r in initial.model_dump(mode="json")["records"] if r["id"] == "job")
            queued, _ = await run_session(dormant, settings, core, old,
                {"record": {**task, "status": "in_progress"}, "expected_revision": 0}, wait=False)
            assert queued["state"] == "QUEUED" and queued["call_count"] == 0
            source.register_bundle(new)
            publish(store, scope, "next-version", new.policy)
            assert core.inspect()["revision"] == 0
    finally:
        core.close()
        store.close()
    store = LessonStore(tmp_path / "lessons.sqlite")
    core = product_type(tmp_path / "local/project", initial, create=False)
    source = source_at(tmp_path, store, scope, old.environment_hash, core.generation)
    resumed = configured_app(tmp_path / "cloud", settings, source, custom_product, model=RecipeConsumerFixture())
    try:
        with ThreadServer(resumed, port=port):
            local = create_device_app(tmp_path / "local", settings, product=core)
            with ThreadServer(local):
                await connected(local.state.device)
                client = CloudClient(settings["cloud_url"], settings["user_token"])
                try:
                    result = await client.wait(queued["id"], 20)
                    assert result["receipt"]["termination"] == "completed", result
                    assert core.inspect()["revision"] == 1
                    recovered = resumed.state.store.load(queued["id"])
                    assert recovered["release"] == queued["release"]
                    assert read_release(resumed.state.releases, recovered["release"])["recipe_bundle"] == old.model_dump()
                    assert read_release(resumed.state.releases,
                        resumed.state.releases.resolve("live-experience"))["recipe_bundle"] == new.model_dump()
                    # A retry after the publication change must return the same admitted run.
                    repeated = await client.http.post("/v1/runs", json=queued["request"])
                    assert repeated.status_code == 200, repeated.text
                    assert resumed.state.store.load(queued["id"])["release"] == queued["release"]
                finally:
                    await client.close()
    finally:
        store.close()
