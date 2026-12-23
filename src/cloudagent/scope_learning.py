"""Connect verified execution feedback to the existing lesson publication path.

Trusted application API, not an LLM tool. The supplied verifier must resolve the
receipt and check its program, input, observation and outcome bindings. Hashes
alone do not establish these facts. This updater learns exact observed scope
for ONE fixed program/check/observer; it does not discover features or consent.
"""
from __future__ import annotations

import json
from collections.abc import Callable

from .common import DomainError, canonical, digest
from .lesson_deployment import LessonReleaseSource, _put_immutable
from .lesson_store import LessonProposal
from .recipe_contracts import RecipeCheckDescription, RecipeReference
from .recipe_dispatch import ScopedRecipe, select_recipe
from .recipe_reader import RecipeBundle
from .recipe_scope import ScopeExample, propose_observed_scope


def apply_scope_feedback(source: LessonReleaseSource, event_id: str, feedback: list[ScopeExample], *,
                         leaf: dict, feature_names: list[str], verifier_hash: str,
                         check_description: RecipeCheckDescription,
                         verify_example: Callable[[ScopeExample], None]) -> dict:
    """Verify, retain, propose, stage, validate and commit one feedback batch.

    Retry the same event and inputs after interruption. A changed parent requires
    reconciliation, never an automatic rebase. Published readers keep their old
    snapshot; only new sessions see this update. No product operation runs here.
    Ordinary procedural memory can use the same updater.
    """
    feedback = [ScopeExample.model_validate(e.model_dump()) for e in feedback]
    if not feedback:
        raise ValueError("Feedback must contain checked executions")
    reference = RecipeReference(format=leaf["kind"], recipe_hash=digest(leaf))
    # Validate the batch, including environments, vocabulary and program binds,
    # before asking an adapter to resolve its retained execution evidence.
    propose_observed_scope(reference, feedback, feature_names=feature_names)
    first = feedback[0]
    check_description = RecipeCheckDescription.model_validate(check_description.model_dump())
    if check_description.contract_hash != first.check_contract_hash:
        raise ValueError("Public check meaning must bind the executed check contract")
    if first.observation.environment_hash != source.environment_hash:
        raise DomainError("RECIPE_ENVIRONMENT_CHANGED", "Feedback belongs to another deployment")
    if len(verifier_hash) != 64 or any(c not in "0123456789abcdef" for c in verifier_hash):
        raise ValueError("Pin the application verifier implementation")
    binding = {"schema": "scope-learning-binding/1", "recipe": reference.model_dump(),
               "feature_names": sorted(feature_names), "verifier_hash": verifier_hash,
               "check_contract_hash": first.check_contract_hash,
               "check_description": check_description.model_dump(),
               "observer_hash": first.observation.observer_hash,
               "environment_hash": source.environment_hash}
    directory = source.directory / "scope-learning"
    with source.lock:
        for example in feedback:
            before_verification = example.model_dump()
            result = verify_example(example)  # Raise on unavailable, foreign or forged evidence.
            if result is not None or example.model_dump() != before_verification:
                raise ValueError("Verifier must raise on failure and cannot rewrite feedback")
        _put_immutable(directory / "binding.json", binding)
        artifact = {"schema": "scope-feedback/1", "binding_hash": digest(binding),
                    "examples": [e.model_dump() for e in feedback]}
        artifact_hash = digest(artifact)
        _put_immutable(directory / "feedback" / (artifact_hash + ".json"), artifact)
        event = source.store.append_event(source.scope, event_id, source.topic,
            "Application-verified execution feedback for empirical scope update: " + artifact_hash,
            kind="feedback", artifact_digest=artifact_hash)
        prefix = source.store.event_history(source.scope, event["sequence"])
        examples = []
        for previous in prefix["events"]:
            if previous["topic"] != source.topic:
                continue
            key = previous.get("artifact_digest")
            if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
                raise DomainError("SCOPE_FEEDBACK_UNAVAILABLE", "Topic contains feedback from another updater")
            path = directory / "feedback" / (key + ".json")
            if not path.is_file():
                raise DomainError("SCOPE_FEEDBACK_UNAVAILABLE", "Retain all admitted feedback artifacts")
            value = json.loads(path.read_text())
            if digest(value) != key or value.get("binding_hash") != digest(binding):
                raise DomainError("SCOPE_FEEDBACK_CHANGED", "Retained feedback or its verifier binding changed")
            examples.extend(ScopeExample.model_validate(e) for e in value["examples"])
        candidate = propose_observed_scope(reference, examples, feature_names=feature_names)
        if candidate["reason"] == "representation_capacity_exceeded":
            raise DomainError("SCOPE_CAPACITY_EXCEEDED", "Keep the pending feedback; change representation explicitly")
        plan_path = directory / "updates" / (digest(event_id) + ".json")
        retained = json.loads(plan_path.read_text()) if plan_path.exists() else None
        parent = retained["parent"] if retained else source.store.snapshot(source.scope)
        plan = {"schema": "scope-learning-update/1", "binding_hash": digest(binding),
                "event_hash": digest(event), "prefix_hash": digest(prefix),
                "parent": parent, "candidate": candidate}
        _put_immutable(plan_path, plan)
        old = parent["lessons"].get(source.topic)
        policy = candidate["candidate_policy"]
        text = ""
        if policy is not None:
            bundle = RecipeBundle(environment_hash=source.environment_hash,
                policy=ScopedRecipe.model_validate(policy), leaves={reference.recipe_hash: leaf})
            text = canonical(RecipeReference(format=bundle.policy.kind, recipe_hash=digest(policy)).model_dump())
            source.register_bundle(bundle)  # Durable bytes before journal activation.
            action = "ignore" if old and old["text"] == text else "upsert"
        else:
            # Conflicting executions can remove the final admitted context.
            # Keeping the previous policy active would ignore negative feedback.
            action = "revoke" if old else "ignore"
        proposal = LessonProposal(action=action, duration="persistent", text=text,
            references=[{"source_id": event["id"], "source_hash": digest(event["text"]), "quote": event["text"]}])
        decisions = []
        for example in examples:
            selection = select_recipe(bundle.policy, example.observation) if policy else None
            admitted = selection is not None and selection["selected_recipe"] is not None
            if admitted and example.outcome == "failed":
                raise ValueError("Candidate admits an observed failing context")
            decisions.append({"example_hash": digest(example.model_dump()), "admitted": admitted})
        validation = None
        if action != "ignore":
            validation = source.store.record_validation(event_hash=digest(event),
                candidate_hash=digest(proposal.model_dump()), parent_hash=digest(parent), disposition="accept",
                evidence={"schema": "empirical-scope-validation/2", "plan_hash": digest(plan),
                    "prefix_hash": digest(prefix), "candidate_hash": digest(candidate), "decisions": decisions,
                    "policy_hash": digest(policy) if policy else None,
                    "environment_hash": source.environment_hash,
                    "check_contract_hash": first.check_contract_hash,
                    "check_description": check_description.model_dump(),
                    "verification": "Exact observed combinations; failed/conflicting combinations withheld.",
                    "limits": "Finite check outcomes, not inferred business completeness or authorization."})
        # The journal enforces immutable retry identity, parent CAS and event
        # ordering. An interrupted commit is retried without rerunning effects.
        return source.store.apply(source.scope, event_id, proposal,
            expected_parent=digest(parent), governed=True, validation_id=validation)
