"""Consume sealed interactive runs into application-verified experience updates.

The product adapter supplies observations and business checks, never a generic
`completed == passed` conversion. No model call, product action or training runs
here. One scheduler owns the control database; publication retries use the
existing lesson journal. A failing event is retained and stops this subscription.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace

from .common import digest
from .lesson_deployment import LessonReleaseSource, _put_immutable
from .recipe_contracts import RecipeCheckDescription
from .recipe_scope import ScopeExample
from .scope_learning import apply_scope_feedback
from .store import RunStore

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunFeedbackSubscription:
    source: LessonReleaseSource
    leaf: dict
    feature_names: list[str]
    check_description: RecipeCheckDescription
    adapter_hash: str
    # None means this product/task is not supported. Errors remain retryable;
    # never return None merely because a receipt is temporarily unavailable.
    observe: Callable[[dict], list[ScopeExample] | None]
    # Must check current source scope, goal, pre-action facts, exact executed
    # program, environment and business outcome against retained receipts.
    verify: Callable[[dict, ScopeExample], None]


class RunFeedbackWorker:
    def __init__(self, store: RunStore, name: str, subscription: RunFeedbackSubscription):
        subscription = replace(subscription, leaf=deepcopy(subscription.leaf),
                               feature_names=list(subscription.feature_names),
                               check_description=subscription.check_description.model_copy(deep=True))
        self.store, self.subscription = store, subscription
        self.lock = threading.Lock()
        source = subscription.source
        if not name or len(subscription.adapter_hash) != 64 or any(
                c not in "0123456789abcdef" for c in subscription.adapter_hash):
            raise ValueError("Name the subscription and pin its adapter")
        self.directory = source.directory / "run-feedback" / digest(name)
        self.binding = {"schema": "run-feedback-binding/1", "name": name, "owner": source.owner,
            "scope": source.scope.model_dump(), "topic": source.topic, "environment_hash": source.environment_hash,
            "leaf_hash": digest(subscription.leaf), "feature_names": sorted(subscription.feature_names),
            "check_description": subscription.check_description.model_dump(), "adapter_hash": subscription.adapter_hash}
        _put_immutable(self.directory / "binding.json", self.binding)
        self.cursor_key = "run-feedback/" + digest(self.binding)
        self.last_error = None

    def status(self, run: dict) -> dict | None:
        """Task completion and experience activation are separate acknowledgements."""
        if run["owner"] != self.subscription.source.owner:
            return None
        if run["state"] != "SEALED":
            return {"state": "awaiting_completion"}
        receipt = run["receipt"]
        sequence = receipt["event_cursor"]
        path = self.directory / str(sequence) / "done.json"
        if not path.exists():
            return {"state": "pending", "subscription_needs_reconciliation": self.last_error is not None}
        done = json.loads(path.read_text())
        binding = {"subscription_hash": digest(self.binding), "run_id": run["id"],
                   "receipt_hash": digest(receipt), "sequence": sequence}
        if done["binding"] != binding:
            raise ValueError("Retained completion belongs to another receipt")
        if done["skip"]:
            return {"state": "skipped", "reason": done["skip"]}
        decision = done["decision"]
        return {"state": "unchanged" if decision["proposal"]["action"] == "ignore" else "published",
                "action": decision["proposal"]["action"], "version": decision["snapshot"]["version"]}

    def drain(self, limit=20):
        with self.lock:
            return self._drain(limit)

    def _drain(self, limit):
        sub = self.subscription
        processed = []
        after = int(self.store.get_config(self.cursor_key) or "0")
        for item in self.store.sealed_after(sub.source.owner, after, limit):
            sequence, run = item["sequence"], item["run"]
            receipt = run.get("receipt", {})
            if receipt.get("event_cursor") != sequence or receipt.get("run_id") != run["id"]:
                raise ValueError("Sealed event and receipt identity differ")
            directory = self.directory / str(sequence)
            binding = {"subscription_hash": digest(self.binding), "run_id": run["id"],
                       "receipt_hash": digest(receipt), "sequence": sequence}
            done_path = directory / "done.json"
            if done_path.exists():
                done = json.loads(done_path.read_text())
                if done["binding"] != binding:
                    raise ValueError("Retained completion belongs to another receipt")
            else:
                pending = directory / "feedback.json"
                if pending.exists():
                    retained = json.loads(pending.read_text())
                    if retained["binding"] != binding:
                        raise ValueError("Retained feedback belongs to another receipt")
                    rows = [ScopeExample.model_validate(e) for e in retained["examples"]]
                    skip = retained["skip"]
                else:
                    skip = ("not_interactive" if run["request"]["profile"] != "interactive" else
                            "not_completed" if receipt.get("termination") != "completed" else None)
                    observed = None if skip else sub.observe(deepcopy(run))
                    if observed is None:
                        rows, skip = [], skip or "unsupported_product_or_task"
                    else:
                        if not observed:
                            raise ValueError("Use None for unsupported work; empty feedback is ambiguous")
                        rows = [ScopeExample.model_validate(e.model_dump()) for e in observed]
                    _put_immutable(pending, {"binding": binding, "skip": skip,
                                            "examples": [e.model_dump() for e in rows]})
                decision = None
                if rows:
                    decision = apply_scope_feedback(sub.source,
                        "sealed-run/" + digest(binding), rows, leaf=sub.leaf, feature_names=sub.feature_names,
                        verifier_hash=sub.adapter_hash, check_description=sub.check_description,
                        verify_example=lambda e: sub.verify(deepcopy(run), e))
                done = {"binding": binding, "skip": skip, "decision": decision}
                _put_immutable(done_path, done)
            # A crash before this checkpoint repeats the same publication ID;
            # a crash after it resumes at the next sealed event. No re-execution.
            self.store.set_config(self.cursor_key, str(sequence))
            processed.append(done)
        return processed

    async def serve(self):
        while True:
            try:
                operation = asyncio.create_task(asyncio.to_thread(self.drain))
                try:
                    await asyncio.shield(operation)
                except asyncio.CancelledError:
                    # A Python thread cannot be cancelled halfway through a
                    # publication. Join it before the service closes its stores.
                    await asyncio.gather(operation, return_exceptions=True)
                    raise
                self.last_error = None
            except Exception as exc:
                # One bad event cannot interrupt interactive execution or be
                # silently discarded. No automatic relabel/rebase on retry.
                error = {"type": type(exc).__name__, "message": str(exc)}
                if error != self.last_error:
                    log.exception("Experience feedback subscription requires reconciliation")
                self.last_error = error
            await asyncio.sleep(.25 if self.last_error is None else 5)
