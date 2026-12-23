"""Immutable scoped feedback prefix over any deployed knowledge representation.

Every strategy retains the same raw-feedback capability. This adapter does not
classify feedback, choose what to remember, or inject evaluator-owned labels.
"""
from __future__ import annotations

from copy import deepcopy

from .common import DomainError, digest
from .experience import Scope
from .lesson_store import FeedbackControl

FEEDBACK_TOOL = {"type": "function", "function": {
    "name": "read_feedback", "description": "Read the complete available feedback event prefix for this "
    "authorized project. Events include corrections and controls; their stated applicability matters. "
    "The ingestion cutoff excludes future events. Original archive order is not this feedback clock.",
    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}


def active_controls(prefix, topic, case_id):
    """Only trusted explicit controls affect visibility; prose never grants it."""
    revoked, once = None, None
    for event in prefix["events"]:
        if event["topic"] != topic or "control" not in event:
            continue
        control = FeedbackControl.model_validate(event["control"])
        if control.action == "revoke":
            revoked = event
        elif control.target_case == case_id:
            once = event
    return deepcopy([event for event in (revoked, once) if event is not None])


class FeedbackKnowledgeReader:
    def __init__(self, base, prefix: dict, *, scope: Scope, owner: str,
                 run_id: str | None = None, generation: str | None = None,
                 topic: str | None = None, case_id: str | None = None):
        if not owner or prefix.get("schema") != "lesson-event-prefix/1" or prefix.get("scope") != scope.model_dump():
            raise ValueError("Feedback needs an authenticated owner and matching scoped prefix")
        events = prefix.get("events")
        if (not isinstance(events, list) or type(prefix.get("through")) is not int or prefix["through"] != len(events)
                or any(e.get("sequence") != i or e.get("scope") != scope.model_dump() for i, e in enumerate(events, 1))
                or len({e["id"] for e in events}) != len(events)):
            raise ValueError("Feedback prefix is not complete, ordered and unique")
        access = {"owner": owner, "project": scope.project, "run_id": run_id, "generation": generation}
        inner = base.manifest.get("access")
        if inner is not None and any(value is not None and access.get(key) != value for key, value in inner.items()):
            raise ValueError("Outer feedback must not widen or replace the inner reader authorization")
        controls = [FeedbackControl.model_validate(e['control']) for e in events if 'control' in e]
        if controls and not topic:
            raise ValueError("Controlled feedback requires an application-assigned workflow topic")
        if any(c.action == 'once' for c in controls) and not (case_id and run_id):
            raise ValueError("A feedback prefix with one-off controls requires an immutable case and run binding")
        self.base, self._prefix = base, deepcopy(prefix)
        self._controls = active_controls(prefix, topic, case_id)
        self.tools = [*deepcopy(base.tools), deepcopy(FEEDBACK_TOOL)]
        names = [t["function"]["name"] for t in self.tools]
        if len(names) != len(set(names)):
            raise ValueError("Feedback capability cannot shadow another knowledge tool")
        self._manifest = {"schema": "feedback-knowledge/1", "base": base.manifest,
                          "event_prefix": digest(prefix), "scope": scope.model_dump(),
                          "through": prefix["through"], "access": access,
                          "topic": topic, "case_id": case_id, "controls": digest(self._controls)}

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def call(self, name, args, expected):
        if (expected != self.manifest or self.base.manifest != expected["base"]
                or digest(self._prefix) != expected["event_prefix"] or digest(self._controls) != expected["controls"]):
            raise DomainError("KNOWLEDGE_SNAPSHOT_MISMATCH", "Pinned feedback or underlying knowledge differs")
        if name == "read_feedback":
            if args != {}:
                return {"ok": False, "error": {"code": "INVALID_FEEDBACK_QUERY", "message": "No scope or cutoff overrides are accepted."}}
            return {"ok": True, "representation": "feedback", "knowledge_snapshot": digest(expected),
                    "prefix": deepcopy(self._prefix), "active_controls": deepcopy(self._controls)}
        suppress = name == 'search_knowledge' and any(e['control']['action'] == 'revoke' for e in self._controls)
        if suppress:
            if not isinstance(args, dict) or set(args) != {'query'} or not isinstance(args['query'], str):
                return {"ok": False, "error": {"code": "INVALID_KNOWLEDGE_QUERY", "message": "Expected a query string."}}
            result = self.base.call('search_history', {**args, 'match_all': False, 'limit': 6}, expected['base'])
        else:
            result = self.base.call(name, args, expected["base"])
        return {**result, "knowledge_snapshot": digest(expected), "fallback_snapshot": digest(expected["base"]),
                "active_controls": deepcopy(self._controls), "memory_suppressed": suppress}

    def close(self):
        self.base.close()
