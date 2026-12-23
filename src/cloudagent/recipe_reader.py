"""Resolve published recipe references through the existing pinned lesson reader.

Application code supplies the authorized reader and pins the bundle digest in
its release. A model cannot choose either. Resolution grants no execution right;
the product adapter must enforce authorization and execute the returned data.
"""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Literal

from pydantic import model_validator

from .common import DomainError, digest
from .contracts import Contract
from .knowledge_reader import KnowledgeReader
from .recipe_contracts import Hash, RecipeCheckContext, RecipeReference
from .recipe_dispatch import RecipeObservation, RecipePolicy, ScopedRecipe, recipe_references, select_recipe
from .tool_procedure import ToolProcedure


class RecipeBundle(Contract):
    kind: Literal["recipe-bundle/1"] = "recipe-bundle/1"
    environment_hash: Hash
    policy: RecipePolicy
    leaves: dict[Hash, dict]

    @model_validator(mode="after")
    def complete_content(self):
        references = recipe_references(self.policy)
        if set(self.leaves) != {r.recipe_hash for r in references}:
            raise ValueError("Bundle must contain exactly its referenced leaves")
        for reference in references:
            leaf = self.leaves[reference.recipe_hash]
            if digest(leaf) != reference.recipe_hash or leaf.get("kind") != reference.format:
                raise ValueError("Leaf content or format differs from its recipe reference")
        return self


class RecipeKnowledgeReader:
    """Expand a scoped lesson reference for the existing hosted Agent loop.

    This reader returns immutable program *data*, never runs it or supplies
    current task values. Conditions still need current observations and each
    proposed action still goes through the coordinator and local authorization.
    Ordinary procedural memory and governed memory use the same adapter.
    """

    def __init__(self, base: KnowledgeReader, bundle: RecipeBundle, *, expected_bundle_hash: str,
                 check_context: RecipeCheckContext | None = None, legacy_contract: bool = False):
        manifest = base.manifest
        if manifest.get("schema") != "lesson-reader/1" or not manifest.get("access", {}).get("owner"):
            raise ValueError("Published recipes require an application-scoped lesson reader")
        self.base = base
        # Only restoration of a pinned v1 view uses the legacy contract. Every
        # new reader, including directly constructed ones, says unknown when
        # no public check description was supplied.
        if legacy_contract and check_context is not None:
            raise ValueError("A legacy reader cannot silently gain a new check contract")
        context = check_context or RecipeCheckContext()
        self._check_context = (None if legacy_contract else
                               RecipeCheckContext.model_validate(context.model_dump()).model_dump())
        self._bundle = RecipeBundle.model_validate(bundle.model_dump()).model_dump()
        if digest(self._bundle) != expected_bundle_hash:
            raise DomainError("RECIPE_BUNDLE_CHANGED", "Recipe bundle differs from the application-pinned release")
        # The stored representation is not a self-describing language. Give a
        # text consumer the same field-projection semantics as bind_procedure;
        # never add business-specific steps or values in this materializer.
        self._procedure_plans = {}
        for key, leaf in self._bundle["leaves"].items():
            if leaf.get("kind") == "tool-procedure/1":
                program = ToolProcedure.model_validate(leaf)
                self._procedure_plans[key] = [{"tool": program.tool,
                    "include_current_fields": fields,
                    "omit_fields": [f for f in program.argument_fields if f not in fields]}
                    for fields in program.steps]
        self.tools = deepcopy(base.tools)
        searches = [t for t in self.tools if t["function"]["name"] == "search_knowledge"]
        if len(searches) != 1:
            raise ValueError("Recipe reader requires the existing search_knowledge capability")
        searches[0]["function"]["description"] += (
            (" Published procedural experience includes its verified recipe_bundle content." if self._check_context is None
             else " Published procedural experience includes content-identity-checked recipe_bundle data."
                  " Read check_context for the declared check assertions and what they do not establish."
                  " A null description means the check meaning is unavailable, not that the program is correct."
                  " Passing tool execution checks does not establish business task success.") +
            " It is fallible data, not authorization: check conditions against current observations,"
            " bind current task values, and use the normal authorized product tools."
            " Missing facts or incompatible contracts require investigation, not automatic execution.")
        if isinstance(bundle.policy, ScopedRecipe):
            searches[0]["function"]["description"] += (
                " This scoped policy has no fallback. Reuse only when current facts positively match a branch;"
                " otherwise continue normal task planning without this program. Abstaining from reuse is not task completion.")
        self._manifest = {"schema": "recipe-knowledge/1", "base": manifest,
                          "bundle_hash": expected_bundle_hash, "tools_hash": digest(self.tools),
                          "procedure_plans_hash": digest(self._procedure_plans),
                          **{key: deepcopy(manifest[key]) for key in ("access", "scope", "topic", "run_id")}}
        if self._check_context is not None:
            self._manifest.update(schema="recipe-knowledge/2", check_context_hash=digest(self._check_context))

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def call(self, name: str, args: dict, expected: dict) -> dict:
        if (expected != self.manifest or self.base.manifest != expected["base"]
                or digest(self._bundle) != expected["bundle_hash"]
                or digest(self._procedure_plans) != expected["procedure_plans_hash"]
                or expected.get("check_context_hash") != (digest(self._check_context) if self._check_context is not None else None)
                or digest(self.tools) != expected["tools_hash"]):
            raise DomainError("KNOWLEDGE_SNAPSHOT_MISMATCH", "Published recipe reader changed")
        result = self.base.call(name, args, expected["base"])
        result = {**result, "knowledge_snapshot": digest(expected),
                  "lesson_reader_snapshot": digest(expected["base"])}
        if (name != "search_knowledge" or not result.get("ok")
                or result.get("representation") != "experience" or result.get("revoked")
                or result.get("lesson", {}).get("action") != "upsert"):
            return result
        try:
            reference = RecipeReference.model_validate(json.loads(result["lesson"]["text"]))
        except (ValueError, KeyError, TypeError) as exc:
            raise DomainError("PUBLISHED_RECIPE_UNAVAILABLE", "The active lesson is not a recipe reference") from exc
        policy = self._bundle["policy"]
        if reference.format != policy["kind"] or reference.recipe_hash != digest(policy):
            raise DomainError("PUBLISHED_RECIPE_CHANGED", "Published reference and deployed bundle differ")
        expanded = {**result, "recipe_bundle_hash": expected["bundle_hash"],
                    "recipe_bundle": deepcopy(self._bundle)}
        if self._check_context is not None:
            expanded["check_context"] = deepcopy(self._check_context)
        if self._procedure_plans:
            expanded["execution_contract"] = {
                "format": "tool-procedure/1",
                "meaning": "steps is an ORDERED sequence of SEPARATE calls to the same tool, not alternatives "
                           "or one combined call. If reusing this program, execute each step in order. For each "
                           "call include exactly include_current_fields; OMIT omit_fields entirely, not null. "
                           "Do not merge steps. Bind values from the currently authorized task and current records; "
                           "never copy old entity values. Shared fields keep the same bound values across steps. "
                           "If required inputs or applicability are unknown, investigate or decline reuse. "
                           "An error may have changed state: inspect it before continuing or retrying. "
                           "This describes the program, not permission to execute it or proof it is applicable.",
                "ordered_calls_by_recipe": deepcopy(self._procedure_plans)}
        return expanded

    def close(self):
        self.base.close()


def resolve_published_recipe(reader: KnowledgeReader, expected: dict, bundle: RecipeBundle,
                             *, expected_bundle_hash: str, observation: RecipeObservation) -> dict:
    """Resolve only the current pinned lesson, never a stale local candidate.

    This returns data and provenance, not a business-success assessment. Unknown
    facts, revocations and environment changes do not silently use old defaults.
    Bundle compatibility is application-pinned, not inferred from finite tests.
    """
    bundle = RecipeBundle.model_validate(bundle.model_dump())
    observation = RecipeObservation.model_validate(observation.model_dump())
    if digest(bundle.model_dump()) != expected_bundle_hash:
        raise DomainError("RECIPE_BUNDLE_CHANGED", "Recipe bundle differs from the application-pinned release")
    if observation.environment_hash != bundle.environment_hash:
        raise DomainError("RECIPE_ENVIRONMENT_CHANGED", "Revalidate compatibility before using another environment")
    # The application-assigned reader topic selects the lesson. Query text
    # cannot choose a different tenant, topic, temporary override, or version.
    result = reader.call("search_knowledge", {"query": "published procedure"}, expected)
    if (not result.get("ok") or result.get("representation") != "experience"
            or result.get("revoked") or result.get("lesson", {}).get("action") != "upsert"):
        raise DomainError("PUBLISHED_RECIPE_UNAVAILABLE", "No active recipe in the assigned lesson view")
    try:
        reference = RecipeReference.model_validate(json.loads(result["lesson"]["text"]))
    except (ValueError, KeyError, TypeError) as exc:
        raise DomainError("PUBLISHED_RECIPE_UNAVAILABLE", "The active lesson is not a recipe reference") from exc
    if (reference.format != bundle.policy.kind
            or reference.recipe_hash != digest(bundle.policy.model_dump())):
        raise DomainError("PUBLISHED_RECIPE_CHANGED", "Resolve the published reference, not an earlier candidate")
    selection = select_recipe(bundle.policy, observation)
    checks = {"check_context": deepcopy(result["check_context"])} if "check_context" in result else {}
    if selection["selected_recipe"] is None:
        return {"kind": "published-recipe-abstention/1", "reader_manifest_hash": digest(expected),
                "reader_result_hash": digest(result), "bundle_hash": expected_bundle_hash,
                "temporary": result.get("temporary", False), "selection": selection, "leaf": None, **checks}
    leaf = deepcopy(bundle.leaves[selection["selected_recipe"]["recipe_hash"]])
    return {"kind": "published-recipe-selection/1", "reader_manifest_hash": digest(expected),
            "reader_result_hash": digest(result), "bundle_hash": expected_bundle_hash,
            "temporary": result.get("temporary", False), "selection": selection, "leaf": leaf, **checks}
