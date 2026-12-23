"""Fork one finalized persistent publication for an isolated learning episode.

The source is read-only. A later head must never replace the selected historical
decision; descendants and other private scopes are removed only in the new copy.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from .common import atomic_json, canonical, digest, transaction
from .experience import Scope
from .lesson_store import PUBLIC, LessonStore


def fork_publication(source: Path, destination: Path, scope: Scope, event_id: str, expected_decision: str):
    if source.resolve() == destination.resolve():
        raise ValueError("A training branch cannot overwrite its source")
    source_db = sqlite3.connect(source.resolve().as_uri() + '?mode=ro', uri=True)
    source_db.row_factory = sqlite3.Row
    key = canonical(scope.model_dump())
    try:
        row = source_db.execute('SELECT body,hash FROM decisions WHERE scope=? AND event_id=?', (key, event_id)).fetchone()
        if row is None:
            raise ValueError('Selected historical publication is absent')
        decision = json.loads(row['body'])
        if digest(decision) != row['hash'] or row['hash'] != expected_decision or 'run_id' in decision['snapshot']:
            raise ValueError('Fork needs the exact pinned persistent publication')
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also protects an existing episode from a failed resume.
        with destination.open('xb'):
            pass
        copy = sqlite3.connect(destination)
        try:
            source_db.backup(copy)
        finally:
            copy.close()
    finally:
        source_db.close()
    branch = LessonStore(destination)
    try:
        with transaction(branch.db):
            branch.db.execute('DELETE FROM versions WHERE scope!=? OR version>?', (key, decision['snapshot']['version']))
            for table in ('events', 'decisions'):
                branch.db.execute(f'DELETE FROM {table} WHERE scope!=? OR sequence>?', (key, decision['sequence']))
            branch.db.execute('DELETE FROM sources WHERE scope NOT IN (?,?) OR (scope=? AND sequence>?)',
                              (key, PUBLIC, key, decision['sequence']))
            branch.db.execute('DELETE FROM overrides')
            branch.db.execute("DELETE FROM validations WHERE hash NOT IN (SELECT json_extract(body,'$.validation_id') "
                              "FROM decisions WHERE json_extract(body,'$.validation_id') IS NOT NULL)")
            if branch.snapshot(scope) != decision['snapshot'] or branch.decision(scope, event_id) != decision:
                raise ValueError('Fork did not reconstruct the selected historical view')
            branch.event_history(scope, decision['sequence'])
        atomic_json(destination.with_suffix('.fork.json'), {'schema': 'lesson-publication-fork/1',
            'source': str(source), 'scope': scope.model_dump(), 'event_id': event_id,
            'decision_hash': expected_decision, 'snapshot_hash': digest(decision['snapshot']),
            'sequence': decision['sequence'], 'claim': 'Isolated historical branch; not a new validation or a new paid learning call.'})
    except BaseException:
        branch.close()
        raise
    return branch
