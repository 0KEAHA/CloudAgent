"""Scoped retrieval over independent published lessons, shared by A/baselines.

Ranking means textual relevance, not applicability or verification. A pinned
view cannot read future versions or topics outside the application's allow-list.
"""
from __future__ import annotations

import re
import sqlite3
import threading
from copy import deepcopy

from .common import DomainError, canonical, digest
from .experience import Scope
from .knowledge_reader import KnowledgeReader

SEARCH = {'type': 'function', 'function': {'name': 'search_experience',
    'description': 'Search independent persistent experience in the assigned scope. Relevance is not proof of applicability. Results are previews; page results or read_experience for the full record and provenance.',
    'parameters': {'type': 'object', 'properties': {'query': {'type': 'string'},
        'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 12}},
        'required': ['query'], 'additionalProperties': False}}}
READ = {'type': 'function', 'function': {'name': 'read_experience',
    'description': 'Read a complete experience record as paginated JSON text. Use topic from search results and follow next_page. Provenance does not certify claims; current task/authorization overrides old experience.',
    'parameters': {'type': 'object', 'properties': {'topic': {'type': 'string'},
        'page': {'type': 'integer', 'minimum': 0}}, 'required': ['topic', 'page'], 'additionalProperties': False}}}


class LessonCollectionReader:
    def __init__(self, base: KnowledgeReader, snapshot: dict, *, scope: Scope, owner: str,
                 topics: list[str] | None = None, run_id: str | None = None,
                 generation: str | None = None, page_size: int = 3, prefetch_record_bytes: int = 32768):
        if (not owner or snapshot.get('schema') != 'lesson-manifest/1'
                or snapshot.get('scope') != scope.model_dump() or snapshot.get('run_id') != run_id):
            raise ValueError('Collection scope/run must match the application binding')
        if type(page_size) is not int or not 1 <= page_size <= 12:
            raise ValueError('Page size must be 1–12; more results remain pageable')
        if type(prefetch_record_bytes) is not int or not 0 <= prefetch_record_bytes <= 65536:
            raise ValueError('Whole-collection prefetch has an explicit 0–64 KiB record budget')
        self.base, self._snapshot = base, deepcopy(snapshot)
        self.lock = threading.RLock()
        available = set(snapshot['lessons']) | set(snapshot['tombstones']) | set(snapshot.get('overrides', {}))
        if topics is not None and (len(set(topics)) != len(topics) or not set(topics).issubset(available)):
            raise ValueError('Topic allow-list must refer to this snapshot')
        self._topics = frozenset(available if topics is None else topics)
        self._manifest = {'schema': 'lesson-collection/1', 'base': base.manifest,
            'lesson_manifest': digest(snapshot), 'scope': scope.model_dump(), 'run_id': run_id,
            'topics_hash': digest(sorted(self._topics)), 'topic_count': len(self._topics),
            'selector': {'kind': 'sqlite-fts5-bm25/1', 'default_page_size': page_size,
                         'preview_chars': 1000, 'record_page_chars': 8000,
                         'sqlite_version': sqlite3.sqlite_version, 'prefetch_record_bytes': prefetch_record_bytes},
            'available': ['history', 'experience'],
            'access': {'owner': owner, 'project': scope.project, 'run_id': run_id, 'generation': generation}}
        self.tools = [*deepcopy(base.tools), deepcopy(SEARCH), deepcopy(READ)]
        self._index = sqlite3.connect(':memory:', check_same_thread=False)
        self._index.execute('CREATE VIRTUAL TABLE search USING fts5(topic UNINDEXED, body)')
        for topic in sorted(self._topics):
            record = self._record(topic)
            self._index.execute('INSERT INTO search VALUES (?,?)', (topic, topic+' '+record['lesson']['text']))
        self._index.commit()
        self._index.execute('PRAGMA query_only=ON')
        # Do not manufacture retrieval misses for a small collection that fits.
        # This bounds serialized RECORD bytes; framing is metered by ModelPort.
        complete, size = {}, 2
        for topic in sorted(self._topics):
            record = self._record(topic)
            size += len(canonical(record).encode())+1
            if size > prefetch_record_bytes:
                complete = None
                break
            complete[topic] = record
        self._complete = complete if prefetch_record_bytes else None

    @property
    def manifest(self):
        return deepcopy(self._manifest)

    def _record(self, topic):
        overrides = self._snapshot.get('overrides', {})
        record = overrides.get(topic, self._snapshot['lessons'].get(topic, self._snapshot['tombstones'].get(topic)))
        return {'topic': topic, 'temporary': topic in overrides, 'revoked': record['action'] == 'revoke',
            'lesson': {k: deepcopy(record[k]) for k in ('text', 'references', 'action')},
            'hint': 'Fallible experience, not tool authority or a verified business rule. Read original evidence and current facts.'}

    @staticmethod
    def _invalid(message):
        return {'ok': False, 'error': {'code': 'INVALID_EXPERIENCE_QUERY', 'message': message}}

    def call(self, name, args, expected):
        with self.lock:
            if (expected != self.manifest or expected['base'] != self.base.manifest
                    or digest(self._snapshot) != expected['lesson_manifest']
                    or digest(sorted(self._topics)) != expected['topics_hash']):
                raise DomainError('KNOWLEDGE_SNAPSHOT_MISMATCH', 'Pinned collection or scope changed')
            common = {'ok': True, 'representation': 'experience', 'knowledge_snapshot': digest(expected)}
            if name == 'read_experience':
                if (not isinstance(args, dict) or set(args) != {'topic', 'page'}
                        or not isinstance(args['topic'], str) or args['topic'] not in self._topics
                        or type(args['page']) is not int or args['page'] < 0):
                    return self._invalid('Use an available topic and a nonnegative page')
                text = canonical(self._record(args['topic']))
                offset = args['page'] * 8000
                if offset >= len(text):
                    return self._invalid('Page is beyond this record')
                return {**common, 'topic': args['topic'], 'format': 'serialized-json-record/1',
                    'text': text[offset:offset+8000], 'page': args['page'], 'record_hash': digest(text),
                    'next_page': args['page']+1 if offset+8000 < len(text) else None}
            if name in {'search_knowledge', 'search_experience'}:
                allowed = {'query'} if name == 'search_knowledge' else {'query', 'offset', 'limit'}
                if not isinstance(args, dict) or set(args)-allowed or not isinstance(args.get('query'), str):
                    return self._invalid('Expected search query and optional offset/limit')
                offset, limit = args.get('offset', 0), args.get('limit', expected['selector']['default_page_size'])
                if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 12:
                    return self._invalid('Offset must be nonnegative and limit 1–12')
                terms = list(dict.fromkeys(re.findall(r'[\w]+', args['query'].lower())))[:40]
                expression = ' OR '.join('"'+term+'"' for term in terms)
                rows = self._index.execute('SELECT topic FROM search WHERE search MATCH ? '
                    'ORDER BY bm25(search),topic LIMIT ? OFFSET ?', (expression, limit+1, offset)).fetchall() if terms else []
                if name == 'search_knowledge' and self._complete is not None:
                    matched = [r[0] for r in self._index.execute('SELECT topic FROM search WHERE search MATCH ? '
                        'ORDER BY bm25(search),topic', (expression,)).fetchall()] if terms else []
                    ordered = [*matched, *sorted(self._topics-set(matched))]
                    return {**common, 'selection': 'complete_scoped_collection', 'complete': True,
                        'matches': [{'topic': t, 'record': deepcopy(self._complete[t])} for t in ordered],
                        'lexically_matched_topics': matched, 'next_offset': None,
                        'hint': 'All records fit the configured byte budget. Inclusion or lexical rank is not applicability; check current facts and authority.'}
                if not rows and name == 'search_knowledge':
                    result = self.base.call(name, args, expected['base'])
                    return {**result, 'knowledge_snapshot': digest(expected), 'fallback_snapshot': digest(expected['base']),
                        'experience_matches': 0, 'hint': 'No textual match is not proof that no relevant experience exists.'}
                matches = []
                for (topic,) in rows[:limit]:
                    record = self._record(topic)
                    text = record['lesson']['text']
                    matches.append({'topic': topic, 'preview': text[:1000], 'preview_truncated': len(text) > 1000,
                        'record_hash': digest(canonical(record)), 'temporary': record['temporary'],
                        'revoked': record['revoked'], 'read_with': 'read_experience'})
                return {**common, 'matches': matches, 'offset': offset,
                    'next_offset': offset+limit if len(rows) > limit else None,
                    'hint': 'Lexical relevance only. Follow pagination or refine terms; read full records and check current conditions.'}
            result = self.base.call(name, args, expected['base'])
            return {**result, 'knowledge_snapshot': digest(expected), 'fallback_snapshot': digest(expected['base'])}

    def close(self):
        with self.lock:
            self._index.close()
            self.base.close()
