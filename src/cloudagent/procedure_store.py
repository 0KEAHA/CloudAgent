"""Transactional publication of finite workflows, including rejected changes."""
from __future__ import annotations

import json
import threading

from .common import DomainError, canonical, connect, digest, transaction
from .procedure import Policy, decide, explain


def check_examples(policy, examples):
    checks=[]
    for example in examples:
        try:
            compiled=Policy.model_validate(policy)
            trace=explain(compiled,example["facts"])
            actual,error=trace["action"],None
        except (ValueError,KeyError,TypeError) as e:
            actual,error,trace=None,type(e).__name__,None
        checks.append({"id":example["id"],"facts":example["facts"],"expected":example["action"],
                       "actual":actual,"correct":actual==example["action"],"error":error,"trace":trace})
    return checks


class ProcedureStore:
    def __init__(self,path):
        self.db=connect(path)
        self.lock=threading.RLock()
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS versions(scope TEXT,version INTEGER,body TEXT,PRIMARY KEY(scope,version));
            CREATE TABLE IF NOT EXISTS updates(scope TEXT,event TEXT,sequence INTEGER,identity TEXT,body TEXT,
                                              PRIMARY KEY(scope,event));
        """)

    def snapshot(self,scope):
        with self.lock:
            row=self.db.execute("SELECT body FROM versions WHERE scope=? ORDER BY version DESC LIMIT 1",
                                (canonical(scope),)).fetchone()
            return json.loads(row[0]) if row else {"schema":"procedure-manifest/1","scope":scope,"version":0,
                "policy":{"branches":[],"default":"insufficient"},"source":None}

    def update(self,scope,source,candidate,*,expected_version,governed,crash=False):
        key=canonical(scope)
        identity=digest({"source":source,"candidate":candidate,"governed":governed})
        with self.lock,transaction(self.db):
            prior=self.db.execute("SELECT * FROM updates WHERE scope=? AND event=?",(key,source["id"])).fetchone()
            if prior:
                if prior["identity"]!=identity:
                    raise DomainError("FEEDBACK_ID_CONFLICT","Cannot replace a recorded publication proposal")
                return json.loads(prior["body"])
            head=self.snapshot(scope)
            if head["version"]!=expected_version:
                raise DomainError("EXPERIENCE_CONFLICT","Publish only against the verified parent")
            latest=self.db.execute("SELECT MAX(sequence) FROM updates WHERE scope=?",(key,)).fetchone()[0]
            if latest is not None and source["sequence"]<=latest:
                raise DomainError("FEEDBACK_ORDER","Cannot resurrect stale proposals")
            checks=check_examples(candidate,source["approved_examples"])
            try:
                Policy.model_validate(candidate)
                # Finite public feature domain also checks typed comparability.
                for c in source["approved_examples"]:
                    decide(Policy.model_validate(candidate),c["facts"])
                valid=True
            except (ValueError,TypeError,KeyError):
                valid=False
            accepted=valid and (not governed or bool(checks) and all(c["correct"] for c in checks))
            if accepted:
                head={"schema":"procedure-manifest/1","scope":scope,"version":head["version"]+1,
                      "policy":candidate,"source":{"id":source["id"],"hash":digest(source),
                        "approved_hash":digest(source["approved_examples"])}}
                self.db.execute("INSERT INTO versions VALUES (?,?,?)",(key,head["version"],canonical(head)))
            result={"accepted":accepted,"candidate_hash":digest(candidate),"source_hash":digest(source),
                "parent_version":expected_version,"manifest":head,"manifest_digest":digest(head),"checks":checks,
                "state":"published" if accepted else "pending_change_previous_version_retained"}
            self.db.execute("INSERT INTO updates VALUES (?,?,?,?,?)",
                (key,source["id"],source["sequence"],identity,canonical(result)))
            if crash:
                raise RuntimeError("Injected publication crash")
            return result

    def close(self):
        self.db.close()
