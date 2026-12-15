"""Repository-local ArcadeDB loading with bounded batches and verification."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = uuid.UUID('d4bf37cd-4f2f-52a6-8d77-621dfd5ff137')


def stable_id(kind, value):
    return str(uuid.uuid5(NAMESPACE, json.dumps([kind, value], ensure_ascii=False)))


class Arcade:
    def __init__(self, url, password_file):
        parsed = urlparse(url)
        if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost', '::1'}:
            raise ValueError('This development loader requires a loopback HTTP endpoint')
        password_file = password_file.resolve()
        if not password_file.is_relative_to(ROOT):
            raise ValueError('Password file must be inside the repository')
        password = password_file.read_text().strip()
        if not password:
            raise ValueError('Empty password file')
        self.url = url.rstrip('/')
        self.authorization = 'Basic ' + base64.b64encode(f'root:{password}'.encode()).decode()
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, payload=None, *, ndjson=None):
        data = json.dumps(payload).encode() if payload is not None else ndjson
        headers = {'Authorization': self.authorization, 'Content-Type':
                   'application/x-ndjson' if ndjson is not None else 'application/json'}
        request = Request(self.url + '/api/v1/' + path, data=data, headers=headers,
                          method='POST' if data is not None else 'GET')
        try:
            with self.opener.open(request, timeout=300) as response:
                body = response.read()
        except HTTPError as exc:
            raise RuntimeError(f'ArcadeDB {exc.code}: {exc.read().decode(errors="replace")}') from exc
        return json.loads(body) if body else {}

    def server(self, command):
        return self.request('server', {'command': command})

    def query(self, database, sql, params=None, *, limit=20000):
        return self.request('query/' + database,
            {'language': 'sql', 'command': sql, 'params': params or {}, 'limit': limit})['result']

    def command(self, database, sql, *, language='sql'):
        return self.request('command/' + database, {'language': language, 'command': sql})

    def batch(self, database, records):
        response = self.request('batch/' + database + '?wal=true',
            ndjson='\n'.join(json.dumps(r, ensure_ascii=False) for r in records).encode())
        wanted_vertices = sum(r['@type'] == 'vertex' for r in records)
        wanted_edges = len(records) - wanted_vertices
        if response.get('verticesCreated', 0) != wanted_vertices or response.get('edgesCreated', 0) != wanted_edges:
            raise RuntimeError(f'Incomplete batch: {response}; rebuild into an empty database')
        return response


def database_name(name):
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*', name):
        raise ValueError('Invalid database name')
    return name


def backup(client, database, backup_root=ROOT / '.local/arcadedb/backups'):
    """Require a completed, locally readable backup before destructive cleanup."""
    database_name(database)
    response = client.command(database, 'BACKUP DATABASE')
    rows = response.get('result', [])
    if len(rows) != 1 or rows[0].get('result') != 'OK':
        raise RuntimeError(f'Backup did not report success: {response}')
    filename = rows[0]['backupFile']
    if Path(filename).name != filename:
        raise ValueError('Unexpected backup filename')
    path = (backup_root / database / filename).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Backup must remain inside the repository')
    with zipfile.ZipFile(path) as archive:
        if not archive.namelist() or archive.testzip() is not None:
            raise RuntimeError('Backup ZIP verification failed')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'database': database, 'path': str(path.relative_to(ROOT)), 'sha256': digest}


def initialize(client, database):
    database_name(database)
    if not client.request('exists/' + database).get('result'):
        client.server('create database ' + database)
    for path in sorted((ROOT / 'schema/arcadedb').glob('*.sql')):
        client.command(database, path.read_text(), language='sqlscript')


def count(client, database, kind):
    return client.query(database, f'SELECT count(*) AS n FROM {kind}')[0]['n']


def validate_artifact(artifact):
    db = sqlite3.connect(f'file:{artifact}?mode=ro', uri=True)
    try:
        if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
            raise ValueError('Artifact failed SQLite integrity check')
        report = json.loads(db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()[0])
        counts = [db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                  for table in ('forms', 'relations', 'memberships')]
        if counts != [report['forms'], sum(v['relations'] for v in report['families'].values()), report['memberships']]:
            raise ValueError('Artifact counts differ from completed build metadata')
        if db.execute('''SELECT 1 FROM memberships m LEFT JOIN forms f ON m.text=f.text
            LEFT JOIN relations r ON m.relation=r.id WHERE f.text IS NULL OR r.id IS NULL LIMIT 1''').fetchone():
            raise ValueError('Artifact has dangling memberships')
        return report
    finally:
        db.close()


def load(client, database, artifact):
    database_name(database)
    validate_artifact(artifact)
    db = sqlite3.connect(artifact)
    report = json.loads(db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()[0])
    initialize(client, database)
    if any(count(client, database, kind) for kind in ('TextualForm', 'Relation', 'RelationMembership')):
        raise ValueError('Loading requires an empty database; use a fresh name or explicit --replace')
    db.execute('UPDATE forms SET rid=NULL')
    db.execute('UPDATE relations SET rid=NULL')
    db.commit()
    now = datetime.now(timezone.utc).isoformat(timespec='milliseconds')
    for kind, sql in (
        ('TextualForm', 'SELECT text FROM forms ORDER BY text'),
        ('Relation', 'SELECT id,family,key,label FROM relations ORDER BY id'),
    ):
        cursor = db.execute(sql)
        total = 0
        while rows := cursor.fetchmany(5000):
            records = []
            for row in rows:
                if kind == 'TextualForm':
                    props = {'id': stable_id(kind, row[0]), 'text': row[0], 'language': 'en'}
                else:
                    props = {'id': stable_id(kind, [row[1], row[2]]), 'relation_type': row[1],
                             'relation_key': row[2], 'label': row[3]}
                records.append({'@type': 'vertex', '@class': kind, 'created_at': now, 'updated_at': now, **props})
            client.batch(database, records)
            total += len(records)
            print(f'Loaded {kind}: {total}', flush=True)
        # Page using stable UUID strings, avoiding default HTTP row limits and
        # keeping all RID lookup storage on disk rather than in a huge dictionary.
        last = ''
        while rows := client.query(database,
            f'SELECT @rid AS rid,id,text,relation_type,relation_key FROM {kind} WHERE id > :last ORDER BY id LIMIT 10000',
            {'last': last}):
            if kind == 'TextualForm':
                db.executemany('UPDATE forms SET rid=? WHERE text=?', ((r['rid'], r['text']) for r in rows))
            else:
                db.executemany('UPDATE relations SET rid=? WHERE family=? AND key=?',
                               ((r['rid'], r['relation_type'], r['relation_key']) for r in rows))
            db.commit()
            last = rows[-1]['id']
    if db.execute('SELECT count(*) FROM forms WHERE rid IS NULL').fetchone()[0] or db.execute(
        'SELECT count(*) FROM relations WHERE rid IS NULL').fetchone()[0]:
        raise RuntimeError('Incomplete RID mapping')
    cursor = db.execute('''SELECT r.rid,f.rid,m.senses,m.tags,m.url FROM memberships m
        JOIN relations r ON r.id=m.relation JOIN forms f ON f.text=m.text ORDER BY m.relation,m.text''')
    total = 0
    while rows := cursor.fetchmany(5000):
        client.batch(database, [{'@type': 'edge', '@class': 'RelationMembership', '@from': r,
            '@to': f, 'sense_keys': json.loads(senses), 'tags': json.loads(tags), 'source_urls': [url]}
            for r, f, senses, tags, url in rows])
        total += len(rows)
        if total % 50000 == 0:
            print(f'Loaded memberships: {total}/{report["memberships"]}', flush=True)
    db.close()
    return verify(client, database, artifact)


def verify(client, database, artifact):
    database_name(database)
    db = sqlite3.connect(artifact)
    db.execute('CREATE INDEX IF NOT EXISTS relations_rid ON relations(rid)')
    expected = json.loads(db.execute("SELECT value FROM metadata WHERE key='build'").fetchone()[0])
    actual = {kind: count(client, database, kind) for kind in ('TextualForm', 'Relation', 'RelationMembership')}
    wanted = {'TextualForm': expected['forms'], 'RelationMembership': expected['memberships'],
              'Relation': sum(v['relations'] for v in expected['families'].values())}
    if actual != wanted:
        raise RuntimeError(f'Graph counts differ: {actual} != {wanted}')
    families = client.query(database, 'SELECT relation_type,count(*) AS n FROM Relation GROUP BY relation_type')
    if {r['relation_type']: r['n'] for r in families} != {k: v['relations'] for k, v in expected['families'].items()}:
        raise RuntimeError('Relation-family counts differ')
    # Compare each relation's outgoing degree and every word's incoming degree,
    # not just raw edge records: batch interruptions can leave unlinked edges.
    checked = {}
    for kind in ('TextualForm', 'Relation'):
        last = ''
        total = 0
        while rows := client.query(database,
            f"SELECT @rid AS rid,id,text,label,language,relation_type,relation_key,{'out' if kind == 'Relation' else 'in'}('RelationMembership').size() AS degree "
            f'FROM {kind} WHERE id > :last ORDER BY id LIMIT 10000', {'last': last}):
            for row in rows:
                if kind == 'Relation':
                    n, label = db.execute('''SELECT count(*),r.label FROM memberships m JOIN relations r ON m.relation=r.id
                        WHERE r.family=? AND r.key=?''', (row['relation_type'], row['relation_key'])).fetchone()
                    if row['label'] != label or row['id'] != stable_id(kind, [row['relation_type'], row['relation_key']]):
                        raise RuntimeError('Relation identity or label mismatch')
                    db.execute('UPDATE relations SET rid=? WHERE family=? AND key=?',
                               (row['rid'], row['relation_type'], row['relation_key']))
                else:
                    n = db.execute('SELECT count(*) FROM memberships WHERE text=?', (row['text'],)).fetchone()[0]
                    if row['language'] != 'en' or row['id'] != stable_id(kind, row['text']):
                        raise RuntimeError('Textual form identity mismatch')
                    if db.execute('UPDATE forms SET rid=? WHERE text=?', (row['rid'], row['text'])).rowcount != 1:
                        raise RuntimeError('Graph contains a textual form outside the core vocabulary')
                if row['degree'] != n:
                    raise RuntimeError(f'Traversal degree mismatch: {row}')
                total += n
            db.commit()
            if kind == 'Relation':
                chunk, degree = [], 0
                for row in rows:
                    chunk.append(row['rid'])
                    degree += row['degree']
                    if degree >= 5000:
                        verify_edges(client, database, db, chunk, degree)
                        chunk, degree = [], 0
                if chunk:
                    verify_edges(client, database, db, chunk, degree)
            last = rows[-1]['id']
            print(f'Verified {kind} through {last}', flush=True)
        if total != expected['memberships']:
            raise RuntimeError('Traversal total differs from source artifact')
        checked[kind] = total
    db.close()
    return {'database': database, 'counts': actual, 'families': expected['families'],
            'traversal_memberships': checked, 'endpoints_and_evidence_verified': True, 'verified': True}


def verify_edges(client, database, db, rids, degree):
    placeholders = ','.join('?' for _ in rids)
    expected = {(r, f): (json.loads(senses), json.loads(tags), [url])
        for r, f, senses, tags, url in db.execute(f'''SELECT r.rid,f.rid,m.senses,m.tags,m.url
            FROM relations r JOIN memberships m ON m.relation=r.id JOIN forms f ON f.text=m.text
            WHERE r.rid IN ({placeholders})''', rids)}
    rows = client.query(database, 'SELECT @out AS source,@in AS target,sense_keys,tags,source_urls FROM '
        f"(SELECT expand(outE('RelationMembership')) FROM [{','.join(rids)}])", limit=max(20000, degree + 1))
    if len(rows) != len(expected):
        raise RuntimeError('Outgoing edge count differs from artifact')
    seen = set()
    for row in rows:
        pair = row['source'], row['target']
        evidence = tuple(sorted(row.get(field) or []) for field in ('sense_keys', 'tags', 'source_urls'))
        if pair in seen or expected.get(pair) != evidence:
            raise RuntimeError('Graph membership endpoints or evidence differ from artifact')
        seen.add(pair)
