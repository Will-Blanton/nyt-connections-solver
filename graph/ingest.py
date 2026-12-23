#!/usr/bin/env python3
"""Build, populate, or verify the repository's lexical development graph."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from arcade import Arcade, ROOT, backup, database_name, load, validate_artifact, verify
from build import build
from framenet import framenet_entries
from wiktionary import wiktionary_records


def local(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('All graph paths must remain within this repository')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['build', 'load', 'verify'])
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--database', default='connections')
    parser.add_argument('--sources', type=Path, default=ROOT / 'data/linguabase/v1_1')
    parser.add_argument('--url', default='http://127.0.0.1:2480')
    parser.add_argument('--password-file', type=Path, default=ROOT / '.local/arcadedb/root-password')
    parser.add_argument('--replace', action='store_true', help='Back up and drop this exact database before loading')
    args = parser.parse_args()
    artifact = local(args.artifact)
    if args.action == 'build':
        import nltk
        nltk.data.path[:] = [str(ROOT / 'data/nltk_data')]
        from nltk.corpus import wordnet
        from nltk.corpus.reader import CMUDictCorpusReader
        from nltk.data import ZipFilePathPointer
        wordnet.ensure_loaded()
        cmu = CMUDictCorpusReader(ZipFilePathPointer(str(ROOT / 'data/nltk_data/corpora/cmudict.zip'), 'cmudict/'), ['cmudict'])
        fn_entries = framenet_entries(ROOT / 'data/nltk_data/corpora/framenet_v17.zip')
        wiki_records = wiktionary_records(ROOT / 'data/wiktionary/raw-wiktextract-data.jsonl.gz')
        yago_archive = ROOT / 'data/yago/yago-4.6-facts.zip'
        report = build(artifact, local(args.sources), wordnet, cmu.entries(), fn_entries, wiki_records, yago_archive)
    else:
        if not artifact.is_file():
            raise FileNotFoundError(artifact)
        validate_artifact(artifact)
        client = Arcade(args.url, args.password_file)
        database_name(args.database)
        if args.replace:
            if args.action != 'load':
                raise ValueError('--replace is only valid with load')
            if client.request('exists/' + args.database).get('result'):
                saved = backup(client, args.database)
                print(json.dumps({'backup': saved}), flush=True)
                client.server('drop database ' + args.database)
        report = (load if args.action == 'load' else verify)(client, args.database, artifact)
        report['checked_at'] = datetime.now(timezone.utc).isoformat()
        artifact.with_suffix('.loaded.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
