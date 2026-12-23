"""Berkeley FrameNet 1.7 semantic frame and syntactic colligation pools."""
from __future__ import annotations

import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict

FRAMENET_URL = 'https://framenet.icsi.berkeley.edu/'
COMPLEMENT_TYPES = frozenset({
    'VPto', 'VPing', 'VPbrst', 'VPed',
    'Sfin', 'Sinterrog', 'Swhether', 'Sforto', 'Sto',
})


def _normalize(text):
    return unicodedata.normalize('NFC', text.strip())


def is_colligation_valence(gf, pt):
    """Select overt governed prepositional, verbal and clausal complements."""
    if gf != 'Dep' or not pt:
        return False
    return pt.startswith(('PP[', 'PPing[')) or pt in COMPLEMENT_TYPES


def framenet_entries(archive_path):
    """Stream (frame_name, lu_id, written_form, valences) from framenet_v17.zip."""
    with zipfile.ZipFile(archive_path) as archive:
        lu_names = sorted(
            name for name in archive.namelist()
            if name.startswith('framenet_v17/lu/lu') and name.endswith('.xml')
        )
        for member_name in lu_names:
            root = ET.fromstring(archive.read(member_name))
            lu_id = root.attrib.get('ID', '').strip()
            frame = _normalize(root.attrib.get('frame', ''))
            if not lu_id or not frame:
                continue
            lexemes = [
                (int(elem.attrib.get('order') or 1), idx, elem.attrib.get('name', ''))
                for idx, elem in enumerate(root)
                if elem.tag.endswith('lexeme') and elem.attrib.get('name')
            ]
            lexemes.sort()
            written = _normalize(' '.join(part for _, _, part in lexemes))
            if not written:
                continue
            valences = set()
            for elem in root.iter():
                if elem.tag.endswith('valenceUnit'):
                    gf = elem.attrib.get('GF', '').strip()
                    pt = elem.attrib.get('PT', '').strip()
                    if is_colligation_valence(gf, pt):
                        valences.add((gf, pt))
            yield frame, lu_id, written, sorted(valences)


def framenet_pools(artifact, entries):
    frames = defaultdict(lambda: defaultdict(set))
    colligations = defaultdict(lambda: defaultdict(set))
    lus_processed = matched_forms = 0
    matched_vocab = set()
    for frame, lu_id, written, valences in entries:
        lus_processed += 1
        text = _normalize(written)
        if text not in artifact.forms:
            continue
        matched_forms += 1
        matched_vocab.add(text)
        sense_key = f'framenet:1.7:lu.{lu_id}'
        frames[frame][text].add(sense_key)
        for gf, pt in valences:
            if is_colligation_valence(gf, pt):
                colligations[gf, pt][text].add(sense_key)
    for frame, members in sorted(frames.items()):
        artifact.add(
            'semantic_frame',
            f'framenet:1.7:{frame}',
            f'Semantic frame — {frame.replace("_", " ")}',
            members,
            url=FRAMENET_URL,
            tag='source:framenet_lu',
        )
    for (gf, pt), members in sorted(colligations.items()):
        artifact.add(
            'colligation',
            f'framenet:1.7:{gf}:{pt}',
            f'Colligation — {gf} {pt}',
            members,
            url=FRAMENET_URL,
            tag='source:framenet_valence',
        )
    artifact.db.commit()
    return {
        'lexical_units_scanned': lus_processed,
        'matched_lexical_units': matched_forms,
        'matched_core_forms': len(matched_vocab),
        'policy': 'Exact case-sensitive ordered lexeme forms in core vocabulary; semantic_frame from LU frame membership; colligation restricted to overt Dep PP/PPing/VP/S complement valences (null instantiations and generic NP/AVP/AJP constituents excluded).',
    }
