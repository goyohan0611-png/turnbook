"""Content-blind local inventories: output contains only schema keys, IDs, hashes, counts."""
import json
from collections import Counter
from pathlib import Path
from librarian_round4b_extract import DEST, OUT, lower, write


def main():
    lower()
    report = {}
    for kind in ('daily', 'tech'):
        root = DEST/kind
        if not root.exists():
            continue
        stats = Counter()
        for path in root.rglob('*.json'):
            try:
                row = json.loads(path.read_text(encoding='utf-8-sig'))
            except (ValueError, UnicodeError):
                stats['parse_errors'] += 1
                continue
            stats['files'] += 1
            stats['sessions_per_file_'+str(len(row.get('sessionInfo',[])))] += 1
            stats['has_episode_id'] += int(bool(row.get('multisessionInfo',{}).get('multisessionID')))
            stats['has_persona_features'] += int(bool(row.get('personaInfo',{})))
            for session in row.get('sessionInfo',[]):
                stats['linked_sessions'] += int(bool(session.get('prevSessionID')))
                stats['utterances'] += len(session.get('dialog',[]))
                stats['keyword_count'] += len(session.get('sessionKeywords',[]))
                stats['has_prev_summary'] += int(bool(session.get('prevAggregatedSummary')))
                for turn in session.get('dialog',[]):
                    stats['speaker_'+str(turn.get('speaker'))] += 1
                    stats['turns_with_summary'] += int(bool(turn.get('summary')))
                    text = turn.get('utterance','')
                    stats['explicit_change_cues'] += int(any(w in text for w in ('바꿨','바꾸','변경','아니라','대신','정정')))
            if stats['files'] >= 300:
                break
        report[kind] = dict(stats)
    write(OUT/'aihub-schema-probe.json', report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == '__main__':
    main()
