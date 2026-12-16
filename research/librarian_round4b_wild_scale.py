"""Expand the approved WildChat source toward the native KO+EN unit quota.

No model labels. Only Korean user turns with literal technical English/code are
collected; whole conversations are screened locally. Public outputs are counts,
IDs and hashes, and all text remains under ignored private storage.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import pyarrow.parquet as pq
import pyarrow.compute as pc
from librarian_round4b_data import OUT,PRIVATE,PILOT,h,read,jsonl,safe_text
from librarian_round4b_refine import TERMS
from librarian_units import FILE
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import download,digest


def main(args):
    lower()
    source=read(PILOT/'sources.json')['sources']['wildchat']
    raw=OUT/'raw/wildchat'
    raw.mkdir(parents=True,exist_ok=True)
    results=[]
    seen=set()
    stats=Counter()
    files=[]
    for item in source['inventory']:
        name='wildchat-'+Path(item['filename']).name
        existing=PILOT/'raw'/name
        target=raw/name
        if existing.exists():
            path=existing
        elif target.exists():
            path=target
        elif args.existing_only:
            continue
        else:
            url=item['url'].replace('refs%2Fconvert%2Fparquet',source['parquet_revision'])
            print(json.dumps({'wild_scale_download':name,'bytes':item['size']}),flush=True)
            download(url,target)
            path=target
        counts=Counter()
        columns=['conversation','language','conversation_hash','timestamp','hashed_ip','toxic','redacted']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=columns,use_threads=False):
            langs=batch.column(batch.schema.get_field_index('language')).to_pylist()
            convs=batch.column(batch.schema.get_field_index('conversation'))
            flat=convs.flatten()
            flags=pc.fill_null(pc.and_(pc.equal(pc.struct_field(flat,'language'),'Korean'),
                                      pc.equal(pc.struct_field(flat,'role'),'user')),False).to_pylist()
            offsets=convs.offsets.to_pylist()
            base=offsets[0]
            indexes=[i for i,lang in enumerate(langs) if lang=='Korean' or
                     any(flags[offsets[i]-base:offsets[i+1]-base])]
            counts['rows']+=batch.num_rows
            if not indexes:
                continue
            for row in batch.take(indexes).to_pylist():
                counts['korean_conversations']+=1
                if row.get('toxic') or row.get('redacted') or not row.get('hashed_ip'):
                    continue
                conv=row['conversation']
                if any(t.get('toxic') or t.get('redacted') for t in conv):
                    continue
                if not all(safe_text(t.get('content','')) for t in conv):
                    continue
                for at in range(len(conv)-1):
                    user,assistant=conv[at:at+2]
                    if user['role']!='user' or assistant['role']!='assistant':
                        continue
                    u,a=user['content'],assistant['content']
                    if len(re.findall('[가-힣]',u))<10 or not (TERMS.search(u+'\n'+a) or FILE.search(u+'\n'+a)):
                        continue
                    counts['literal_mixed_exchanges']+=1
                    if not a.strip() or len(u)+len(a)>3200 or len(u)+len(a)<100:
                        continue
                    signature=h(u+'\0'+a)
                    if signature in seen:
                        continue
                    seen.add(signature)
                    results.append({'conversation_id':row['conversation_hash'],'source_shard':name,
                        'group_sha256':h('wildchat:'+row['hashed_ip']),'turn_index':at,
                        'date':str(row['timestamp'])[:10],'user':u,'assistant':a,
                        'exchange_sha256':signature,'language':'Korean with English technical terms'})
        stats.update(counts)
        files.append({'name':name,'sha256':digest(path),'bytes':path.stat().st_size,'counts':dict(counts)})
        print(json.dumps({'wild_scale_scanned_shards':len(files),'native_mixed_units':len(results)}),flush=True)
        write(OUT/'wildchat-scale.json',{'complete':False,'source':source['repo'],'revision':source['revision'],
            'parquet_revision':source['parquet_revision'],'license':'ODC-BY-1.0','files':files,
            'counts':dict(stats),'native_mixed_units':len(results),'target':args.target,'external_text_calls':0})
        if len(results)>=args.target:
            break
    jsonl(PRIVATE/'wildchat-native-mixed.jsonl',results)
    m=read(OUT/'wildchat-scale.json')
    m.update(complete=True,existing_only=args.existing_only,
             candidate_file_sha256=digest(PRIVATE/'wildchat-native-mixed.jsonl'),
             script_sha256=digest(Path(__file__)))
    write(OUT/'wildchat-scale.json',m)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--existing-only',action='store_true')
    p.add_argument('--target',type=int,default=3000)
    main(p.parse_args())
