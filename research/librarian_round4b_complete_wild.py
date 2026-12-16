"""Complete the already approved pinned public WildChat shard inventory."""
from pathlib import Path
import json
from librarian_round4b_data import OUT,PILOT,read
from librarian_round4b_extract import lower,write
from librarian_round4b_sources import download,digest


def main():
    lower()
    source=read(PILOT/'sources.json')['sources']['wildchat']
    inventory=source['inventory']
    names=['wildchat-'+Path(item['filename']).name for item in inventory]
    assert len(names)==len(set(names)),'NONUNIQUE_SOURCE_SHARD_BASENAMES'
    files=[]
    for item,name in zip(inventory,names):
        old=PILOT/'raw'/name;target=OUT/'raw/wildchat'/name
        if old.exists():path=old
        elif target.exists():path=target
        else:
            url=item['url'].replace('refs%2Fconvert%2Fparquet',source['parquet_revision'])
            print(json.dumps({'download_missing_shard':name,'bytes':item['size']}),flush=True)
            download(url,target);path=target
        files.append({'name':name,'bytes':path.stat().st_size,'sha256':digest(path)})
        write(OUT/'wildchat-complete-inventory.json',{'complete':len(files)==len(inventory),
            'source':source['repo'],'revision':source['revision'],'parquet_revision':source['parquet_revision'],
            'files':files,'shards':len(files),'target_shards':len(inventory),'raw_text_in_git':False,
            'script_sha256':digest(Path(__file__))})
    print(json.dumps({'pinned_inventory_complete':True,'shards':len(files),'bytes':sum(x['bytes'] for x in files)}),flush=True)


if __name__=='__main__':main()
