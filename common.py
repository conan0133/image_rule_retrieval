from pathlib import Path
import csv, json, hashlib, re, unicodedata
import yaml
ROOT=Path(__file__).resolve().parent
csv.field_size_limit(50_000_000)
def config(path='config/data.yaml'):
 p=Path(path);p=p if p.is_absolute() else ROOT/p
 c=yaml.safe_load(p.read_text());return c
def outdir(c):
 p=Path(c['output_dir']);p=p if p.is_absolute() else ROOT/p;p.mkdir(parents=True,exist_ok=True);return p
def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(s or '')).strip()).casefold()
def decision(s):return norm(s).replace('_',' ')
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def truth(v):return v is True or str(v).lower() in ['true','1','yes']
def false(v):return v is False or str(v).lower() in ['false','0','no']
def csvread(p):
 with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def csvwrite(p,rows,fields=None):
 rows=list(rows);fields=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['record_id']
 with open(p,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='raise');w.writeheader()
  for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,set,tuple)) else v for k,v in r.items()})
def jwrite(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def jsonl(p):
 with open(p,encoding='utf8') as f:
  for line in f:
   if line.strip():yield json.loads(line)
def rules(c):
 refs=json.loads(Path(c['kept_refs']).read_text());cache={};items=[]
 for ref in refs:
  file=ref['file']
  if file not in cache:cache[file]=json.loads((Path(c['graded_root'])/file).read_text())
  raw=cache[file]['rules'][ref['rule_index']]
  assert raw['_grade_er_llm']['rule_id']==ref['rule_id']
  items.append(dict(rule_id=ref['rule_id'],target_name=raw['target_name'],finding=raw['finding'],anatomy=raw.get('anatomy',''),modality=raw.get('modality',''),polarity=raw.get('polarity',''),source_file=file,rule_index=ref['rule_index'],raw=raw))
 assert len(items)==c['expected_rules'] and len({r['rule_id'] for r in items})==len(items)
 return items
