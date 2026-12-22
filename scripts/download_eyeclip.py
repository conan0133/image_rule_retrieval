"""Explicit opt-in download of official EyeCLIP checkpoint, never overwrite."""
from pathlib import Path
import urllib.request, hashlib, json, argparse, re, html, urllib.parse
p=argparse.ArgumentParser();p.add_argument('--confirm-download',action='store_true');a=p.parse_args()
if not a.confirm_download:raise SystemExit('Pass --confirm-download after authorizing the large official download.')
root=Path(__file__).resolve().parents[1]/'weights';root.mkdir(exist_ok=True)
out=root/'eyeclip_official_202602.pt'
if out.exists():raise SystemExit('Already exists; refusing overwrite: '+str(out))
url='https://drive.google.com/uc?export=download&id=1kWpbDqFCFt4j8RkYqacV4nl-aCKZfqZr'
import http.cookiejar
opener=urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
for attempt in range(4):
 print('Request',url,flush=True)
 response=opener.open(url,timeout=60)
 if 'text/html' not in response.headers.get('Content-Type','') :break
 page=response.read().decode('utf8');(root/'download_response.html').write_text(page)
 form=re.search(r'<form[^>]*action="([^"]+)"',page)
 if not form:raise RuntimeError('Download returned HTML, see download_response.html; no weight substituted')
 fields=dict((html.unescape(n),html.unescape(v)) for n,v in re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"',page))
 url=html.unescape(form[1])+'?'+urllib.parse.urlencode(fields)
else:raise RuntimeError('Too many confirmation redirects')
print('Content type',response.headers.get('Content-Type'),'size',response.headers.get('Content-Length'),flush=True)
h=hashlib.sha256();total=0;partial=out.with_suffix('.partial')
with partial.open('wb') as f:
 while True:
  chunk=response.read(8*1024*1024)
  if not chunk:break
  f.write(chunk);h.update(chunk);total+=len(chunk)
  if total%(128*1024*1024)==0:print('downloaded',total,flush=True)
if total<100000000:raise RuntimeError('Unexpectedly small checkpoint; retained partial for inspection')
partial.rename(out)
(root/'eyeclip_provenance.json').write_text(json.dumps(dict(official_repo='https://github.com/Michi-3000/EyeCLIP',download_url=url,official_notice='2026-02 text encoder checkpoint correction',file=str(out),bytes=total,sha256=h.hexdigest()),indent=2))
print('Saved',out,total,h.hexdigest(),flush=True)
