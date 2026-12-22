import sys,platform,importlib.metadata as meta,subprocess,torch
from common import *
v={}
for name in ['torch','torchvision','transformers','open_clip_torch','timm','ftfy','Pillow','numpy','PyYAML']:
 try:v[name]=meta.version(name)
 except meta.PackageNotFoundError:v[name]='missing'
jwrite(ROOT/'outputs/environment.json',dict(python=sys.executable,python_version=sys.version,packages=v,cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],nvidia_smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout,dependencies_modified=False))
print(v)
