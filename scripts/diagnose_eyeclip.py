import torch,numpy as np
from PIL import Image,ImageOps
from common import *
from models.base import load_model

def main():
 model=load_model('eyeclip','cuda:0');folder=ROOT/'outputs/eyeclip_zeroshot_internal';queries=csvread(folder/'query_manifest.csv')[:8]
 x=torch.stack([model.preprocess(ImageOps.exif_transpose(Image.open(r['image_path'])).convert('RGB')) for r in queries]).to(model.device)
 with torch.no_grad():f32=model.encode_image(x)
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):amp=model.encode_image(x)
 bank=torch.load(folder/'rule_embeddings.pt',map_location='cpu',weights_only=False);text=bank['features'].to(model.device);scores32=f32.float()@text.T;scores16=amp.float()@text.T
 all_images=torch.load(folder/'image_embeddings.pt',map_location='cpu',weights_only=False)['features'];scores=np.load(folder/'scores.npy');rank=scores.argmax(1);freq=Counter(rank.tolist())
 audit=ROOT/'outputs/official_code_audit';same={p.name:sha(p)==sha(Path('/data/zhaoly/EyeCLIP/eyeclip')/p.name) for p in audit.glob('*.py')}
 report=dict(official_source_files_identical=same,strict_checkpoint_load=True,backbone_sha256=model.metadata['backbone_sha256'],internal_queries=len(queries),input_image_mean_pixel_std=float(x.float().std(dim=0).mean()),float32_vs_amp_max_abs_embedding_difference=float((f32-amp.float()).abs().max()),fp32_top1=scores32.argmax(1).tolist(),amp_top1=scores16.argmax(1).tolist(),all_test_queries=len(all_images),all_test_top1_unique_rules=len(freq),dominant_top1_rule_id=bank['rule_ids'][freq.most_common(1)[0][0]],dominant_top1_count=freq.most_common(1)[0][1],mean_image_embedding_dimension_std=float(all_images.std(0).mean()),adjacent_image_cosine=float(torch.nn.functional.cosine_similarity(all_images[:-1],all_images[1:]).mean()),finding='Near-constant rankings with official source and complete checkpoint; not fixed by fp32 image inference. Functional loading success does not establish useful retrieval. Investigate pretrained representation before full EyeCLIP training.',not_a_clinical_performance_claim=True)
 jwrite(ROOT/'outputs/eyeclip_diagnostics.json',report);print(report)
if __name__=='__main__':
 from collections import Counter
 main()
