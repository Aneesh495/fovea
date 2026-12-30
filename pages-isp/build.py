import hashlib,json,math,shutil
from pathlib import Path
from fovea.io.synthetic import bayer_mosaic
from fovea.isp.pipeline import ISPPipeline,ISPPipelineConfig

root=Path(__file__).resolve().parents[1]
out=root/"build-demo";out.mkdir(exist_ok=True)
w,h=48,32
# Original synthetic swatches and continuous gradients, no photographs.
gt=[]
for y in range(h):
    for x in range(w):
        xx=x/(w-1);yy=y/(h-1)
        gt.extend((0.08+0.55*xx,0.08+0.60*yy,0.15+0.35*((x//8+y//8)%2)))
raw=bayer_mosaic(gt,w,h,cfa_pattern="RGGB",black_level=64.0,white_level=4095.0,bit_depth=12)
def rgb8(v):
    assert len(v)==w*h*3 and all(math.isfinite(x) and 0<=x<=1 for x in v)
    return [round(x*255) for x in v]
def digest(data):return hashlib.sha256(bytes(data)).hexdigest()
# Verify the original raw mosaic with independent 2x2 parity.
samples=[]
for y in range(h):
    for x in range(w):
        idx=y*w+x;ch=0 if y%2==0 and x%2==0 else 2 if y%2 and x%2 else 1
        value=gt[3*idx+ch]
        assert abs(raw.data[idx]-(64+4031*value))<1e-10
        samples.append(round(value*255))
cases=[]
for method in ["bilinear","malvar_he_cutler","directional"]:
    for tone in ["aces","reinhard"]:
        config=ISPPipelineConfig(demosaic_algorithm=method,tonemap_operator=tone,enable_lens_shading=False,enable_dpc=False,enable_denoise=False,enable_sharpen=False)
        rgb=rgb8(ISPPipeline(config).process(raw))
        cases.append({"method":method,"tone":tone,"rgb":rgb,"sha256":digest(rgb)})
assert len(cases)==6 and len({c["sha256"] for c in cases})>=3
(out/"native.json").write_text(json.dumps({"width":w,"height":h,"raw":samples,"raw_sha256":digest(samples),"cases":cases}),encoding="utf-8")
for name in ["index.html","style.css","app.mjs"]:shutil.copy(root/"pages-isp"/name,out/name)
print("Six actual original Fovea CPU ISP cases, 1536 synthetic Bayer samples independently verified.")
