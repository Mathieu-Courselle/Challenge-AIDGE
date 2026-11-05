from pathlib import Path
import json
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_factorized

root = Path.cwd()
out = root / 'photo_demo_01'
out.mkdir(exist_ok=False)
torch.set_num_threads(1)
state = torch.load(root / 'run01/checkpoint.pt', map_location='cpu', weights_only=True)
net = bmshj2018_factorized(quality=3, metric='mse', pretrained=False).eval()
net.load_state_dict(state)
net.update(force=True)
original = Image.open(root / 'photo_0300724_000.png').convert('RGB')
x = torch.from_numpy(np.asarray(original, dtype=np.float32).transpose(2, 0, 1).copy()/255).unsqueeze(0)
h, w = x.shape[-2:]
padded = F.pad(x, (0, (-w)%64, 0, (-h)%64))
with torch.inference_mode():
    start = time.perf_counter()
    enc = net.compress(padded)
    compress_ms = (time.perf_counter()-start)*1000
    start = time.perf_counter()
    dec = net.decompress(enc['strings'], enc['shape'])['x_hat'][:, :, :h, :w]
    decompress_ms = (time.perf_counter()-start)*1000
payload = 0
for i, stream in enumerate(enc['strings']):
    for j, data in enumerate(stream):
        (out / f'compressed_{i}_{j}.bin').write_bytes(data)
        payload += len(data)
reconstructed = Image.fromarray((dec[0].permute(1, 2, 0).numpy()*255).round().clip(0,255).astype('uint8'))
original.save(out/'original.png')
reconstructed.save(out/'reconstructed.png')
mse = float(((x-dec)**2).mean())
report = {'image':'0300724_000.png','width':w,'height':h,'payload_bytes':payload,
          'original_png_bytes':(root/'photo_0300724_000.png').stat().st_size,
          'rgb_bytes':w*h*3, 'bpp':payload*8/(w*h), 'psnr_db':float(-10*np.log10(mse)) if mse else None,
          'compress_ms_first_run':compress_ms,'decompress_ms_first_run':decompress_ms,
          'model':'bmshj2018_factorized','quality':3,'entropy_shape':list(enc['shape'])}
(out/'report.json').write_text(json.dumps(report,indent=2))
# Enlarge equally, with no brightness adjustment.
scale = max(1, 384//max(w,h))
size = (w*scale,h*scale)
canvas = Image.new('RGB',(size[0]*2+36,size[1]+80),'#eeeeee')
draw = ImageDraw.Draw(canvas)
draw.text((12,12),'Original',fill='black')
draw.text((size[0]+24,12),'Reconstruite par Balle',fill='black')
canvas.paste(original.resize(size,Image.Resampling.NEAREST),(12,40))
canvas.paste(reconstructed.resize(size,Image.Resampling.NEAREST),(size[0]+24,40))
draw.text((12,size[1]+52),'Meme agrandissement, luminosite inchangee',fill='black')
canvas.save(out/'comparison.png')
print(json.dumps(report,indent=2))

