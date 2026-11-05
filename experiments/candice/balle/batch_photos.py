from pathlib import Path
import csv
import json
import zipfile
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F
from compressai.zoo import bmshj2018_factorized

root = Path.cwd()
out = root / 'batch_photos_01'
out.mkdir(exist_ok=False)
torch.set_num_threads(1)
net = bmshj2018_factorized(quality=3, metric='mse', pretrained=False).eval()
net.load_state_dict(torch.load(root/'run01/checkpoint.pt', map_location='cpu', weights_only=True))
net.update(force=True)
rows = []
canvas = Image.new('RGB', (650, 8*205), '#eeeeee')
draw = ImageDraw.Draw(canvas)
with zipfile.ZipFile(root/'batch_inputs.zip') as archive, torch.inference_mode():
    for index, name in enumerate(sorted(archive.namelist())):
        with archive.open(name) as file:
            original = Image.open(file).convert('RGB')
        pixels = np.asarray(original, dtype=np.float32)/255
        x = torch.from_numpy(pixels.transpose(2,0,1).copy()).unsqueeze(0)
        h,w = x.shape[-2:]
        padded = F.pad(x,(0,(-w)%64,0,(-h)%64))
        enc = net.compress(padded)
        dec = net.decompress(enc['strings'],enc['shape'])['x_hat'][:,:,:h,:w]
        payload = sum(len(s) for stream in enc['strings'] for s in stream)
        folder = out / Path(name).stem
        folder.mkdir()
        for i, stream in enumerate(enc['strings']):
            for j, data in enumerate(stream):
                (folder/f'payload_{i}_{j}.bin').write_bytes(data)
        (folder/'metadata.json').write_text(json.dumps({'shape':list(enc['shape']), 'height':h,'width':w,'model':'bmshj2018_factorized','quality':3}))
        restored = Image.fromarray((dec[0].permute(1,2,0).numpy()*255).round().clip(0,255).astype('uint8'))
        original.save(folder/'original.png')
        restored.save(folder/'reconstructed.png')
        mse = float(((x-dec)**2).mean())
        row = {'image':name,'png_bytes':archive.getinfo(name).file_size,'payload_bytes':payload,
               'png_payload_ratio':archive.getinfo(name).file_size/payload,'bpp':payload*8/(w*h),
               'psnr_db':float(-10*np.log10(mse)) if mse else None}
        rows.append(row)
        top = index*205
        draw.text((10,top+5),name+'   Original / Reconstruite',fill='black')
        for col,im in enumerate([original,restored]):
            preview=im.copy()
            preview.thumbnail((300,160))
            if max(im.size)<160:
                preview=im.resize((im.width*max(1,160//max(im.size)), im.height*max(1,160//max(im.size))),Image.Resampling.NEAREST)
            canvas.paste(preview,(10+col*320,top+25))
        draw.text((10,top+185),f"PNG {row['png_bytes']} octets | payload {payload} octets | rapport {row['png_payload_ratio']:.1f}:1",fill='black')
canvas.save(out/'comparison.png')
(out/'report.json').write_text(json.dumps(rows,indent=2))
with (out/'report.csv').open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows,indent=2))
