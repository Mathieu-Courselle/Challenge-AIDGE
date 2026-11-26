"""Create a CPU/LoCod boundary fixture; does not invoke FPGA tools."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn import functional as F

p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
args = p.parse_args()
folder = args.run / 'partition_conv0'
folder.mkdir(exist_ok=False)
state = torch.load(args.run / 'checkpoint.pt', map_location='cpu', weights_only=True)
x = torch.from_numpy(np.load(args.run / 'ga_input.npy', allow_pickle=False))
weight, bias = state['g_a.0.weight'], state['g_a.0.bias']
with torch.inference_mode():
    y = F.conv2d(x, weight, bias, stride=2, padding=2)
for name, value in [('input', x), ('weight', weight), ('bias', bias), ('output', y)]:
    np.save(folder / f'{name}.npy', value.numpy())
    value.numpy().astype('<f4').tofile(folder / f'{name}.f32le')
manifest = {'layout': 'NCHW', 'weights_layout': 'OIHW', 'dtype': 'float32',
            'input': list(x.shape), 'output': list(y.shape), 'weight': list(weight.shape),
            'stride': [2, 2], 'padding': [2, 2, 2, 2], 'dilation': [1, 1], 'groups': 1,
            'input_bytes': x.numel()*4, 'output_bytes': y.numel()*4,
            'weight_bytes': weight.numel()*4, 'bias_bytes': bias.numel()*4,
            'atol': 1e-4, 'rtol': 1e-4}
(folder / 'manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))

