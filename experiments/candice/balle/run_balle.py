"""CPU baseline, fixed-shape ONNX export and independent Aidge checks."""
import argparse
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from compressai.layers import GDN
from compressai.zoo import bmshj2018_factorized


class FrozenGDN(nn.Module):
    def __init__(self, source):
        super().__init__()
        c = source.beta.numel()
        self.register_buffer('beta', source.beta_reparam(source.beta).detach().clone())
        self.register_buffer('gamma', source.gamma_reparam(source.gamma).detach().reshape(c, c, 1, 1).clone())
        self.inverse = source.inverse

    def forward(self, x):
        norm = torch.sqrt(F.conv2d(x * x, self.gamma, self.beta))
        return x * norm if self.inverse else x / norm


def freeze(module):
    result = copy.deepcopy(module)
    for name, child in list(result.named_children()):
        setattr(result, name, FrozenGDN(child) if isinstance(child, GDN) else freeze(child))
    return result.eval()


def benchmark(fn, count):
    for _ in range(3):
        fn()
    values = []
    for _ in range(count):
        start = time.perf_counter_ns()
        fn()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return {'median_ms': float(np.median(values)), 'p95_ms': float(np.percentile(values, 95)), 'runs': count}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--image', type=Path)
    p.add_argument('--runs', type=int, default=20)
    args = p.parse_args()
    if args.runs < 1:
        p.error('--runs must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(0)
    torch.set_num_threads(1)
    net = bmshj2018_factorized(quality=3, metric='mse', pretrained=True).cpu().eval()
    net.update(force=True)
    torch.save(net.state_dict(), args.out / 'checkpoint.pt')
    if args.image:
        from PIL import Image
        pixels = np.asarray(Image.open(args.image).convert('RGB'), dtype=np.float32) / 255
        x = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
    else:
        x = torch.rand(1, 3, 64, 64)
    h, w = x.shape[-2:]
    padded = F.pad(x, (0, (-w) % 64, 0, (-h) % 64))
    y = net.g_a(padded)
    y_hat, likelihoods = net.entropy_bottleneck(y)
    encoded = net.compress(padded)
    decoded = net.decompress(encoded['strings'], encoded['shape'])['x_hat']
    reconstruction = decoded[:, :, :h, :w]
    mse = float(torch.mean((x - reconstruction) ** 2))
    payload = sum(len(s) for stream in encoded['strings'] for s in stream)
    for i, stream in enumerate(encoded['strings']):
        for j, data in enumerate(stream):
            (args.out / f'stream_{i}_{j}.bin').write_bytes(data)
    report = {'model': 'bmshj2018_factorized', 'quality': 3, 'metric': 'mse',
              'synthetic': args.image is None, 'input_shape': list(x.shape),
              'padded_shape': list(padded.shape), 'latent_shape': list(y.shape),
              'entropy_shape': list(encoded['shape']), 'threads': 1,
              'payload_bytes': payload, 'payload_bpp': payload * 8 / (h * w),
              'rgb8_to_payload_ratio': 3 * h * w / payload,
              'estimated_bpp': float(-torch.log2(likelihoods).sum() / (h * w)),
              'mse': mse, 'psnr_db': float(-10 * np.log10(mse)) if mse else None,
              'compress': benchmark(lambda: net.compress(padded), args.runs),
              'decompress': benchmark(lambda: net.decompress(encoded['strings'], encoded['shape']), args.runs)}
    stages = [('ga', freeze(net.g_a), padded, y), ('gs', freeze(net.g_s), y_hat, net.g_s(y_hat))]
    report['stages'] = {}
    for name, model, data, reference in stages:
        stage = report['stages'][name] = {}
        np.testing.assert_allclose(model(data).numpy(), reference.numpy(), rtol=1e-4, atol=1e-4)
        np.save(args.out / f'{name}_input.npy', data.numpy())
        np.save(args.out / f'{name}_reference.npy', reference.numpy())
        stage['pytorch'] = benchmark(lambda: model(data), args.runs)
        try:
            import onnx
            import onnxruntime as ort
            path = args.out / f'{name}.onnx'
            torch.onnx.export(model, data, str(path), opset_version=13, dynamo=False,
                              input_names=['input'], output_names=['output'])
            proto = onnx.load(path)
            onnx.checker.check_model(proto, full_check=True)
            stage['operators'] = dict(Counter(n.op_type for n in proto.graph.node))
            stage['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
            actual = session.run(None, {'input': data.numpy()})[0]
            np.testing.assert_allclose(actual, reference.numpy(), rtol=1e-4, atol=1e-4)
            stage['onnx_max_abs'] = float(np.max(np.abs(actual - reference.numpy())))
            import aidge_core as ai
            import aidge_backend_cpu
            import aidge_onnx
            graph = aidge_onnx.load_onnx(str(path))
            stage['aidge_operators'] = dict(Counter(n.type() for n in graph.get_nodes()))
            graph.compile(backend='cpu', datatype=ai.dtype.float32, dims=[list(data.shape)])
            tensor = ai.Tensor(data.numpy().copy())
            tensor.set_backend('cpu')
            tensor.set_datatype(ai.dtype.float32)
            scheduler = ai.SequentialScheduler(graph)
            scheduler.forward(data=[tensor])
            outputs = graph.get_ordered_outputs()
            assert len(outputs) == 1
            node, index = outputs[0]
            actual = np.array(node.get_operator().get_output(index))
            np.save(args.out / f'{name}_aidge.npy', actual)
            stage['aidge_max_abs'] = float(np.max(np.abs(actual - reference.numpy())))
            np.testing.assert_allclose(actual, reference.numpy(), rtol=1e-4, atol=1e-4)
            stage['aidge'] = benchmark(lambda: scheduler.forward(data=[tensor]), args.runs)
            stage['status'] = 'PASS'
        except Exception as exc:
            stage['status'] = 'FAIL'
            stage['error'] = repr(exc)
    (args.out / 'report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if any(s['status'] != 'PASS' for s in report['stages'].values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

