"""Explicit, isolated build of the pinned GaussianSeed probability renderer."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

SOURCE_ROOT = Path(__file__).resolve().parent / 'cuda_src'


def source_digest():
    h = hashlib.sha256()
    for path in sorted(SOURCE_ROOT.rglob('*')):
        if path.suffix in {'.cu', '.cpp', '.h'}:
            h.update(str(path.relative_to(SOURCE_ROOT)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def build_identity(num_classes=10):
    if num_classes != 10:
        raise ValueError('This NAVSIM renderer contract requires ten semantic channels')
    metadata = dict(num_classes=num_classes, source_sha256=source_digest(),
                    torch_version=torch.__version__, cuda_version=torch.version.cuda)
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
    return 'gs_navsim_prob_c10_' + digest, metadata


def extension_directory(build_dir=None):
    name, _ = build_identity()
    root = build_dir or os.environ.get('GALADRIVE_RENDERER_BUILD_DIR')
    if root is None:
        from torch.utils.cpp_extension import get_default_build_root
        root = Path(get_default_build_root()) / 'galadrive'
    return Path(root).expanduser().resolve() / name


def load_extension(build_dir=None, *, build=False, verbose=False):
    name, metadata = build_identity()
    directory = extension_directory(build_dir)
    receipt = directory / 'build_receipt.json'
    if build:
        if not torch.cuda.is_available() or torch.version.cuda is None:
            raise RuntimeError('CUDA PyTorch and a visible GPU are required to build this renderer')
        from torch.utils.cpp_extension import load, CUDA_HOME
        if CUDA_HOME is None:
            raise RuntimeError('CUDA toolkit/nvcc not found; set CUDA_HOME to the matching toolkit')
        directory.mkdir(parents=True, exist_ok=True)
        sources = [SOURCE_ROOT / s for s in (
            'src/aggregator_impl.cu', 'src/forward.cu', 'src/backward.cu',
            'local_aggregate.cu', 'ext.cpp')]
        extension = load(name=name, sources=[str(p) for p in sources],
                         extra_cflags=['-O3', '-DNUM_LOGITS_CHANNELS=10'],
                         extra_cuda_cflags=['-O3', '-DNUM_LOGITS_CHANNELS=10',
                                            '-Xcompiler', '-fno-gnu-unique'],
                         build_directory=str(directory), verbose=verbose)
        metadata['extension_path'] = str(Path(extension.__file__).resolve())
        metadata['cuda_arch_list'] = os.environ.get('TORCH_CUDA_ARCH_LIST')
        receipt.write_text(json.dumps(metadata, indent=2) + '\n')
        return extension
    if not receipt.is_file():
        raise RuntimeError('Renderer has not been built for this PyTorch/CUDA/source version. '
                           'Run: python -m galadrive.models.perception.build_renderer '
                           '(use the same GALADRIVE_RENDERER_BUILD_DIR when training).')
    saved = json.loads(receipt.read_text())
    for key, value in metadata.items():
        if saved.get(key) != value:
            raise RuntimeError('Renderer build receipt mismatch: ' + key)
    path = Path(saved['extension_path'])
    if path.parent != directory or not path.is_file():
        raise RuntimeError('Renderer extension is missing from its recorded build directory')
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import renderer extension: ' + str(path))
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    return extension


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Test real CUDA batch outputs, gradients and a nondefault stream')
    args = parser.parse_args()
    extension = load_extension(args.build_dir, build=True, verbose=args.verbose)
    print(json.dumps(dict(status='built', extension=extension.__file__,
                          semantic_channels=10, native_batch_size=1,
                          wrapper_supports_batch=True), indent=2))
    if args.smoke:
        print(json.dumps(cuda_batch_smoke(args.build_dir), indent=2))


def cuda_batch_smoke(build_dir=None):
    """Small actual CUDA-kernel parity test. Raises on numerical disagreement."""
    from .renderer import GaussianRenderer, TorchReferenceRenderer
    from .losses import voxel_centers
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA smoke requires an available GPU')
    config = dict(pc_range=[0., 0., 0., 2., 2., 2.], grid_shape=[4, 4, 4],
                  grid_size=.5, num_classes=10, renderer_build_dir=build_dir)
    device = torch.device('cuda', torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(1701)
    means = .3 + 1.4*torch.rand(2, 5, 3, device=device, generator=generator)
    scales = .25 + .2*torch.rand(2, 5, 3, device=device, generator=generator)
    quats = torch.randn(2, 5, 4, device=device, generator=generator)
    base = dict(means=means, scales=scales, quaternions=quats,
                opacities=torch.full((2, 5), .6, device=device),
                semantics=torch.randn(2, 5, 10, device=device, generator=generator).softmax(-1))
    points = voxel_centers(config, device, batch=2)
    cuda_renderer = GaussianRenderer(config).to(device)
    reference_renderer = TorchReferenceRenderer(config).to(device)

    def run(renderer, separate=False):
        layer = {key: value.detach().clone().requires_grad_() for key, value in base.items()}
        if separate:
            parts = [renderer({key: value[b:b+1] for key, value in layer.items()}, points[b:b+1]) for b in range(2)]
            out = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
        else:
            out = renderer(layer, points)
        weights = torch.linspace(.2, 1.1, 10, device=device)
        objective = (out['semantics']*weights).sum() + .3*out['occupancy'].sum() + .2*out['density'].sum()
        gradients = torch.autograd.grad(objective, tuple(layer.values()))
        return {key: value.detach() for key, value in out.items()}, dict(zip(layer, gradients))

    batched, grad_batched = run(cuda_renderer)
    separate, grad_separate = run(cuda_renderer, separate=True)
    reference, grad_reference = run(reference_renderer)
    for name in batched:
        torch.testing.assert_close(batched[name], separate[name], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(batched[name], reference[name], rtol=5e-4, atol=5e-5)
    for name in grad_batched:
        torch.testing.assert_close(grad_batched[name], grad_separate[name], rtol=5e-4, atol=5e-5)
        torch.testing.assert_close(grad_batched[name], grad_reference[name], rtol=3e-3, atol=5e-4)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        streamed, grad_streamed = run(cuda_renderer)
    torch.cuda.current_stream(device).wait_stream(stream)
    for name in batched:
        torch.testing.assert_close(batched[name], streamed[name], rtol=2e-5, atol=2e-6)
    for name in grad_batched:
        torch.testing.assert_close(grad_batched[name], grad_streamed[name], rtol=5e-4, atol=5e-5)
    torch.cuda.synchronize(device)
    return dict(status='passed', renderer='actual_cuda', batch_size=2,
                comparisons=['batch_vs_per_sample_outputs', 'batch_vs_per_sample_gradients',
                             'CUDA_vs_torch_equations_outputs', 'CUDA_vs_torch_equations_gradients',
                             'nondefault_stream_outputs_and_gradients'],
                device=torch.cuda.get_device_name(device))


if __name__ == '__main__':
    main()
