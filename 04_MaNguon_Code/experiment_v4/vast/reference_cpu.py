"""Kiểm tra môi trường tham chiếu Linux x86_64 và ghi bằng chứng CPU trong điều kiện ngắt mạng."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import sys
import tempfile

COMMIT = '8491f1d333cce678b1230cb940fb249253f3ea4d'


def main():
    """Kiểm tra môi trường tham chiếu trên CPU khi ngắt mạng và xuất kết quả dưới dạng JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error('Use a new evidence path; never overwrite.')
    files = ['requirements-lavis.txt', 'lock-lavis.txt', 'reference_cpu.py', 'Dockerfile.reference-cpu']
    hashes = {n: hashlib.sha256((args.spec_dir/n).read_bytes()).hexdigest() for n in files}
    report = dict(passed=False, platform=sys.platform, machine=platform.machine(),
        python=sys.version.split()[0], weights_downloaded=False, cuda_used=False,
        spec_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        spec_files=hashes, upstream_commit=COMMIT,
        scope='Official class imports, eval image processor and randomly initialized tiny T5 forward on CPU; not full pretrained parity or QLoRA training.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        if sys.platform != 'linux' or platform.machine() != 'x86_64':
            raise RuntimeError('Validate the Linux x86_64 target, not the macOS host.')
        origin = json.loads(metadata.distribution('salesforce-lavis').read_text('direct_url.json'))
        if origin.get('vcs_info', {}).get('commit_id') != COMMIT:
            raise RuntimeError('Installed upstream source differs from the declared commit.')
        for line in (args.spec_dir/'lock-lavis.txt').read_text().splitlines():
            if line.strip() and not line.startswith('#') and '==' in line:
                name, version = line.split('==', 1)
                if metadata.version(name) != version:
                    raise RuntimeError('Installed dependency differs from lock: ' + name)
        report['dependency_lock_verified'] = True
        import torch
        from PIL import Image
        from lavis.models import load_model_and_preprocess
        from lavis.models.blip2_models.blip2_t5 import Blip2T5
        from lavis.models.blip2_models.modeling_t5 import T5Config, T5ForConditionalGeneration
        from lavis.processors.blip_processors import BlipImageEvalProcessor
        from omegaconf import OmegaConf
        import lavis
        report['imports_passed'] = callable(load_model_and_preprocess) and Blip2T5.__name__ == 'Blip2T5'
        cfg_path = Path(lavis.__file__).parent/'configs/models/blip2/blip2_pretrain_flant5xl_vitL.yaml'
        cfg = OmegaConf.load(cfg_path).model
        assert cfg.vit_model == 'clip_L' and cfg.image_size == 224 and cfg.num_query_token == 32
        assert cfg.t5_model == 'google/flan-t5-xl'
        assert cfg.pretrained.endswith('/blip2_pretrained_flant5xl_vitL.pth')
        pixels = BlipImageEvalProcessor(image_size=224)(Image.new('RGB', (320, 240), (80, 100, 120)))
        report['image_processor_passed'] = tuple(pixels.shape) == (3,224,224) and bool(torch.isfinite(pixels).all())
        torch.manual_seed(42)
        tiny = T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=16, d_kv=8, d_ff=32,
            num_layers=1, num_decoder_layers=1, num_heads=2, decoder_start_token_id=0,
            dense_act_fn='gelu')).eval()
        with torch.no_grad():
            logits = tiny(inputs_embeds=torch.randn(1,5,16), attention_mask=torch.ones(1,5),
                          decoder_input_ids=torch.zeros(1,1,dtype=torch.long)).logits
        report['tiny_t5_forward_passed'] = tuple(logits.shape) == (1,1,32) and bool(torch.isfinite(logits).all())
        with tempfile.TemporaryDirectory() as folder:
            tiny.save_pretrained(folder, safe_serialization=True)
            restored = T5ForConditionalGeneration.from_pretrained(folder, local_files_only=True, use_safetensors=True)
            report['safetensors_roundtrip_passed'] = all(
                torch.equal(value, restored.state_dict()[name]) for name,value in tiny.state_dict().items())
        report['versions'] = {n: metadata.version(n) for n in ['torch','torchvision','transformers','salesforce-lavis','numpy','Pillow','safetensors']}
        report['upstream_config_sha256'] = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
        report['passed'] = all(report[k] for k in ['imports_passed','image_processor_passed','tiny_t5_forward_passed','safetensors_roundtrip_passed'])
        if not report['passed']: raise RuntimeError('CPU reference check failed.')
    except Exception as error:
        report['error'] = type(error).__name__ + ': ' + str(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__': main()
