"""Nạp trọng số ViT-L của LAVIS vào các lớp Transformers và đối chiếu từng tham số trước khi dùng."""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import re
import torch
from torch import nn
from core import sha256

URL_BASE = 'https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/'
# Độ sâu lấy theo clip_vit.py của bản LAVIS đã khóa.
# Hàm dựng nhận 22 lớp nhưng chỉ tạo 21 khối biến đổi.
LAVIS_VIT_L_LAYERS = 21
# Các bản LAVIS sau dùng đầu ra khối áp chót của ViT-L gồm 24 khối.
# Giữ lựa chọn 21 khối để so sánh với các lượt đã chạy.
VIT_LAYER_CHOICES = (21, 23)


def convert_clip(state: dict, layers: int = LAVIS_VIT_L_LAYERS) -> dict:
    """Đổi tên và tách các trọng số CLIP sang cấu trúc mà bộ mã hóa ảnh đích sử dụng."""
    renamed = {}
    direct = {'conv1.weight': 'embeddings.patch_embedding.weight',
        'class_embedding': 'embeddings.class_embedding',
        'positional_embedding': 'embeddings.position_embedding.weight',
        'ln_pre.weight': 'pre_layrnorm.weight', 'ln_pre.bias': 'pre_layrnorm.bias'}
    replacements = {'ln_1': 'layer_norm1', 'ln_2': 'layer_norm2',
                    'mlp.c_fc': 'mlp.fc1', 'mlp.c_proj': 'mlp.fc2',
                    'attn.out_proj': 'self_attn.out_proj'}
    for name, value in state.items():
        if name in direct:
            renamed['vision_model.' + direct[name]] = value
            continue
        match = re.match(r'transformer.resblocks\.(\d+)\.(.*)', name)
        if not match or int(match[1]) >= layers:
            continue
        tail = match[2]
        prefix = f'vision_model.encoder.layers.{match[1]}.'
        if tail in {'attn.in_proj_weight', 'attn.in_proj_bias'}:
            suffix = 'weight' if tail.endswith('weight') else 'bias'
            for tag, tensor in zip(['q', 'k', 'v'], value.chunk(3, dim=0)):
                renamed[prefix + f'self_attn.{tag}_proj.{suffix}'] = tensor
        else:
            for old, new in replacements.items():
                if tail.startswith(old + '.'):
                    renamed[prefix + tail.replace(old, new, 1)] = value
                    break
    return renamed


def convert_qformer(state: dict) -> dict:
    """Chuyển tên các tham số Q-Former từ bản trọng số gốc sang cấu trúc của mô hình đích."""
    renamed = {}
    for name, value in state.items():
        if name.startswith('Qformer.bert.embeddings.LayerNorm.'):
            renamed['layernorm.' + name.rsplit('.', 1)[-1]] = value
        elif name.startswith('Qformer.bert.encoder.'):
            renamed[name[len('Qformer.bert.'):].replace('.attention.self.', '.attention.attention.')
                    .replace('.crossattention.self.', '.crossattention.attention.')] = value
    return renamed


# Nhánh Q-Former đọc câu hỏi cần các lớp xử lí chữ.
# Checkpoint giai đoạn hai đã bỏ các lớp này.
# Lấy riêng nhánh chữ ở giai đoạn một, giữ trọng số truy vấn và chú ý ở giai đoạn hai.
STAGE1_VITL = 'blip2_pretrained_vitL.pth'
QFORMER_TEXT_MAX_TOKENS = 128   # Giới hạn độ dài câu theo cấu hình blip2_t5_instruct của LAVIS.


def convert_qformer_text(bridge: dict, stage1: dict) -> dict:
    """Ghép nhánh chữ giai đoạn một với trọng số truy vấn và chú ý giai đoạn hai."""
    renamed = {}
    for name, value in bridge.items():
        if name.startswith('Qformer.bert.embeddings.LayerNorm.'):
            renamed['embeddings.layernorm.' + name.rsplit('.', 1)[-1]] = value
        elif name.startswith('Qformer.bert.encoder.'):
            renamed[name[len('Qformer.bert.'):].replace('.attention.self.', '.attention.attention.')
                    .replace('.crossattention.self.', '.crossattention.attention.')] = value
    text = re.compile(r'Qformer\.bert\.(embeddings\.(word_embeddings|position_embeddings)\.weight|'
                      r'encoder\.layer\.\d+\.(intermediate|output)\.(dense|LayerNorm)\.(weight|bias))$')
    for name, value in stage1.items():
        if text.match(name):
            key = name[len('Qformer.bert.'):]
            if key in renamed:
                raise ValueError(f'Stage-1 text weight would overwrite a stage-2 weight: {key}')
            renamed[key] = value
    return renamed


def download_weight(cache: Path, name: str) -> Path:
    """Lấy tệp trọng số vào bộ nhớ đệm, chỉ đổi tên tệp tải dở khi tải thành công."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/name
    if not path.exists():
        partial = cache/(name + '.partial')
        torch.hub.download_url_to_file(URL_BASE + name, str(partial))
        partial.replace(path)
    return path


class ClipTokens(nn.Module):
    """Bọc mô hình CLIP để lấy chuỗi đặc trưng ảnh ở tầng cuối."""
    def __init__(self, model: nn.Module):
        """Lưu mô hình thị giác dùng để mã hóa ảnh."""
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Trả về trạng thái ẩn cuối của các token ảnh từ lô điểm ảnh đầu vào."""
        return self.model(pixel_values=images, return_dict=True).last_hidden_state


class OfficialBackbone(nn.Module):
    """Ghép bộ mã hóa ảnh, Q-Former và các thành phần cần để đưa đặc trưng ảnh sang T5."""
    def __init__(self, cache: Path, qformer_text: bool = False, vit_layers: int = LAVIS_VIT_L_LAYERS):
        """Nạp trọng số theo cấu hình tầng thị giác, thiết lập Q-Former và bộ tiền xử lí ảnh."""
        super().__init__()
        if vit_layers not in VIT_LAYER_CHOICES:
            raise ValueError(f'vit_layers must be one of {VIT_LAYER_CHOICES}.')
        self.vit_layers = vit_layers
        from transformers import (CLIPVisionModel, CLIPVisionConfig, Blip2QFormerModel,
                                  Blip2QFormerConfig, AutoTokenizer, BlipImageProcessor)
        clip_path = download_weight(cache, 'clip_vit_L.pth')
        bridge_path = download_weight(cache, 'blip2_pretrained_flant5xl_vitL.pth')
        clip_state = torch.load(clip_path, map_location='cpu', weights_only=True)
        bridge = torch.load(bridge_path, map_location='cpu', weights_only=True)['model']
        vision = CLIPVisionModel(CLIPVisionConfig(hidden_size=1024, intermediate_size=4096,
            num_hidden_layers=vit_layers, num_attention_heads=16, image_size=224, patch_size=14,
            hidden_act='quick_gelu', layer_norm_eps=1e-5))
        converted = convert_clip(clip_state, layers=vit_layers)
        vision_keys = set(vision.state_dict().keys())
        has_prefix = any(k.startswith('vision_model.') for k in vision_keys)
        if not has_prefix:
            converted = {k.replace('vision_model.', '', 1): v for k, v in converted.items()}
            expected_missing = {'post_layernorm.weight', 'post_layernorm.bias'}
        else:
            expected_missing = {'vision_model.post_layernorm.weight', 'vision_model.post_layernorm.bias'}
        missing, unexpected = vision.load_state_dict(converted, strict=False)
        # Chỉ dùng trạng thái ẩn cuối của CLIP nên bỏ qua lớp chuẩn hóa của đầu ra gộp.
        if (set(missing) - expected_missing) or unexpected:
            raise RuntimeError(f'Invalid ViT-L conversion: {missing}, {unexpected}')
        self.visual_encoder = ClipTokens(vision)
        self.qformer_text = qformer_text
        if qformer_text:
            from transformers import InstructBlipQFormerConfig, InstructBlipQFormerModel, BertTokenizer
            stage1_path = download_weight(cache, STAGE1_VITL)
            stage1 = torch.load(stage1_path, map_location='cpu', weights_only=True)['model']
            vocab = stage1['Qformer.bert.embeddings.word_embeddings.weight'].shape[0]
            self.Qformer = InstructBlipQFormerModel(InstructBlipQFormerConfig(encoder_hidden_size=1024, vocab_size=vocab))
            self.Qformer.load_state_dict(convert_qformer_text(bridge, stage1), strict=True)
            # Theo cách tách từ của LAVIS, thêm [DEC] vào BERT và cắt câu hỏi từ trái.
            self.qformer_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', truncation_side='left')
            self.qformer_tokenizer.add_special_tokens({'bos_token': '[DEC]'})
            if len(self.qformer_tokenizer) != vocab:
                raise RuntimeError(f'Q-Former tokenizer size {len(self.qformer_tokenizer)} != embedding rows {vocab}.')
            stage1_sha = sha256(stage1_path)
            vocab_sha = hashlib.sha256(json.dumps(self.qformer_tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest()
            del stage1
        else:
            self.Qformer = Blip2QFormerModel(Blip2QFormerConfig(encoder_hidden_size=1024))
            self.Qformer.load_state_dict(convert_qformer(bridge), strict=True)
            stage1_sha = vocab_sha = None
        self.query_tokens = nn.Parameter(bridge['query_tokens'], requires_grad=False)
        if tuple(self.query_tokens.shape) != (1, 32, 768):
            raise RuntimeError('Not the expected ViT-L BLIP-2 bridge.')
        self.ln_vision = nn.LayerNorm(1024, eps=1e-5)
        self.ln_vision.load_state_dict({k: bridge['ln_vision.'+k] for k in ['weight', 'bias']})
        self.t5_proj = nn.Linear(768, 2048)
        self.t5_proj.load_state_dict({k: bridge['t5_proj.'+k] for k in ['weight', 'bias']})
        self.t5_tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-xl')
        self.image_processor = BlipImageProcessor(size={'height': 224, 'width': 224},
            image_mean=[.48145466, .4578275, .40821073],
            image_std=[.26862954, .26130258, .27577711])
        self.weights_manifest = {'vision_file_sha256': sha256(clip_path),
            'bridge_file_sha256': sha256(bridge_path), 'vit_layers_used': vit_layers,
            'qformer_text_input': qformer_text, 'stage1_text_path_file_sha256': stage1_sha,
            'qformer_tokenizer': 'bert-base-uncased+[DEC]' if qformer_text else None, 'qformer_tokenizer_vocab_sha256': vocab_sha,
            'feature': 'CLIP ViT-L/14 tokens after blocks 0..20; pinned LAVIS architecture',
            'checkpoint_parity_status': 'strict_keys_checked; full-weight numerical parity still requires GPU validation'}

    def process_image(self, image: object) -> torch.Tensor:
        """Chuyển một ảnh thành tensor điểm ảnh đã chuẩn hóa cho mô hình."""
        return self.image_processor(images=image, return_tensors='pt').pixel_values[0]
