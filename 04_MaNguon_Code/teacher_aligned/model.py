"""Ghép ViT-L/14, Q-Former và Flan-T5-XL từ trọng số đã đối chiếu để sinh câu trả lời hoặc học adapter."""
from __future__ import annotations
import importlib.metadata
import torch
from torch import nn
from core import BACKBONE, T5_TARGET_MODULES


def prepare_quantized_base(t5: nn.Module) -> nn.Module:
    """Giữ cùng kiểu số cho các tham số chưa lượng tử hóa ở mô hình nền, khi học và khi nạp lại."""
    from peft import prepare_model_for_kbit_training
    return prepare_model_for_kbit_training(t5, use_gradient_checkpointing=False)


def attach_lora(t5: nn.Module, rank: int = 8, quantized: bool = True, targets: str = 'qv') -> nn.Module:
    """Gắn các lớp LoRA vào những mô-đun T5 đã chọn để tinh chỉnh ít tham số."""
    from peft import LoraConfig, TaskType, get_peft_model
    from core import T5_TARGET_PRESETS
    if targets not in T5_TARGET_PRESETS:
        raise ValueError(f'Unknown T5 LoRA target preset {targets!r}.')
    for parameter in t5.parameters():
        parameter.requires_grad = False
    if quantized:
        t5 = prepare_quantized_base(t5)
    config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=rank,
        lora_alpha=2*rank, lora_dropout=.05, target_modules=list(T5_TARGET_PRESETS[targets]), bias='none')
    result = get_peft_model(t5, config)
    result.config.use_cache = False
    return result


# Nhánh tùy chọn cho phép đặt LoRA vào Q-Former.
# Chọn các phép chiếu trong tự chú ý và chú ý chéo
# cùng các lớp truyền thẳng của nhánh truy vấn.
# Mặc định giữ nguyên Q-Former đã đóng băng của cấu hình chính.
QFORMER_LORA_FILE = 'qformer_lora.safetensors'
QFORMER_LORA_CONFIG_FILE = 'qformer_lora_config.json'
QFORMER_TARGET_PATTERN = (r'.*\.(attention\.attention\.(query|value)|crossattention\.attention\.(query|key|value)'
                          r'|crossattention\.output\.dense|intermediate_query\.dense|output_query\.dense)')


def attach_qformer_lora(qformer: nn.Module, rank: int = 8) -> nn.Module:
    """Gắn LoRA để chỉ các tham số adapter mới nhận gradient."""
    from peft import LoraConfig, inject_adapter_in_model
    for parameter in qformer.parameters():
        parameter.requires_grad = False
    config = LoraConfig(r=rank, lora_alpha=2*rank, lora_dropout=0.0, bias='none',
                        target_modules=QFORMER_TARGET_PATTERN)
    qformer = inject_adapter_in_model(config, qformer)
    names = [n for n, _ in qformer.named_parameters() if 'lora_' in n]
    if not names:
        raise RuntimeError('No Q-Former LoRA module was created; check the target pattern.')
    for name, parameter in qformer.named_parameters():
        parameter.requires_grad = 'lora_' in name
    return qformer


def qformer_lora_state(qformer: nn.Module) -> dict:
    """Lấy riêng tham số LoRA của Q-Former và chép về CPU để lưu."""
    return {n: p.detach().to('cpu').contiguous() for n, p in qformer.named_parameters() if 'lora_' in n}


def save_qformer_lora(qformer: nn.Module, folder, rank: int, text_input: bool = False) -> None:
    """Ghi trọng số LoRA của Q-Former cùng cấu hình cần để nạp lại."""
    import json
    from pathlib import Path
    from safetensors.torch import save_file
    state = qformer_lora_state(qformer)
    if not state:
        raise ValueError('Q-Former has no LoRA tensors to save.')
    folder = Path(folder)
    save_file(state, str(folder/QFORMER_LORA_FILE))
    (folder/QFORMER_LORA_CONFIG_FILE).write_text(json.dumps({'rank': rank, 'alpha': 2*rank, 'dropout': 0.0,
        'target_pattern': QFORMER_TARGET_PATTERN, 'tensors': len(state), 'text_input': bool(text_input)}, indent=1))


VIT_LAYERS_FILE = 'vit_layers.json'


def save_vit_layers(folder, layers: int) -> None:
    """Lưu số khối ViT cạnh adapter. Adapter cũ thiếu tệp này dùng 21 khối."""
    import json
    from pathlib import Path
    (Path(folder)/VIT_LAYERS_FILE).write_text(json.dumps({'vit_layers': int(layers)}))


def saved_vit_layers(folder) -> int:
    """Đọc số tầng thị giác đã lưu hoặc dùng mặc định của LAVIS cho bộ trọng số cũ."""
    import json
    from pathlib import Path
    from backbone import LAVIS_VIT_L_LAYERS
    path = Path(folder)/VIT_LAYERS_FILE
    return int(json.loads(path.read_text())['vit_layers']) if path.is_file() else LAVIS_VIT_L_LAYERS


def saved_qformer_text(folder) -> bool:
    """Đọc cấu hình để biết adapter Q-Former đã học cùng văn bản câu hỏi hay chưa."""
    import json
    from pathlib import Path
    path = Path(folder)/QFORMER_LORA_CONFIG_FILE
    return path.is_file() and bool(json.loads(path.read_text()).get('text_input', False))


def load_qformer_lora(qformer: nn.Module, folder, trainable: bool) -> nn.Module:
    """Nạp trọng số LoRA cho Q-Former và đặt quyền cập nhật tham số theo chế độ yêu cầu."""
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    folder = Path(folder)
    config = json.loads((folder/QFORMER_LORA_CONFIG_FILE).read_text())
    if config['target_pattern'] != QFORMER_TARGET_PATTERN:
        raise ValueError('Saved Q-Former LoRA used a different target pattern.')
    qformer = attach_qformer_lora(qformer, config['rank'])
    state = load_file(str(folder/QFORMER_LORA_FILE))
    own = dict(qformer.named_parameters())
    if set(state) != {n for n in own if 'lora_' in n}:
        raise ValueError('Saved Q-Former LoRA tensors do not match the injected modules.')
    with torch.no_grad():
        for name, value in state.items():
            own[name].copy_(value.to(own[name].device, own[name].dtype))
    for name, parameter in qformer.named_parameters():
        parameter.requires_grad = trainable and 'lora_' in name
    return qformer


def qformer_generate_kwargs(model, question: str) -> dict:
    """Chuẩn bị token câu hỏi cho nhánh Q-Former có đọc chữ khi sinh."""
    return model.qformer_tokens([question]) if getattr(model, 'qformer_text', False) is True else {}


def t5_loss(t5: nn.Module, prefix: torch.Tensor, input_ids: torch.Tensor,
            attention_mask: torch.Tensor, labels: torch.Tensor,
            token_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Ghép đặc trưng ảnh với câu hỏi rồi tính hàm mất mát T5, có thể dùng trọng số theo token."""
    embeds = t5.get_input_embeddings()(input_ids)
    prefix = prefix.to(device=embeds.device, dtype=embeds.dtype)
    inputs = torch.cat([prefix, embeds], dim=1)
    if t5.training:
        inputs.requires_grad_(True)
    mask = torch.cat([torch.ones(prefix.shape[:2], device=attention_mask.device,
                      dtype=attention_mask.dtype), attention_mask], dim=1)
    if token_weights is not None:
        decoder_ids = t5.prepare_decoder_input_ids_from_labels(labels=labels)
        logits = t5(inputs_embeds=inputs, attention_mask=mask, decoder_input_ids=decoder_ids,
                    return_dict=True).logits
        return weighted_token_loss(logits, labels, token_weights)
    return t5(inputs_embeds=inputs, attention_mask=mask, labels=labels, return_dict=True).loss


def weighted_token_loss(logits, labels, token_weights):
    """Tính trung bình có trọng số của mất mát từng token, bỏ qua các vị trí nhãn bị che."""
    token_loss = nn.functional.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                             ignore_index=-100, reduction='none').view_as(labels)
    weights = token_weights.float().masked_fill(labels.eq(-100), 0)
    return (token_loss * weights).sum() / weights.sum()



class VisualT5(nn.Module):
    """Kết nối đặc trưng ảnh với T5 để học hoặc sinh câu trả lời từ ảnh và câu hỏi."""
    def __init__(self, backbone: nn.Module, processor: object):
        """Lưu mô hình nền và bộ xử lí rồi chọn kiểu số dùng khi tính toán."""
        super().__init__()
        self.backbone = backbone
        self.processor = processor
        self.compute_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

    @property
    def t5(self) -> nn.Module:
        """Trả về mô hình ngôn ngữ T5 nằm trong mô hình nền."""
        return self.backbone.t5_model

    def train(self, mode: bool = True) -> 'VisualT5':
        """Đặt chế độ học hoặc suy luận cho từng thành phần theo cấu hình tinh chỉnh."""
        super().train(mode)
        for name in ['visual_encoder', 'ln_vision', 'Qformer', 't5_proj']:
            getattr(self.backbone, name).eval()
        self.t5.train(mode)
        return self

    @property
    def qformer_text(self) -> bool:
        """Cho biết Q-Former có nhận thêm văn bản câu hỏi hay không."""
        return bool(getattr(self.backbone, 'qformer_text', False))

    def qformer_tokens(self, texts: list[str], device=None) -> dict:
        """Tách câu hỏi bằng BERT theo quy ước LAVIS cho Q-Former nhận văn bản."""
        from backbone import QFORMER_TEXT_MAX_TOKENS
        tokens = self.backbone.qformer_tokenizer(texts, padding='longest', truncation=True,
                                                 max_length=QFORMER_TEXT_MAX_TOKENS, return_tensors='pt')
        device = device or self.backbone.query_tokens.device
        return {'qformer_input_ids': tokens.input_ids.to(device),
                'qformer_attention_mask': tokens.attention_mask.to(device)}

    @property
    def qformer_lora(self) -> bool:
        """Kiểm tra Q-Former có chứa tham số LoRA hay không."""
        return any('lora_' in n for n, _ in self.backbone.Qformer.named_parameters())

    def prefix(self, images: torch.Tensor, qformer_input_ids: torch.Tensor | None = None,
               qformer_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Tạo chuỗi đặc trưng ảnh cho T5, yêu cầu mã token câu hỏi khi Q-Former dùng văn bản."""
        if self.qformer_text and qformer_input_ids is None:
            raise ValueError('This Q-Former reads the question; pass qformer_input_ids.')
        if not self.qformer_text and qformer_input_ids is not None:
            raise ValueError('Question tokens given to a Q-Former without a text path.')
        if not (self.qformer_lora and torch.is_grad_enabled()):
            # Ở cấu hình chính, toàn bộ nhánh thị giác được giữ cố định.
            with torch.no_grad():
                return self._prefix(images, qformer_input_ids, qformer_attention_mask)
        # ViT vẫn đóng băng khi học LoRA trên Q-Former.
        return self._prefix(images, qformer_input_ids, qformer_attention_mask)

    def _prefix(self, images: torch.Tensor, qformer_input_ids: torch.Tensor | None = None,
                qformer_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Mã hóa ảnh, cho Q-Former truy vấn đặc trưng và chiếu kết quả sang không gian biểu diễn của T5."""
        b = self.backbone
        with torch.no_grad():
            with torch.autocast('cuda', dtype=torch.float16):
                features = b.visual_encoder(images)
        with torch.autocast('cuda', enabled=False):
            with torch.no_grad():
                features = b.ln_vision(features.float())
            queries = b.query_tokens.expand(images.shape[0], -1, -1)
            image_mask = torch.ones(features.shape[:2], dtype=torch.long, device=features.device)
            if qformer_input_ids is None:
                out = b.Qformer(query_embeds=queries, encoder_hidden_states=features,
                    encoder_attention_mask=image_mask, return_dict=True)
                return b.t5_proj(out.last_hidden_state)
            # Ghép truy vấn và câu hỏi khi tạo mặt nạ, sau đó chỉ lấy đầu ra của truy vấn.
            query_mask = torch.ones(queries.shape[:2], dtype=qformer_attention_mask.dtype,
                                    device=qformer_attention_mask.device)
            out = b.Qformer(input_ids=qformer_input_ids,
                attention_mask=torch.cat([query_mask, qformer_attention_mask], dim=1),
                query_embeds=queries, encoder_hidden_states=features,
                encoder_attention_mask=image_mask, return_dict=True)
            return b.t5_proj(out.last_hidden_state[:, :queries.shape[1], :])

    def forward(self, images: torch.Tensor, input_ids: torch.Tensor,
                attention_mask: torch.Tensor, labels: torch.Tensor,
                token_weights: torch.Tensor | None = None, qformer_input_ids: torch.Tensor | None = None,
                qformer_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Tính mất mát dự đoán chuỗi đích từ lô ảnh, câu hỏi và nhãn."""
        prefix = self.prefix(images, qformer_input_ids, qformer_attention_mask)
        return t5_loss(self.t5, prefix, input_ids, attention_mask, labels, token_weights)

    @torch.no_grad()
    def generate(self, images: torch.Tensor, input_ids: torch.Tensor,
                 attention_mask: torch.Tensor, max_new_tokens: int = 192,
                 qformer_input_ids: torch.Tensor | None = None,
                 qformer_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Sinh chuỗi token trả lời từ đặc trưng ảnh và câu hỏi theo giới hạn độ dài."""
        embeds = self.t5.get_input_embeddings()(input_ids)
        prefix = self.prefix(images, qformer_input_ids, qformer_attention_mask).to(embeds.dtype)
        mask = torch.cat([torch.ones(prefix.shape[:2], device=attention_mask.device,
                                    dtype=attention_mask.dtype), attention_mask], dim=1)
        return self.t5.generate(inputs_embeds=torch.cat([prefix, embeds], dim=1),
            attention_mask=mask, do_sample=False, num_beams=1, max_new_tokens=max_new_tokens)


def load_model(qlora: bool = True, train: bool = False, adapter: str | None = None,
               rank: int = 8, qformer_lora: bool = False, qformer_rank: int = 8,
               t5_targets: str = 'qv', qformer_text: bool = False, vit_layers: int | None = None) -> VisualT5:
    """Nạp mô hình trên CUDA với bộ trọng số và chế độ huấn luyện hoặc suy luận đã chọn."""
    from pathlib import Path
    if not torch.cuda.is_available():
        raise RuntimeError('This training backend requires NVIDIA CUDA. No CPU/MPS QLoRA fallback.')
    from backbone import OfficialBackbone
    from transformers import T5ForConditionalGeneration, T5Config, BitsAndBytesConfig
    from peft import PeftModel
    from core import ROOT
    if adapter and (Path(adapter)/QFORMER_LORA_FILE).is_file():
        if qformer_text and not saved_qformer_text(adapter):
            raise ValueError('Question-aware Q-Former requested but the adapter was trained without it.')
        qformer_text = saved_qformer_text(adapter)
    if qformer_text and not (qformer_lora or adapter):
        raise ValueError('The question-aware Q-Former is trained with Q-Former LoRA (branch G).')
    from backbone import LAVIS_VIT_L_LAYERS
    if adapter:
        stored = saved_vit_layers(adapter)
        if vit_layers is not None and vit_layers != stored:
            raise ValueError(f'Adapter was trained with {stored} ViT blocks, not {vit_layers}.')
        vit_layers = stored
    vit_layers = LAVIS_VIT_L_LAYERS if vit_layers is None else vit_layers
    backbone = OfficialBackbone(ROOT/'03_DuLieu/model_cache/blip2_vitL', qformer_text=qformer_text,
                                vit_layers=vit_layers)
    config = T5Config.from_pretrained('google/flan-t5-xl', dense_act_fn='gelu')
    compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if qlora:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=compute)
        backbone.t5_model = T5ForConditionalGeneration.from_pretrained('google/flan-t5-xl',
            config=config, quantization_config=quant, torch_dtype=compute, device_map={'': 0})
    else:
        backbone.t5_model = T5ForConditionalGeneration.from_pretrained('google/flan-t5-xl',
            config=config, torch_dtype=compute).to('cuda')
    if qlora:
        backbone.t5_model = prepare_quantized_base(backbone.t5_model)
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    # LAVIS giữ trọng số ViT ở FP32 và dùng autocast khi tính prefix.
    # Ép trọng số xuống FP16 sớm sẽ làm thay đổi phép tính khi đối chiếu.
    for name in ['visual_encoder', 'ln_vision', 'Qformer', 't5_proj']:
        getattr(backbone, name).to('cuda', dtype=torch.float32)
    backbone.query_tokens.data = backbone.query_tokens.data.to('cuda', dtype=torch.float32)
    saved_qformer = bool(adapter) and (Path(adapter)/QFORMER_LORA_FILE).is_file()
    if qformer_lora and adapter and not saved_qformer:
        raise ValueError('Q-Former LoRA requested but the adapter folder has none; use a fresh run.')
    if saved_qformer:
        backbone.Qformer = load_qformer_lora(backbone.Qformer, adapter, trainable=train)
    elif qformer_lora:
        if not train:
            raise ValueError('A fresh Q-Former LoRA is only meaningful for training.')
        backbone.Qformer = attach_qformer_lora(backbone.Qformer, rank=qformer_rank)
    backbone.Qformer.to('cuda', dtype=torch.float32)
    if adapter:
        backbone.t5_model = PeftModel.from_pretrained(backbone.t5_model, adapter, is_trainable=train)
    elif train:
        if not qlora:
            raise ValueError('Main training is QLoRA. Use quantized mode for the teacher-aligned run.')
        backbone.t5_model = attach_lora(backbone.t5_model, rank, quantized=True, targets=t5_targets)
    if train:
        backbone.t5_model.config.use_cache = False
        backbone.t5_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
    model = VisualT5(backbone, backbone.process_image)
    model.train(train)
    return model


def environment() -> dict:
    """Trả về phiên bản thư viện và thông tin GPU để ghi lại môi trường thực nghiệm."""
    versions = {}
    for package in ['torch', 'transformers', 'peft', 'accelerate', 'bitsandbytes']:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {'backbone': BACKBONE, 'versions': versions, 'cuda': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'vram_gib': torch.cuda.get_device_properties(0).total_memory/2**30 if torch.cuda.is_available() else None}
