# Adopted from https://github.com/lm-sys/FastChat. Below is the original copyright:
# Adopted from tatsu-lab@stanford_alpaca. Below is the original copyright:
#    Copyright 2023 Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.

import os
import logging
import pathlib
import torch
import transformers
import sys
from pathlib import Path
import pdb
import transformers.utils.import_utils
import transformers.trainer
import transformers.modeling_utils
from safetensors.torch import load_file
import json
import deepspeed

# 1. Overwrite the function at its source
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

# 2. Overwrite the imported references in the modules that actually execute it!
if hasattr(transformers.trainer, 'check_torch_load_is_safe'):
    transformers.trainer.check_torch_load_is_safe = lambda: None
    
if hasattr(transformers.modeling_utils, 'check_torch_load_is_safe'):
    transformers.modeling_utils.check_torch_load_is_safe = lambda: None

project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from trainer import replace_qwen2_vl_attention_class

from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMoeForConditionalGeneration
)
from qwenvl.data.data_processor import make_supervised_data_module
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)
from transformers import AutoProcessor, Trainer
import torch
import torch.nn as nn
import torch.nn.functional as F
import types
from transformers import Dinov2Model

class DualVisionEncoder(nn.Module):
    def __init__(self, qwen_visual, dino_model_name="facebook/dinov2-base"):
        super().__init__()
        self.qwen_visual = qwen_visual

        device = next(qwen_visual.parameters()).device
        dtype = next(qwen_visual.parameters()).dtype

        self.dino_model = Dinov2Model.from_pretrained(
            dino_model_name
        ).to(device=device, dtype=dtype)

        qwen_out_dim = qwen_visual.merger.mlp[-1].out_features
        dino_dim = self.dino_model.config.hidden_size

        self.dino_projector = nn.Sequential(
            nn.Linear(dino_dim , dino_dim),
            nn.GELU(),
            nn.Linear(dino_dim, qwen_out_dim),
        ).to(device=device, dtype=dtype)
    
    
    def forward(self, hidden_states, grid_thw, **kwargs):
        # pv shape: [num_patches, 1176]
        # 1176 = 3 * 2 * 14 * 14

        # But first you need to know the original grid dimensions (H, W in patches)
        # from grid_thw, e.g. grid_thw = [1, grid_h, grid_w]
        num_patches, _ = hidden_states.shape
        grid_h, grid_w = grid_thw[0][1].item(), grid_thw[0][2].item()
        # reshape back to patch grid
        merge_size = 2
        num_merge_h = grid_h // merge_size  # 8 // 2 = 4
        num_merge_w = grid_w // merge_size  # 12 // 2 = 6

        # patches are ordered as [num_merge_h, num_merge_w, merge_size, merge_size, ...]
        image = hidden_states.reshape(num_merge_h, num_merge_w, merge_size, merge_size, 3, 2, 14, 14)
        image = image[:, :, :, :, :, 0, :, :]   # drop temporal dim -> [4, 6, 2, 2, 3, 14, 14]
        image = image.permute(4, 0, 2, 5, 1, 3, 6).contiguous()
        # -> [3, num_merge_h, merge_size, 14, num_merge_w, merge_size, 14]
        image = image.reshape(3, grid_h * 14, grid_w * 14)  # [3, 112, 168]
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1).to(image.device)
        std  = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1).to(image.device)

        image = image * std + mean  # denormalize back to [0, 1]
        image = image.clamp(0, 1)
        image = image.unsqueeze(0)  # [1, 3, H, W]

        # 1. Forward original Qwen visual tower
        qwen_embeds = self.qwen_visual(hidden_states=hidden_states, grid_thw=grid_thw, **kwargs)
        # 2. Forward DINO tower
        dino_inputs = image  # Add batch and seq dims
        dino_outputs = self.dino_model(pixel_values=dino_inputs, output_hidden_states=True)
        hidden_states = dino_outputs.hidden_states
        # use CLS from last hidden state
        cls_tokens = hidden_states[-1][:, 0, :]  # [B, D_dino]
        dino_proj = self.dino_projector(cls_tokens)  # [B, D_qwen]

        # expand per-token to match qwen_embeds ([N_total_tokens, D_qwen])
        expanded = dino_proj.expand(qwen_embeds.shape[0], -1)
        expanded = expanded.to(qwen_embeds.dtype).to(qwen_embeds.device)
        fused = qwen_embeds + expanded
        return fused

    def __getattr__(self, name):
        """Pass through missing attributes (like .merger) to Qwen to prevent HF trainer crashes."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.qwen_visual, name)
    

def inject_dual_vision(model, dino_model_name="facebook/dinov2-base"):
    model.model.visual = DualVisionEncoder(
        model.model.visual,
        dino_model_name=dino_model_name
    )
    return model


local_rank = None


def rank0_print(*args):
    if local_rank == 0:
        print(*args)


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""

    if trainer.deepspeed:
        torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa

# APPLICABLE - Alignment stage
def set_model(model_args, model):
    if model_args.tune_mm_vision:
        print("Enabling training for visual tower")
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
    else:
        print("Freezing visual tower")
        for n, p in model.visual.named_parameters():
            p.requires_grad = False
    if model_args.tune_mm_mlp:
        print("Enabling training for visual merger MLP and dino projector")
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
        if hasattr(model.model.visual, 'dino_projector'):
            for n, p in model.model.visual.dino_projector.named_parameters():
                p.requires_grad = True
    else:
        print("Freezing visual merger MLP and dino projector")
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False
        if hasattr(model.model.visual, 'dino_projector'):
            for n, p in model.model.visual.dino_projector.named_parameters():
                p.requires_grad = False

    if model_args.tune_mm_llm:
        print("Enabling training for language model and LM head")
        for n, p in model.language_model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
    else:
        print("Freezing language model and LM head")
        for n, p in model.language_model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False
# APPLICABLE
def print_trainable_parameters(model):
    """Print a concise list of parameters that have requires_grad=True."""
    total_params = 0
    trainable_params = 0
    names = []
    for n, p in model.named_parameters():
        num = p.numel()
        total_params += num
        if p.requires_grad:
            trainable_params += num
            names.append((n, tuple(p.shape), num))

    print(f"Trainable params: {trainable_params:,} / {total_params:,} ({trainable_params/total_params:.6f})")
    # print up to 200 parameter names to avoid flooding logs
    # for n, shape, num in names[:200]:
        #print(f"  {n}: shape={shape}, params={num:,}")
    # if len(names) > 200:
        # print(f"  ... and {len(names)-200} more trainable parameters")

# APPLICABLE
def train(attn_implementation="sdpa"):
    global local_rank

    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)
    print(f"Loading model from '{model_args.model_name_or_path}'")
    
    if model_args.model_name_or_path == "/data1/hbshim/Qwen3-VL/qwen-vl-finetune/output_alignment":
        print("Checkpoint detected, loading as Qwen2.5-VL")
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2.5vl"

    elif model_args.model_name_or_path == "/data1/hbshim/Qwen3-VL/qwen-vl-finetune/output_alignment_dual":
        from deepspeed import zero

        def load_weights_zero3(model, weights_dict):
            """Load weights into a ZeRO-3 partitioned model."""
            for name, param in model.named_parameters():
                if name in weights_dict:
                    with zero.GatheredParameters([param], modifier_rank=0):
                        if torch.distributed.get_rank() == 0:
                            param.data.copy_(weights_dict[name].to(param.device, param.dtype))

        path = f"{model_args.model_name_or_path}/checkpoint-3"
    
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            attn_implementation=attn_implementation,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        model = inject_dual_vision(model)

        # load only the weights that actually changed in phase 1
        index_file = os.path.join(path, "model.safetensors.index.json")
        with open(index_file) as f:
            index = json.load(f)
        shard_files = set(index["weight_map"].values())
        raw_state_dict = {}
        for shard in shard_files:
            raw_state_dict.update(load_file(os.path.join(path, shard), device="cpu"))
        
        def remap_keys(state_dict):
            new_state_dict = {}
            for k, v in state_dict.items():
                if k.startswith("visual."):
                    new_k = "model." + k  # visual.* -> model.visual.*
                elif k.startswith("model.layers."):
                    new_k = k.replace("model.layers.", "model.language_model.layers.")
                elif k.startswith("model.embed_tokens."):
                    new_k = k.replace("model.embed_tokens.", "model.language_model.embed_tokens.")
                elif k.startswith("model.norm."):
                    new_k = k.replace("model.norm.", "model.language_model.norm.")
                elif k == "lm_head.weight":
                    new_k = k
                else:
                    new_k = k
                new_state_dict[new_k] = v
            return new_state_dict

        remapped = remap_keys(raw_state_dict)
        # only load changed weights
        changed_weights = {k: v for k, v in remapped.items() 
                        if "dino_projector" in k or "merger" in k}
        
        load_weights_zero3(model, changed_weights)
        data_args.model_type = "qwen2.5vl"


    # N/A
    elif "qwen3" in model_args.model_name_or_path.lower() and "a" in Path(model_args.model_name_or_path.rstrip("/")).name.lower():
        model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen3" in model_args.model_name_or_path.lower():
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen3vl"
    elif "qwen2.5" in model_args.model_name_or_path.lower():
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        model = inject_dual_vision(model)
        data_args.model_type = "qwen2.5vl"
    else:
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_implementation,
            dtype=(torch.bfloat16 if training_args.bf16 else None),
        )
        data_args.model_type = "qwen2vl"

    print(f'the initlized model is {model_args.model_name_or_path} the class is {model.__class__.__name__}')
    
    # N/A
    if data_args.data_flatten or data_args.data_packing:
        replace_qwen2_vl_attention_class()
    model.config.use_cache = False

    # N/A
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:

            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)

            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # Load tokenizer first with the mistral regex fix, then load the processor
    print("Loading tokenizer")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        'Qwen/Qwen2.5-VL-3B-Instruct',
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=False,
        fix_mistral_regex=True,
    )

    print("Loading processor")
    processor = AutoProcessor.from_pretrained(
        'Qwen/Qwen2.5-VL-3B-Instruct',
        fix_mistral_regex=True
    )

    # Ensure the processor uses the tokenizer instance with the fixed regex
    try:
        processor.tokenizer = tokenizer
    except Exception:
        pass

    # LoRA for instruction tuning
    if training_args.lora_enable:
        from peft import LoraConfig, get_peft_model, TaskType
        print("LoRA enabled")

        for p in model.parameters():
            p.requires_grad = False
        lora_config = LoraConfig(
            r=training_args.lora_r or 64,
            lora_alpha=training_args.lora_alpha or 128,
            lora_dropout=training_args.lora_dropout or 0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "visual.merger.mlp.0", "visual.merger.mlp.2", "visual.dino_projector.0", "visual.dino_projector.2"],  # Qwen 的 attention 线性层
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_config)
    # Full fine-tuning for alignment stage
    else:
        set_model(model_args, model)
        if torch.distributed.get_rank() == 0:
            model.visual.print_trainable_parameters()
            model.model.print_trainable_parameters()
    
    data_module = make_supervised_data_module(processor, data_args=data_args)
    # Callback to synchronize cache flushes across ranks
    from transformers import TrainerCallback, TrainerControl, TrainerState

    class CacheSyncCallback(TrainerCallback):
        def __init__(self, every_steps: int = 1):
            self.every_steps = every_steps

        def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
            step = int(state.global_step)
            if self.every_steps > 0 and step % self.every_steps == 0 and step > 0:
                # First, synchronize all ranks
                try:
                    import torch.distributed as dist
                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()
                except Exception:
                    pass

                # Then empty caches using accelerate if available, else torch.cuda
                try:
                    from accelerate import get_accelerator
                    acc = get_accelerator()
                    try:
                        acc.wait_for_everyone()
                    except Exception:
                        pass
                    try:
                        acc.empty_cache()
                        print("Cache flushed using accelerate.empty_cache()")
                    except Exception:
                        try:
                            import torch
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                                print("Cache flushed using torch.cuda.empty_cache()")
                        except Exception:
                            pass
                except Exception:
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            print("Cache flushed using torch.cuda.empty_cache()")
                    except Exception:
                        pass
                # Ensure all ranks wait until caches are flushed
                try:
                    import torch.distributed as dist
                    if dist.is_available() and dist.is_initialized():
                        dist.barrier()
                except Exception:
                    pass

    cache_sync_steps = getattr(training_args, 'cache_sync_steps', None)
    if cache_sync_steps is None:
        # default: flush every 1000 steps if not specified
        cache_sync_steps = 1

    cache_callback = CacheSyncCallback(every_steps=int(cache_sync_steps))

    trainer = Trainer(
        model=model, processing_class=tokenizer, args=training_args, callbacks=[cache_callback], **data_module
    )
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        logging.info("checkpoint found, resume training")
        trainer.train(resume_from_checkpoint=False)
    else:
        trainer.train()
    trainer.save_state()

    model.config.use_cache = True

    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    processor.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    train()
