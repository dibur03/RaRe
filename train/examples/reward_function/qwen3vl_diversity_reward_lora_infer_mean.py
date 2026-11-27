# Copyright 2025 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Qwen3VL diversity reward (EasyR1) — LoRA-only embeddings + LogMeanExp.

Combines format and diversity scores.
Backend: Qwen3VLEmbedder with optional Peft LoRA, mean/last pooling, no MLP.
"""

import re
import os
import sys
import torch
import torch.nn as nn
from typing import Any, Optional, List, Tuple
from peft import PeftModel

# Add this directory for importing qwen3_vl_embedding
sys.path.insert(0, os.path.dirname(__file__))

# Add Qwen3-VL-Embedding-2B scripts path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'Qwen3-VL-Embedding-2B', 'scripts'))

# Monkey-patch process_vision_info to handle unsupported parameters
_patched_func = None
try:
    from qwen_vl_utils.vision_process import process_vision_info as _original_process_vision_info
    import qwen_vl_utils.vision_process
    
    def _patched_process_vision_info(*args, **kwargs):
        kwargs.pop('image_patch_size', None)
        kwargs.pop('return_video_metadata', None)
        kwargs.pop('return_video_kwargs', None)
        result = _original_process_vision_info(*args, **kwargs)
        if isinstance(result, tuple):
            if len(result) == 2:
                images, video_inputs = result
                video_kwargs = {'do_sample_frames': False}
                return images, video_inputs, video_kwargs
            elif len(result) == 3:
                return result
            else:
                return result[0] if len(result) > 0 else None, result[1] if len(result) > 1 else None, {'do_sample_frames': False}
        else:
            return result, None, {'do_sample_frames': False}
    
    qwen_vl_utils.vision_process.process_vision_info = _patched_process_vision_info
    _patched_func = _patched_process_vision_info
except ImportError:
    pass

import qwen3_vl_embedding
if _patched_func is not None:
    qwen3_vl_embedding.process_vision_info = _patched_func

from qwen3_vl_embedding import Qwen3VLEmbedder

# Metadata
REWARD_NAME = "qwen3vl_diversity_lora_infer_mean"
REWARD_TYPE = "batch"  # batch scoring mode

# Model config (overridden by compute_score embedding_model_path / lora_checkpoint / pooling_type)
EMBEDDING_MODEL_PATH = os.environ.get("EMBEDDING_MODEL_PATH", "").strip()
# LoRA adapter dir only; empty = base model only
LORA_CHECKPOINT = os.environ.get("REWARD_LORA_CHECKPOINT", "").strip()
POOLING_TYPE = os.environ.get("POOLING_TYPE", "mean").strip().lower() or "mean"

# Cache embedding model singleton
_cached_model = None
_cached_device = None
_cached_gpu_id: Optional[int] = None
_cached_embed_key: Optional[Tuple[str, str, str]] = None  # (model_path, lora_dir_or_empty, pooling)

# Per compute_score embedding config (_get_embedding_model reads these)
_runtime_model_path: str = EMBEDDING_MODEL_PATH
_runtime_lora_checkpoint: Optional[str] = LORA_CHECKPOINT.strip() if LORA_CHECKPOINT.strip() else None
_runtime_pooling: str = POOLING_TYPE.lower()


class Qwen3VLEmbeddingModelWithLoRA(nn.Module):
    """Matches ms-swift ov_sgg eval Stage0 LoRA wrapper: optional LoRA, mean/last pooling, no MLP."""

    def __init__(
        self,
        model_path: str,
        lora_checkpoint: Optional[str] = None,
        use_image: bool = False,
        gpu_id: Optional[int] = None,
        pooling_type: str = 'mean',
    ):
        super().__init__()
        self.use_image = use_image
        self.pooling_type = pooling_type.lower()
        if self.pooling_type not in ('mean', 'last'):
            raise ValueError(f"pooling_type must be 'mean' or 'last', got: {pooling_type}")

        gpu_prefix = f"[GPU{gpu_id}] " if gpu_id is not None else ""

        self.embedder = Qwen3VLEmbedder(
            model_name_or_path=model_path,
            max_length=8192,
            **{},
        )

        use_lora = lora_checkpoint and str(lora_checkpoint).strip()
        if use_lora:
            ckpt = str(lora_checkpoint).strip()
            print(f"{gpu_prefix}📂 Loading LoRA checkpoint from: {ckpt}")
            if not os.path.exists(ckpt):
                raise ValueError(f"LoRA checkpoint not found: {ckpt}")
            adapter_config_path = os.path.join(ckpt, "adapter_config.json")
            if not os.path.exists(adapter_config_path):
                raise ValueError(f"adapter_config.json not found in checkpoint: {ckpt}")
            self.embedder.model = PeftModel.from_pretrained(
                self.embedder.model,
                ckpt,
                is_trainable=False,
            )
            print(f"{gpu_prefix}✅ LoRA checkpoint loaded successfully")
        else:
            print(f"{gpu_prefix}📂 No LoRA: using base model only from {model_path}")

        self.embedder.model.eval()
        for param in self.embedder.model.parameters():
            param.requires_grad = False

    @staticmethod
    def _pooling_mean(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        masked_hidden = hidden_state * attention_mask.unsqueeze(-1).float()
        sum_hidden = masked_hidden.sum(dim=1)
        sum_mask = attention_mask.sum(dim=1, keepdim=True).float()
        sum_mask = torch.clamp(sum_mask, min=1e-9)
        return sum_hidden / sum_mask

    @staticmethod
    def _pooling_last_token(hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        seq_lengths = attention_mask.sum(dim=1)
        last_indices = (seq_lengths - 1).clamp(min=0).long()
        batch_size = hidden_state.size(0)
        return hidden_state[torch.arange(batch_size, device=hidden_state.device), last_indices, :]

    def encode_text(self, texts: List[str], images: Optional[List[Optional[str]]] = None) -> torch.Tensor:
        if not texts:
            raise ValueError("encode_text received empty texts list")
        batch_inputs = []
        for i, text in enumerate(texts):
            text_value = text.strip() if text and text.strip() else "NULL"
            image_path = images[i] if images is not None else None
            if self.use_image and image_path and os.path.exists(image_path):
                batch_inputs.append({'text': text_value, 'image': image_path})
            else:
                batch_inputs.append({'text': text_value, 'image': None})

        self.embedder.model.eval()
        conversations = []
        for ele in batch_inputs:
            conv = self.embedder.format_model_input(
                text=ele.get('text'),
                image=ele.get('image'),
                video=ele.get('video'),
                instruction=ele.get('instruction'),
                fps=ele.get('fps'),
                max_frames=ele.get('max_frames'),
            )
            conversations.append(conv)

        processed_inputs = self.embedder._preprocess_inputs(conversations)
        processed_inputs = {k: v.to(self.embedder.model.device) for k, v in processed_inputs.items()}

        with torch.no_grad():
            outputs = self.embedder.model(**processed_inputs)
            mask = processed_inputs.get('attention_mask')
            if self.pooling_type == 'last':
                embeddings = self._pooling_last_token(outputs.last_hidden_state, mask)
            else:
                embeddings = self._pooling_mean(outputs.last_hidden_state, mask)
        return embeddings


def _restore_cuda_visibility():
    """
    Restore CUDA device visibility
    
    When Ray sets num_gpus=0 it may set CUDA_VISIBLE_DEVICES="", 
    blocking GPU access. Detect and restore GPU visibility.
    
    Returns:
        bool: whether GPU access was restored
    """
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', None)
    reward_cuda_visible = os.environ.get('REWARD_CUDA_VISIBLE_DEVICES', None)
    
    # Empty CUDA_VISIBLE_DEVICES (Ray): restore GPU access
    if cuda_visible == '':
        print("🔧 Detected CUDA_VISIBLE_DEVICES='' (Ray assigned no GPU)")
        if reward_cuda_visible:
            print(f"🔧 Using REWARD_CUDA_VISIBLE_DEVICES={reward_cuda_visible} to restore GPU access...")
            os.environ['CUDA_VISIBLE_DEVICES'] = reward_cuda_visible
        else:
            print("🔧 Removing CUDA_VISIBLE_DEVICES to restore GPU access...")
            del os.environ['CUDA_VISIBLE_DEVICES']
        
        # CUDA may re-init
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            print(f"✅ GPU access restored, {num_gpus} GPU(s) visible")
            return True
        else:
            print("⚠️  Failed to restore GPU access; CUDA still unavailable")
            return False
    elif cuda_visible is None:
        # CUDA_VISIBLE_DEVICES unset: all GPUs visible
        return torch.cuda.is_available()
    else:
        # CUDA_VISIBLE_DEVICES set to specific GPU id(s)
        return torch.cuda.is_available()


def _select_best_gpu() -> int:
    """
    Pick the GPU with least memory use for embedding inference
    
    Load-balancing so embedding jobs do not all pile onto GPU 0.
    
    Returns:
        int: selected GPU id
    """
    try:
        num_gpus = torch.cuda.device_count()
        if num_gpus == 0:
            return 0
        
        # Collect per-GPU memory use
        gpu_memory_used = []
        for i in range(num_gpus):
            try:
                # allocated bytes
                allocated = torch.cuda.memory_allocated(i)
                # reserved bytes
                cached = torch.cuda.memory_reserved(i)
                # total used
                total_used = allocated + cached
                gpu_memory_used.append((i, total_used))
            except Exception:
                # On failure, treat as infinitely large
                gpu_memory_used.append((i, float('inf')))
        
        # Pick minimum-memory GPU
        best_gpu = min(gpu_memory_used, key=lambda x: x[1])[0]
        
        # Debug: print per-GPU memory
        print(f"📊 GPU memory usage:")
        for gpu_id, mem_used in gpu_memory_used:
            mem_mb = mem_used / (1024 * 1024) if mem_used != float('inf') else -1
            marker = " <- selected" if gpu_id == best_gpu else ""
            print(f"   GPU {gpu_id}: {mem_mb:.1f} MB{marker}")
        
        return best_gpu
    except Exception as e:
        print(f"⚠️  Could not pick best GPU, defaulting to GPU 0: {e}")
        return 0


def _get_target_device(device: str = 'cuda') -> torch.device:
    """
    Resolve target device for tensors
    
    Args:
        device: device string, e.g. cuda, cuda:0, or cpu
    
    Returns:
        torch.device
    """
    global _cached_gpu_id
    
    if 'cuda' not in device.lower() or not torch.cuda.is_available():
        return torch.device('cpu')
    
    # Explicit cuda:N in device string
    if ':' in device:
        gpu_id = int(device.split(':')[1])
        return torch.device(f'cuda:{gpu_id}')
    
    # Honor CUDA_VISIBLE_DEVICES
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if cuda_visible and cuda_visible != '':
        # Ray env: use logical cuda:0
        return torch.device('cuda:0')
    
    # Cached GPU id
    if _cached_gpu_id is not None:
        return torch.device(f'cuda:{_cached_gpu_id}')
    
    # Else load-balanced GPU
    _cached_gpu_id = _select_best_gpu()
    return torch.device(f'cuda:{_cached_gpu_id}')


def _get_embedding_model(device: str = 'cuda'):
    """
    Qwen3VLEmbeddingModelWithLoRA singleton; reload if config or device changes.
    """
    global _cached_model, _cached_device, _cached_gpu_id, _cached_embed_key

    embed_key = (_runtime_model_path, _runtime_lora_checkpoint or "", _runtime_pooling)
    if _cached_model is not None and _cached_device == device and _cached_embed_key == embed_key:
        return _cached_model

    try:
        _restore_cuda_visibility()

        use_cuda = torch.cuda.is_available() and ('cuda' in device.lower())

        if use_cuda:
            num_gpus = torch.cuda.device_count()

            if num_gpus > 0:
                cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')

                if cuda_visible and cuda_visible != '':
                    selected_gpu = 0
                    print(f"🔧 Using Ray-assigned GPU (CUDA_VISIBLE_DEVICES={cuda_visible})")
                else:
                    selected_gpu = _select_best_gpu()
                    print(f"🔧 Load balance: selected GPU {selected_gpu} ({num_gpus} GPU(s) available)")

                _cached_gpu_id = selected_gpu
            else:
                use_cuda = False
        else:
            _cached_gpu_id = None

        print(f"📦 Loading embedding model (LoRA-only, pooling={_runtime_pooling}):")
        print(f"   - model_path: {_runtime_model_path}")
        print(f"   - lora_checkpoint: {_runtime_lora_checkpoint or '(none)'}")
        print(f"   - device: {device}")

        model = Qwen3VLEmbeddingModelWithLoRA(
            model_path=_runtime_model_path,
            lora_checkpoint=_runtime_lora_checkpoint,
            use_image=False,
            gpu_id=_cached_gpu_id,
            pooling_type=_runtime_pooling,
        )

        target_device = _get_target_device(device)
        model = model.to(target_device)
        model.eval()

        print(f"✅ Embedding model on {target_device}")

        _cached_model = model
        _cached_device = device
        _cached_embed_key = embed_key

        return model
    except Exception as e:
        print(f"⚠️  Error loading embedding model: {e}")
        import traceback
        traceback.print_exc()
        _cached_model = None
        _cached_device = None
        _cached_embed_key = None
        return None


def _encode_text_batch(texts: list[str], device: str = 'cuda') -> torch.Tensor:
    """
    Batch-encode text with Qwen3VLEmbeddingModelWithLoRA (hidden dim, no MLP).

    Args:
        texts: list of texts
        device: device string

    Returns:
        torch.Tensor: [batch_size, hidden_dim] text embeddings
    """
    # Get embedding model
    model = _get_embedding_model(device)
    if model is None:
        return None
    
    # Batch encode (no images)
    try:
        embeddings = model.encode_text(texts, images=None)  # [batch_size, hidden_dim]
        
        # Target device for output tensors
        target_device = _get_target_device(device)
        
        # Move embeddings to target device
        embeddings = embeddings.to(target_device)
        
        return embeddings
    except Exception as e:
        print(f"⚠️  Error batch-encoding text: {e}")
        import traceback
        traceback.print_exc()
        return None


def _enhance_positive_reward(
    standard_reward: float, 
    base_reward: float = 0.3,
    target_reward: float = 1.0,
    target_x: float = 0.1,
    alpha: float = 1.0,
    beta: float = 0.5,
    epsilon: float = 0.001,
    exp_growth_rate: float = 3.0,
    scale_factor: float = 1.5
) -> float:
    """
    Sharpen positive diversity rewards (exponential shaping).

    Non-positive values unchanged. Positives rise smoothly from 0 to base_reward,
    then grow quickly in [0, target_x], reach up to target_reward * scale_factor at
    target_x, and keep boosting beyond. Continuous everywhere for stable training.

  Pieces:
    - standard_reward <= 0: unchanged
    - 0 < standard_reward <= epsilon: linear 0 -> base_reward
    - epsilon < standard_reward <= target_x: exponential to target_reward * scale_factor
    - standard_reward > target_x: extra exponential boost

    Args:
        standard_reward: raw reward score
        base_reward: positive floor (default 0.3)
        target_reward: knee target (default 1.0)
        target_x: knee x (default 0.1)
        alpha: post-knee boost strength (default 1.0)
        beta: mixing weight for exponential term (default 0.5)
        epsilon: smooth band near 0 (default 0.001)
        exp_growth_rate: growth in [epsilon, target_x] (default 3.0)
        scale_factor: multiplier at target_x (default 1.5)

    Returns:
        float: shaped reward (continuous everywhere)
    """
    import math
    
    if standard_reward < 0:
        # negative unchanged
        return standard_reward
    elif standard_reward == 0:
        # 0 maps to 0
        return 0.0
    elif standard_reward <= epsilon:
        # linear [0, epsilon] -> base_reward
        # continuous at 0 and epsilon
        enhanced_reward = base_reward * (standard_reward / epsilon)
        return enhanced_reward
    elif standard_reward <= target_x:
        # exponential [epsilon, target_x]
        # fast growth early and late
        # base_reward + (max - base) * (exp(k*norm)-1)/(exp(k)-1)
        # continuous at epsilon
        # at target_x: reward = target_reward * scale_factor
        normalized = (standard_reward - epsilon) / (target_x - epsilon)  # normalize to [0, 1]
        max_reward_at_target = target_reward * scale_factor  # max at target_x
        # exp shaping on [0,1]
        exp_numerator = math.exp(exp_growth_rate * normalized) - 1
        exp_denominator = math.exp(exp_growth_rate) - 1
        enhanced_reward = base_reward + (max_reward_at_target - base_reward) * (exp_numerator / exp_denominator)
        return enhanced_reward
    else:
        # beyond target_x: extra exponential boost
        # max_at_target + excess * (1 + beta * (exp(alpha*excess)-1)); continuous at target_x
        max_reward_at_target = target_reward * scale_factor  # reward at target_x
        excess = standard_reward - target_x  # excess beyond target_x
        exponential_term = math.exp(alpha * excess) - 1
        enhanced_reward = max_reward_at_target + excess * (1 + beta * exponential_term)
        return enhanced_reward


def compute_diversity_reward(
    completions: list[str],
    device: str = 'cuda',
    num_generations: int = 8,
    margin: float = 1.0,
    temperature: float = 0.1,  # temperature (lower ~ max, higher ~ mean); try 0.05–0.2
    base_reward: float = 0.2,
    target_reward: float = 1.0,
    target_x: float = 0.1,
    alpha: float = 2.0,
    beta: float = 0.5,
    exp_growth_rate: float = 3.0,
    scale_factor: float = 1.5
) -> list[float]:
    """
    Diversity reward: margin - SoftScore, SoftScore = tau * (logsumexp(sim/tau) - log N)
    
    Encourages distinct CoTs across samples, discouraging generic answers.
    LogMeanExp + temperature weights negatives (focus on max but smooth).
    Batched matrix math for all CoT diversity scores.
    
    Steps:
    1. group completions by num_generations per prompt
    2. similarity matrix via matmul
    3. mask same-sample pairs
    4. count negatives N per row
    5. LogMeanExp over cross-sample similarities
    6. diversity_reward = margin - SoftScore (SoftScore ~ [-1,1])
    7. shape positives and min-max normalize to [0,1]
    
    Exponential shaping on positives; 
    fast rise in [0,target_x]; at target_x up to 
    target_reward * scale_factor; beyond target_x further boost.
    Non-positive unchanged; shaping is continuous.
    
    Args:
        completions: generated CoT strings
        device: device string
        num_generations: completions per prompt (default 8)
        margin: margin (default 1.0)
        temperature: temperature (default 0.1); try 0.05–0.2
        base_reward: positive floor (default 0.2)
        target_reward: knee target (default 1.0)
        target_x: knee x (default 0.1)
        alpha: post-knee boost (default 2.0)
        beta: mixing weight (default 0.5)
        exp_growth_rate: growth in [epsilon, target_x] (default 3.0)
        scale_factor: multiplier at target_x (default 1.5)
    
    Returns:
        list[float]: per-completion diversity in [0,1]
    """
    # completions length multiple of num_generations
    if len(completions) % num_generations != 0:
        print(f"⚠️  Warning: len(completions)={len(completions)} not divisible by num_generations({num_generations})")
        return [0.0] * len(completions)
    
    # resolve device
    target_device = _get_target_device(device)
    
    # encode all CoTs
    cot_vectors = _encode_text_batch(completions, device)  # [batch_size, hidden_dim]
    
    # ensure encode succeeded
    if cot_vectors is None:
        return [0.0] * len(completions)
    
    # move embeddings to device
    cot_vectors = cot_vectors.to(target_device)
    
    # L2-normalize for cosine similarity
    cot_vectors = torch.nn.functional.normalize(cot_vectors, p=2, dim=1)
    
    # batch grouping
    num_samples = len(completions) // num_generations
    batch_size = len(completions)
    
    # single prompt in batch -> zero diversity
    if num_samples <= 1:
        return [0.0] * batch_size
    
    # ============================================
    # batched LogMeanExp
    # ============================================
    
    # 1. similarity matrix
    # cot_vectors: [batch_size, hidden_dim]
    # similarity_matrix: [batch_size, batch_size]
    # normalized -> cosine via matmul
    similarity_matrix = torch.matmul(cot_vectors, cot_vectors.T)  # [batch_size, batch_size]
    
    # 2. same-sample mask
    # sample index vector
    sample_indices = torch.arange(batch_size, device=target_device) // num_generations  # [batch_size]
    
    # same sample when indices equal
    # same_sample_mask marks in-prompt pairs
    same_sample_mask = sample_indices.unsqueeze(1) == sample_indices.unsqueeze(0)
    
    # 3. count negatives N per row
    # negatives = ~same_sample per row
    # usually batch_size - num_generations
    num_negatives = (~same_sample_mask).sum(dim=1).float()  # [batch_size]
    
    # clamp for stability
    num_negatives = num_negatives.clamp(min=1.0)
    
    # 4. mask same-sample sims to -inf
    similarity_matrix_masked = similarity_matrix.clone()
    similarity_matrix_masked[same_sample_mask] = -float('inf')
    
    # 5. LogMeanExp with temperature
    # core: tau * (logsumexp(x/tau) - log N)
    # scaling by temperature
    scaled_sims = similarity_matrix_masked / temperature
    
    # log_sum_exp
    lse = torch.logsumexp(scaled_sims, dim=1)  # [batch_size]
    
    # subtract log N and rescale
    # soft_max_similarity ~ [-1,1]
    soft_max_similarity = temperature * (lse - torch.log(num_negatives))  # [batch_size]
    
    # clamp soft_max_similarity
    # small batch + high sim -> soft_max ~ 1
    # can make diversity_reward negative
    soft_max_similarity = torch.clamp(soft_max_similarity, min=-1.0, max=1.0)
    
    # small batch: shrink effective margin
    # num_samples < 8 -> margin adjustment
    # keeps rewards in a sane range
    if num_samples < 8:
        # lower margin when batch is small
        # smaller num_samples -> larger adjustment
        margin_adjustment = 1.0 - (8 - num_samples) * 0.05  # floor adjustment 0.6
        margin_adjustment = max(0.6, margin_adjustment)
        effective_margin = margin * margin_adjustment
    else:
        effective_margin = margin
    
    # debug batch/margin (first call)
    if not hasattr(compute_diversity_reward, '_debug_margin_printed'):
        print(f"🔍 [diversity reward debug] batch_size={batch_size}, num_samples={num_samples}, num_negatives={num_negatives[0].item():.1f}")
        if num_samples < 8:
            print(f"🔍 [diversity reward debug] small batch: margin={margin}, effective_margin={effective_margin:.4f}, margin_adjustment={margin_adjustment:.4f}")
        compute_diversity_reward._debug_margin_printed = True
    
    # 6. raw diversity reward
    # Reward = effective_margin - SoftScore
    # low soft_max -> positive reward
    # clamped soft_max + adjusted margin
    standard_diversity_rewards = effective_margin - soft_max_similarity
    
    # 7. shape each diversity score
    rewards = []
    for standard_reward in standard_diversity_rewards:
        diversity_reward = _enhance_positive_reward(
            standard_reward.item(), 
            base_reward=base_reward,
            target_reward=target_reward,
            target_x=target_x,
            alpha=alpha, 
            beta=beta,
            exp_growth_rate=exp_growth_rate,
            scale_factor=scale_factor
        )
        rewards.append(diversity_reward)
    
    # 8. min-max to [0,1]
    # format penalty may set -1.0
    rewards_tensor = torch.tensor(rewards, device=target_device)
    reward_min = rewards_tensor.min().item()
    reward_max = rewards_tensor.max().item()
    
    # identical rewards -> 0.5
    if reward_max <= reward_min:
        normalized_rewards = [0.5] * len(rewards)
    else:
        # linear normalize [0,1]
        normalized_rewards_tensor = (rewards_tensor - reward_min) / (reward_max - reward_min)
        # clip numeric drift
        normalized_rewards_tensor = torch.clamp(normalized_rewards_tensor, min=0.0, max=1.0)
        normalized_rewards = normalized_rewards_tensor.tolist()
    
    # debug normalize stats (first call)
    if not hasattr(compute_diversity_reward, '_debug_normalize_printed'):
        print(f"🔍 [diversity normalize] before: min={reward_min:.4f}, max={reward_max:.4f}, mean={sum(rewards)/len(rewards):.4f}")
        print(f"🔍 [diversity normalize] after: min={min(normalized_rewards):.4f}, max={max(normalized_rewards):.4f}, mean={sum(normalized_rewards)/len(normalized_rewards):.4f}")
        compute_diversity_reward._debug_normalize_printed = True
    
    # normalized diversity scores
    return normalized_rewards


def compute_score(
    reward_inputs: list[dict[str, Any]], 
    format_weight: float = 0.3,
    diversity_weight: float = 1.0,
    num_generations: int = 8,
    margin: float = 1.0,
    temperature: float = 0.1,  # temperature
    base_reward: float = 0.2,
    target_reward: float = 1.0,
    target_x: float = 0.1,
    alpha: float = 2.0,
    beta: float = 0.5,
    exp_growth_rate: float = 3.0,
    scale_factor: float = 1.5,
    embedding_model_path: Optional[str] = None,
    lora_checkpoint: Optional[str] = None,
    pooling_type: Optional[str] = None,
) -> list[dict[str, float]]:
    """
    Batch reward scoring (EasyR1)
    
    Two terms:
    1. Format: three section headers
    2. Diversity: embedding similarity across samples
    
    Required sections:
    - <VISUAL_EVIDENCE>...</VISUAL_EVIDENCE>
    - <REASONING_THINKING>...</REASONING_THINKING>
    - <FINAL_SUMMARY>...</FINAL_SUMMARY>
    
    Args:
        reward_inputs: list of dicts with
            - response: response text with sections
            - response_length: response_length
        format_weight: format_weight (default 0.3)
        diversity_weight: diversity_weight (default 1.0)
        num_generations: completions per prompt (default 8)
        margin: margin (default 1.0)
        temperature: temperature (default 0.1); try 0.05–0.2
        base_reward: positive floor (default 0.2)
        target_reward: knee target (default 1.0)
        target_x: knee x (default 0.1)
        alpha: post-knee boost (default 2.0)
        beta: mixing weight (default 0.5)
        exp_growth_rate: growth in [epsilon, target_x] (default 3.0)
        scale_factor: multiplier at target_x (default 1.5)
        embedding_model_path: embedding base; None -> module default
        lora_checkpoint: LoRA dir; '' = no LoRA; None -> default
        pooling_type: mean or last; None -> default pooling
    
    Returns:
        list[dict]: per-sample score dicts with
            - 'overall': overall normalized total for trainer
            - 'total_score_raw': raw total for logging
            - 'format_score': format 0/1
            - 'diversity_reward': diversity score
            - 'has_all_sections': has_all_sections flag
    
    Notes:
        - Total is linearly normalized to [0,1]
        - Range [0, format_weight + diversity_weight]
        - GRPO uses overall; total_score_raw for logging
    """
    global _runtime_model_path, _runtime_lora_checkpoint, _runtime_pooling

    _runtime_model_path = (embedding_model_path if embedding_model_path is not None else EMBEDDING_MODEL_PATH).strip()
    if not _runtime_model_path:
        raise ValueError("Missing embedding model path; set EMBEDDING_MODEL_PATH")
    if lora_checkpoint is not None:
        lc_str = lora_checkpoint.strip() if isinstance(lora_checkpoint, str) else ''
        _runtime_lora_checkpoint = lc_str if lc_str else None
    else:
        _runtime_lora_checkpoint = LORA_CHECKPOINT.strip() if LORA_CHECKPOINT.strip() else None

    pt_raw = pooling_type if pooling_type is not None else POOLING_TYPE
    pt = str(pt_raw).lower()
    if pt not in ('mean', 'last'):
        pt = 'mean'
    _runtime_pooling = pt

    scores = []

    required_sections = [
        r'<VISUAL_EVIDENCE>.*?</VISUAL_EVIDENCE>',
        r'<REASONING_THINKING>.*?</REASONING_THINKING>',
        r'<FINAL_SUMMARY>.*?</FINAL_SUMMARY>'
    ]
    completions = []
    format_scores = []
    section_flags = []

    for reward_input in reward_inputs:
        solution_str = reward_input.get("response", "")
        found_sections = []
        format_score = 1.0
        for section_pattern in required_sections:
            if re.search(section_pattern, solution_str, re.DOTALL | re.IGNORECASE):
                found_sections.append(True)
            else:
                found_sections.append(False)
                format_score = 0.0
        completions.append(solution_str)
        format_scores.append(format_score)
        section_flags.append(found_sections)
    
    # =======================================
    # 2. batch diversity
    # ============================================
    # device via load balancing
    device = 'cuda'
    _restore_cuda_visibility()
    if not torch.cuda.is_available():
        device = 'cpu'
        print("⚠️  CUDA unavailable; embedding on CPU")
    
    # compute diversity rewards
    diversity_rewards = compute_diversity_reward(
        completions, 
        device,
        num_generations=num_generations,
        margin=margin,
        temperature=temperature,
        base_reward=base_reward,
        target_reward=target_reward,
        target_x=target_x,
        alpha=alpha,
        beta=beta,
        exp_growth_rate=exp_growth_rate,
        scale_factor=scale_factor
    )
    
    reward_max = format_weight + diversity_weight
    for i, found_sections in enumerate(section_flags):
        format_score = format_scores[i]
        diversity_reward = diversity_rewards[i]
        if format_score == 0.0:
            diversity_reward = 0.0
        total_score = format_weight * format_score + diversity_weight * diversity_reward
        reward_min = 0.0
        
        # linear normalize [0,1]
        if reward_max > reward_min:
            total_score_normalized = (total_score - reward_min) / (reward_max - reward_min)
            # clip to [0,1]
            total_score_normalized = max(0.0, min(1.0, total_score_normalized))
        else:
            # fallback to raw total if invalid range
            total_score_normalized = total_score
        
        # must include 'overall'
        # Scalars only (no nested dicts)
        scores.append({
            'overall': total_score_normalized,  # overall normalized total for trainer
            'total_score_raw': total_score,  # raw total for logging
            'format_score': format_score,  # format score
            'diversity_reward': diversity_reward,  # diversity score
            'has_all_sections': float(all(found_sections)),
            # section flags as float
            'section_VISUAL_EVIDENCE': float(found_sections[0]),
            'section_REASONING_THINKING': float(found_sections[1]),
            'section_FINAL_SUMMARY': float(found_sections[2])
        })
    
    return scores

