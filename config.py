from dataclasses import dataclass

import torch


@dataclass
class Config:
    # --- model -----------------------------------------------------------
    model_name: str = "Qwen/Qwen3.5-4B"
    dtype: str = "bfloat16"          # bfloat16 | float32 (float32 for CPU)
    device: str = "auto"             # auto | cuda | cpu

    # --- policy adapter ---------------------------------------------------
    use_lora: bool = True            # train LoRA on a frozen base, not full FT
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    grad_checkpointing: bool = True  # recompute activations in backward; VRAM >> speed here

    # --- optimizer ----------------------------------------------------------
    lr: float = 5e-5
    kl_beta: float = 0.04            # simple-KL weight vs the frozen reference

    # --- rollout ------------------------------------------------------------
    group_size: int = 4              # responses sampled per task (the GRPO group)
    task_batch: int = 2              # tasks per optimizer step
    total_steps: int = 2             # keep small to smoke-test
    seed: int = 0

    temperature: float = 0.8         # rl.py scores logprobs at this same temperature
    top_p: float = 1.0               # no truncation: a top-p cut can't be expressed in the scored logprob
    max_new_tokens: int = 3072       # per turn; thinking used ~1k on 17*23, 256 truncated everything
    max_seq_tokens: int = 6144       # whole trajectory (prompt+turns+obs); bounds VRAM, see vram.py
    max_turns: int = 6               # tool rounds before we force-stop
    thinking: bool = True            # Qwen3.5 thinking mode; reasoning is never scored

    raw_text: bool = False           # True = raw segments; False = Qwen chat template (verified)

    # --- checkpoints ----------------------------------------------------------
    save_every: int = 10             # adapter + optimizer + RNG every N steps (0 = only at the end)
    ckpt_dir: str = "checkpoints"

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.dtype == "bfloat16" else torch.float32

    @property
    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def lora_targets(self) -> str:
        # Qwen3.5 is hybrid: only 8/32 layers have q/k/v/o (full attention); the other
        # 24 are linear attention (in_proj_qkv/in_proj_z/out_proj). MLP is in all 32.
        # Regex limits LoRA to the language model (not the vision tower). All of these
        # are LoRA-loadable in vLLM (packed as qkv_proj / gate_up_proj / in_proj_qkvz).
        return (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj"
                r"|gate_proj|up_proj|down_proj)")