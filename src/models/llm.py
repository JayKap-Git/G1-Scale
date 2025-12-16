from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class LLMConfig:
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device: str = "mps"
    max_new_tokens: int = 96
    temperature: float = 0.0


class StubLLM:
    """Deterministic stub that returns template guidance for the demo."""

    def generate_plan(self, task: str) -> str:
        return (
            f"[stub-llm] For task '{task}', think aloud, then call GTT. "
            "Prefer bfs for reachability, shortest_path for routing, diameter for spread."
        )


class TransformersLLM:
    """Optional transformers-based backend. Not used by default to avoid weight downloads."""

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig()
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline  # type: ignore
        except ImportError as exc:
            raise RuntimeError("transformers not installed; install per requirements.txt") from exc

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        
        # Standard model loading
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.float16,
                device_map=self.config.device,
                low_cpu_mem_usage=True,
            )
        except RuntimeError as e:
            if "buffer size" in str(e) or "memory" in str(e).lower() or "Invalid buffer size" in str(e):
                # Model too large, try with CPU
                print(f"Warning: Model too large for {self.config.device}, trying CPU...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.config.model_name,
                    torch_dtype=torch.float16,
                    device_map="cpu",
                    low_cpu_mem_usage=True,
                )
            else:
                raise
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            device_map=self.config.device,
        )

    def chat(self, prompt: str) -> str:
        out = self.pipe(
            prompt,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            do_sample=self.config.temperature > 0,
        )
        return out[0]["generated_text"]
    
    def chat_messages(self, messages: list) -> str:
        """Format chat messages using tokenizer's chat template and generate.
        
        For models without chat templates, formats as plain text.
        """
        # Check if model has chat template
        has_chat_template = (
            hasattr(self.tokenizer, "chat_template") 
            and self.tokenizer.chat_template is not None
        )
        
        if has_chat_template:
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Fallback to plain text if template fails
                has_chat_template = False
        
        if not has_chat_template:
            # Format as plain text for models without chat templates
            prompt_parts = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    prompt_parts.append(f"System: {content}\n")
                elif role == "user":
                    prompt_parts.append(f"User: {content}\n")
                elif role == "assistant":
                    prompt_parts.append(f"Assistant: {content}\n")
            prompt_parts.append("Assistant: ")
            prompt = "".join(prompt_parts)
        
        # Handle device placement
        if hasattr(self.model, "device"):
            device = self.model.device
        elif hasattr(self.model, "hf_device_map"):
            # Model uses device_map, find the device of first layer
            device = next(iter(self.model.hf_device_map.values())) if self.model.hf_device_map else "cpu"
        else:
            device = "cpu"
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        
        # Handle pad token - some models use None, set to eos_token_id if needed
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        
        # Build bad_words_ids (only include valid token IDs)
        bad_words_ids = []
        if self.tokenizer.pad_token_id is not None:
            bad_words_ids.append([self.tokenizer.pad_token_id])
        if hasattr(self.tokenizer, 'unk_token_id') and self.tokenizer.unk_token_id is not None:
            bad_words_ids.append([self.tokenizer.unk_token_id])
        
        # Only use bad_words_ids if we have valid IDs
        bad_words_ids = bad_words_ids if bad_words_ids else None
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature if self.config.temperature > 0 else None,
                do_sample=self.config.temperature > 0,
                pad_token_id=pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                bad_words_ids=bad_words_ids,
            )
        # Extract only the newly generated tokens
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        # Filter out pad/unk tokens before decoding
        generated_ids = [tid for tid in generated_ids if tid != self.tokenizer.pad_token_id and tid != self.tokenizer.unk_token_id and tid != self.tokenizer.eos_token_id]
        if not generated_ids:
            return ""
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def build_tiny_llama_mps() -> TransformersLLM:
    """Helper to build a TinyLlama 1.1B chat backend on MPS."""
    cfg = LLMConfig(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device="mps",
        max_new_tokens=196,
        temperature=0.2,
    )
    return TransformersLLM(cfg)


def build_from_checkpoint(path: str, device: str = "mps") -> TransformersLLM:
    """Load a fine-tuned checkpoint (SFT or RL) as an LLM backend."""
    cfg = LLMConfig(model_name=path, device=device, max_new_tokens=196, temperature=0.0)
    return TransformersLLM(cfg)

