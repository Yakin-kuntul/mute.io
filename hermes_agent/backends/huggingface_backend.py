"""HuggingFace Transformers backend for Hermes Agent.

Loads models locally using AutoModelForCausalLM with optional 4-bit quantization.
This backend requires torch and transformers to be installed (optional dependencies).
"""

from typing import Any, Dict, List, Optional

from hermes_agent.backends.base import BaseBackend


class HuggingFaceBackend(BaseBackend):
    """Backend that uses HuggingFace Transformers for local inference.

    Requires: torch, transformers (optional: bitsandbytes for 4-bit quantization).
    These are optional dependencies - the backend will raise a clear error if missing.
    """

    def __init__(
        self,
        model_name: str = "NousResearch/Hermes-3-Llama-3.1-8B",
        device: str = "auto",
        quantize_4bit: bool = False,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        token: Optional[str] = None,
    ):
        """Initialize the HuggingFace backend.

        Args:
            model_name: Model name or path (HuggingFace Hub or local).
            device: Device to use ('auto', 'cpu', 'cuda', 'cuda:0', etc.).
            quantize_4bit: Whether to load in 4-bit quantization (requires bitsandbytes).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            token: HuggingFace API token for gated models.
        """
        self.model_name = model_name
        self.device = device
        self.quantize_4bit = quantize_4bit
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.token = token
        self._model = None
        self._tokenizer = None

    def _load_model(self):
        """Lazily load the model and tokenizer."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise ImportError(
                "HuggingFace backend requires 'torch' and 'transformers' packages. "
                "Install them with: pip install torch transformers\n"
                f"Original error: {e}"
            )

        if self._model is not None:
            return

        load_kwargs: Dict[str, Any] = {
            "trust_remote_code": True,
        }

        if self.token:
            load_kwargs["token"] = self.token

        if self.quantize_4bit:
            try:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
            except ImportError:
                raise ImportError(
                    "4-bit quantization requires 'bitsandbytes' package. "
                    "Install with: pip install bitsandbytes"
                )
        else:
            load_kwargs["torch_dtype"] = torch.float16
            if self.device == "auto":
                load_kwargs["device_map"] = "auto"

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, **({"token": self.token} if self.token else {})
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **load_kwargs
        )

        if self.device != "auto" and not self.quantize_4bit:
            self._model = self._model.to(self.device)

    def generate(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        """Generate a completion using the local HuggingFace model.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            **kwargs: Override generation parameters.

        Returns:
            The generated text response.
        """
        try:
            import torch
        except ImportError:
            raise ImportError(
                "HuggingFace backend requires 'torch'. "
                "Install with: pip install torch"
            )

        self._load_model()

        # Apply chat template
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        temperature = kwargs.get("temperature", self.temperature)
        max_new_tokens = kwargs.get("max_tokens", self.max_tokens)

        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        # Decode only the new tokens (exclude the input)
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = self._tokenizer.decode(new_tokens, skip_special_tokens=True)

        return response.strip()
