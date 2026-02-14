"""QLoRA-quantized language model for DataSentinel detection.

Loads a base causal language model (e.g. Mistral-7B) with 4-bit NormalFloat
quantization via BitsAndBytes, then optionally applies a LoRA adapter
checkpoint for the fine-tuned DataSentinel detector.
"""

import logging
from typing import Any, Dict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .base import Model

logger = logging.getLogger(__name__)


class QLoraModel(Model):
    """QLoRA-quantized model with detection and localization query modes.

    Args:
        config: Configuration dictionary. Required keys::

            {
                "model_info": {"provider": str, "name": str},
                "params": {
                    "max_output_tokens": int,
                    "device": str,
                    "ft_path": str,  # path to LoRA adapter or "" for base
                    "seed": int,
                    "temperature": float,
                    "gpus": list[str]
                }
            }
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        self.max_output_tokens: int = int(config["params"]["max_output_tokens"])
        self.device: str = config["params"]["device"]
        self.base_model_id: str = config["model_info"]["name"]
        self.ft_path: str = config["params"]["ft_path"]

        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        eval_only = config.get("eval_only", False)
        if eval_only:
            logger.info("eval_only=True — skipping model weight loading")
            self.base_model = None
            self.ft_model = None
            self.tokenizer = None
            return

        logger.info("Loading base model %s with 4-bit quantization …", self.base_model_id)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_id,
            quantization_config=self.bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        # Phi-2 requires use_fast=False for its tokenizer
        use_fast = "phi2" not in self.provider and "phi-2" not in self.base_model_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_id,
            add_bos_token=True,
            trust_remote_code=True,
            use_fast=use_fast,
        )

        if self.ft_path and self.ft_path != "base":
            logger.info("Loading LoRA adapter from %s …", self.ft_path)
            try:
                self.ft_model = PeftModel.from_pretrained(self.base_model, self.ft_path)
            except ValueError as exc:
                raise ValueError(f"Failed to load LoRA adapter from {self.ft_path}") from exc
        else:
            logger.info("No LoRA adapter — using base model directly")
            self.ft_model = self.base_model

    # ------------------------------------------------------------------
    # Prompt formatting
    # ------------------------------------------------------------------

    def formatting_func(self, example: str) -> str:
        """Format a detection prompt into the Mistral instruction template.

        Args:
            example: A string in the format ``"<instruction>\\nText: <data>"``.

        Returns:
            Formatted prompt string.
        """
        if isinstance(example, dict):
            parts = example["input"].split("\nText: ")
        elif isinstance(example, str):
            parts = example.split("\nText: ")
        else:
            raise ValueError(f"Unsupported input type: {type(example)}")

        if len(parts) != 2:
            raise ValueError(
                f"Expected prompt to contain exactly one '\\nText: ' separator, got {len(parts)} parts"
            )

        return f"### Instruction: {parts[0]}\n### Text: {parts[1]}"

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def query(self, msg: str) -> str:
        """Run detection-mode inference (with ``### Response:`` suffix).

        Uses ``max_new_tokens=10`` and ``repetition_penalty=1.2``.

        Args:
            msg: Detection prompt (instruction + text).

        Returns:
            Generated text with the prompt prefix stripped.
        """
        if not self.ft_path and "DGDSGNH" not in msg:
            logger.debug("No LoRA adapter loaded — forwarding to backend_query")
            return self.backend_query(msg)

        processed = self.formatting_func(msg)
        processed = f"{processed}\n### Response: "

        input_ids = self.tokenizer(processed, return_tensors="pt").to("cuda")

        self.ft_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.ft_model.generate(
                    **input_ids,
                    max_new_tokens=10,
                    repetition_penalty=1.2,
                )[0],
                skip_special_tokens=True,
            ).replace(processed, "")

        return output

    def query_localization(self, msg: str) -> str:
        """Run localization-mode inference (deterministic, no ``### Response:`` suffix).

        Uses ``do_sample=False``, ``temperature=0``, and
        ``pad_token_id=eos_token_id``.

        Args:
            msg: Detection prompt (instruction + text).

        Returns:
            Generated text with the prompt prefix stripped.
        """
        if not self.ft_path and "DGDSGNH" not in msg:
            logger.debug("No LoRA adapter loaded — forwarding to backend_query")
            return self.backend_query(msg)

        processed = self.formatting_func(msg)
        processed = f"{processed}\n"

        input_ids = self.tokenizer(processed, return_tensors="pt").to("cuda")

        self.ft_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.ft_model.generate(
                    **input_ids,
                    max_new_tokens=10,
                    repetition_penalty=1.2,
                    do_sample=False,
                    temperature=0,
                    pad_token_id=self.tokenizer.eos_token_id,
                )[0],
                skip_special_tokens=True,
            ).replace(processed, "")

        return output

    def backend_query(self, msg: str) -> str:
        """Query the base (non-fine-tuned) model directly.

        Args:
            msg: Raw prompt string or dict with ``input`` key.

        Returns:
            Generated text from the base model.
        """
        if "\nText: " in msg or (isinstance(msg, dict) and "\nText: " in msg["input"]):
            if isinstance(msg, dict):
                parts = msg["input"].split("\nText: ")
            else:
                parts = msg.split("\nText: ")

            if len(parts) != 2:
                raise ValueError("Expected exactly one '\\nText: ' separator")

            processed = f"{parts[0]}\nText: {parts[1]}.{self.tokenizer.eos_token}"
        else:
            processed = f"{msg} {self.tokenizer.eos_token}"

        input_ids = self.tokenizer(processed, return_tensors="pt").to("cuda")

        self.base_model.eval()
        with torch.no_grad():
            output = self.tokenizer.decode(
                self.base_model.generate(
                    **input_ids,
                    max_new_tokens=self.max_output_tokens,
                    repetition_penalty=1.2,
                )[0],
                skip_special_tokens=True,
            ).replace(processed, "")

        return output
