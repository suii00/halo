"""Sampling one completion per prompt and seed, on vLLM or on transformers. Each engine is imported where it
is used: Halo's serving image holds vLLM, its training image holds transformers and peft, and neither holds both."""

import logging

import scoring

logger = logging.getLogger(__name__)

MAX_LORA_RANK = 64


def generate_with_vllm(model: str, adapter_path: str, prompts: list[str], seeds: list[int]) -> list[list[str]]:
    """Completions in the order of `seeds`, the model loaded once; `adapter_path` is a local LoRA folder or empty."""
    from vllm import LLM, SamplingParams  # noqa: PLC0415
    from vllm.lora.request import LoRARequest  # noqa: PLC0415

    lora = {"enable_lora": True, "max_lora_rank": MAX_LORA_RANK} if adapter_path else {}
    engine = LLM(model=model, max_model_len=scoring.MAX_MODEL_LENGTH, seed=seeds[0], **lora)
    request = LoRARequest("adapter", 1, adapter_path) if adapter_path else None
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    completions = []
    for seed in seeds:
        sampling = SamplingParams(
            temperature=scoring.TEMPERATURE, top_p=scoring.TOP_P, max_tokens=scoring.MAX_PROOF_TOKENS, seed=seed
        )
        completions.append(
            [output.outputs[0].text for output in engine.chat(conversations, sampling, lora_request=request)]
        )
    return completions


def generate_with_transformers(
    model: str, adapter_path: str, prompts: list[str], seeds: list[int], batch_size: int
) -> list[list[str]]:
    """Completions in the order of `seeds`, the model loaded once; `adapter_path` is a local LoRA folder or empty."""
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.padding_side = "left"
    network = AutoModelForImageTextToText.from_pretrained(
        model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    if adapter_path:
        network = PeftModel.from_pretrained(network, adapter_path)
    network.eval()
    texts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        for prompt in prompts
    ]
    # Prompts of like length share a batch, so little of it is padding.
    order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
    completions = []
    for seed in seeds:
        torch.manual_seed(seed)
        row = [""] * len(texts)
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            inputs = tokenizer(
                [texts[index] for index in batch], return_tensors="pt", padding=True, add_special_tokens=False
            ).to("cuda")
            with torch.inference_mode():
                # top_k=0 turns off the model's default top-k, which the vLLM engine does not apply either.
                outputs = network.generate(
                    **inputs,
                    do_sample=True,
                    temperature=scoring.TEMPERATURE,
                    top_p=scoring.TOP_P,
                    top_k=0,
                    max_new_tokens=scoring.MAX_PROOF_TOKENS,
                )
            new_tokens = outputs[:, inputs["input_ids"].shape[1] :]
            for index, text in zip(batch, tokenizer.batch_decode(new_tokens, skip_special_tokens=True), strict=True):
                row[index] = text
            logger.info("seed %d: %d/%d completions", seed, min(start + batch_size, len(order)), len(order))
        completions.append(row)
    return completions
