import os
import warnings
from google.genai import types
from transformers import AutoModelForCausalLM, AutoTokenizer
from dotenv import load_dotenv
from google import genai
import torch

DEFAULT_LOCAL_MODEL = "AI-Sweden-Models/gpt-sw3-6.7b-v2-instruct"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"


def format_gpt_sw3(prompt, system=None): # SW3 did not have a seperate system prompt so instead add them seperated.
    if system:
        prompt = f"{system}\n\n{prompt}"
    return f"<|endoftext|><s>\nUser:\n{prompt}\n<s>\nBot:"


class LLM:
    def __init__(
        self,
        backend,
        model=None,
        api_key=None,
        temperature=0.0,
        max_new_tokens=512,
        **model_kwargs,
    ):
        self.backend = backend
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        self.model = model
        if backend == "local":
            self.tokenizer = AutoTokenizer.from_pretrained(self.model)
            model_kwargs = {"device_map": "auto", "dtype": "auto", **model_kwargs}
            self.hf_model = AutoModelForCausalLM.from_pretrained(self.model, **model_kwargs)
            self.hf_model.eval()
        elif backend == "gemini":
            load_dotenv()
            self.client = genai.Client(api_key=api_key)

    @property
    def name(self):
        return f"{self.backend}:{self.model}"

    def generate(self, prompt, system=None, temperature=0.7):
        if self.backend == "gemini":
            return self._generate_gemini(prompt, system, temperature)
        return self._generate_local(prompt, system, temperature)

    def _generate_gemini(self, prompt, system, temperature):
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, temperature=temperature),
        )
        return (response.text or "").strip()

    def _generate_local(self, prompt, system, temperature):
        input_ids = self.tokenizer(format_gpt_sw3(prompt, system), return_tensors="pt")["input_ids"]
        input_ids = input_ids.to(self.hf_model.device)

        max_len = getattr(self.hf_model.config, "max_position_embeddings", None)
        if max_len and input_ids.shape[1] + self.max_new_tokens > max_len:
            print(f"Prompt with {input_ids.shape[1]} tokens + max_new_tokens exceeds the model's context ({max_len}). Reduce the amount of retrieved context.")
        if temperature > 0:
            sampling = {"do_sample": False}
        else:
            sampling = {"do_sample": True, "temperature": temperature, "top_p": 1.0}
        with torch.inference_mode():
            output = self.hf_model.generate(
                input_ids,
                max_new_tokens=self.max_new_tokens,
                eos_token_id=[self.tokenizer.eos_token_id, self.tokenizer.bos_token_id],
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                **sampling,
            )
        text = self.tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True)
        return text.split("User:")[0].strip()
