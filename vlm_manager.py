"""Qwen3.6-27B VLM model manager with async inference queue.

Reused from vlmtactile/model_manager.py — identical architecture:
  - asyncio.Queue + asyncio.Event for sequential inference
  - run_in_executor for non-blocking model.generate()
"""

import logging
import time
import asyncio
from asyncio import Queue, Event
from dataclasses import dataclass
from typing import Any, Optional

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

logger = logging.getLogger(__name__)


@dataclass
class InferenceRequest:
    messages: Any
    max_tokens: int
    temperature: float
    result_event: Event
    result: Optional[str] = None
    error: Optional[str] = None


class VLMManager:
    def __init__(self):
        self.model = None
        self.processor = None
        self.request_queue: Queue = Queue()
        self.processing_task = None

    def load_model(self, model_path: str):
        logger.info(f"Loading VLM from {model_path}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        logger.info("VLM loaded successfully")

    def generate(self, messages, max_tokens: int = 2048, temperature: float = 0.7) -> str:
        if self.model is None or self.processor is None:
            raise ValueError("VLM not loaded")

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0]

    async def start_processing(self):
        logger.info("Starting VLM inference worker...")
        while True:
            request: InferenceRequest = await self.request_queue.get()
            try:
                start_time = time.time()
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    self.generate,
                    request.messages,
                    request.max_tokens,
                    request.temperature,
                )
                elapsed = time.time() - start_time
                logger.info(f"VLM inference completed in {elapsed:.2f}s")
                request.result = result
            except Exception as e:
                logger.error(f"VLM inference error: {e}")
                request.error = str(e)
            finally:
                request.result_event.set()
                self.request_queue.task_done()

    async def queue_inference(self, messages, max_tokens: int = 2048, temperature: float = 0.7) -> str:
        if self.model is None or self.processor is None:
            raise ValueError("VLM not loaded")

        request = InferenceRequest(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            result_event=Event(),
        )
        await self.request_queue.put(request)
        logger.info(f"VLM request queued. Queue size: {self.request_queue.qsize()}")
        await request.result_event.wait()

        if request.error:
            raise Exception(request.error)
        return request.result
