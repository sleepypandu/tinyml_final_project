"""Chat messages plus the images they reference, rendered with the model's chat template."""

from __future__ import annotations


class Conversation:
    def __init__(self, processor, **template_kwargs):
        self.processor = processor
        self.template_kwargs = template_kwargs  # passed to the chat template (e.g. add_vision_id)
        self.messages: list[dict] = []
        self.images: list = []

    def user(self, text: str, images=()) -> Conversation:
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
        self.messages.append({"role": "user", "content": content})
        self.images.extend(images)
        return self

    def assistant(self, text: str) -> Conversation:
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        return self

    def copy(self) -> Conversation:
        new = Conversation(self.processor, **self.template_kwargs)
        new.messages, new.images = list(self.messages), list(self.images)
        return new

    def encode(self, add_generation_prompt: bool):
        prompt = self.processor.apply_chat_template(
            self.messages, tokenize=False, add_generation_prompt=add_generation_prompt, **self.template_kwargs
        )
        return self.processor(text=[prompt], images=self.images or None, return_tensors="pt")
