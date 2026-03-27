"""Tokenizer wrapper using HuggingFace tokenizers."""

import json
from pathlib import Path

from tokenizers import Tokenizer

_TOOL_SYSTEM_PROMPT = """\
# Tools

You have access to the following functions:

<tools>
{tool_defs}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


class ChatTokenizer:
    def __init__(self, tokenizer_path: str | Path):
        path = Path(tokenizer_path)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

        # Load chat template config
        config_path = path / "tokenizer_config.json"
        self.eos_token_id = 248044
        self.chat_template = None
        if config_path.exists():
            with open(config_path) as f:
                tc = json.load(f)
            if "eos_token" in tc:
                eos = tc["eos_token"]
                if isinstance(eos, dict):
                    eos = eos.get("content", "<|endoftext|>")
                eos_enc = self.tokenizer.encode(eos)
                if eos_enc.ids:
                    self.eos_token_id = eos_enc.ids[0]
            self.chat_template = tc.get("chat_template")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def apply_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> list[int]:
        """Apply chat template to messages.

        Supports Qwen-style chat format with optional tool definitions.
        Handles role='tool' messages as <tool_response> blocks.
        """
        parts = []

        # Build system message with tool definitions if tools are provided
        system_content = ""
        msg_start = 0

        # Check if first message is a system message
        if messages and messages[0].get("role") == "system":
            system_content = messages[0].get("content", "")
            msg_start = 1

        if tools:
            tool_defs = "\n".join(json.dumps(t) for t in tools)
            tool_prompt = _TOOL_SYSTEM_PROMPT.format(tool_defs=tool_defs)
            if system_content:
                tool_prompt = f"{tool_prompt}\n\n{system_content}"
            parts.append(f"<|im_start|>system\n{tool_prompt}<|im_end|>\n")
        elif system_content:
            parts.append(f"<|im_start|>system\n{system_content}<|im_end|>\n")

        # Process remaining messages
        i = msg_start
        while i < len(messages):
            msg = messages[i]
            role = msg.get("role", "user")

            if role == "tool":
                # Coalesce consecutive tool messages into a single user turn
                tool_parts = []
                while i < len(messages) and messages[i].get("role") == "tool":
                    content = messages[i].get("content", "")
                    tool_parts.append(f"<tool_response>\n{content}\n</tool_response>")
                    i += 1
                joined = "\n".join(tool_parts)
                parts.append(f"<|im_start|>user\n{joined}<|im_end|>\n")
            elif role == "assistant" and msg.get("tool_calls"):
                # Assistant message with tool calls - format them
                content = msg.get("content", "") or ""
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    args = fn.get("arguments", "{}")
                    if isinstance(args, str):
                        args = json.loads(args)
                    param_parts = []
                    for k, v in args.items():
                        if isinstance(v, (dict, list)):
                            v = json.dumps(v)
                        param_parts.append(f"<parameter={k}>\n{v}\n</parameter>")
                    params_str = "\n".join(param_parts)
                    tool_block = f"\n\n<tool_call>\n<function={name}>\n{params_str}\n</function>\n</tool_call>"
                    content += tool_block
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
                i += 1
            else:
                content = msg.get("content", "")
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
                i += 1

        parts.append("<|im_start|>assistant\n<think>\n")
        return self.encode("".join(parts))
