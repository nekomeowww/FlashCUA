"""Single-session BF16 GUI-Owl click grounding for a fixed instruction and frame size."""

import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

import ril

SYSTEM = '# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\n* The screen\'s resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don\'t click boxes on their edges unless asked.\n* don\'t use any other computer use tool like type, key, scroll, left_click_drag and so on.\n* you can only use the left_click and mouse_move action to interact with the computer. if you can\'t find the element, you should terminate the task and report the failure.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.\n* `left_click`: Click the left mouse button with coordinate (x, y) pixel coordinate on the screen.", "enum": ["mouse_move", "left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move` and `action=left_click`.", "type": "array"}}, "required": ["action"], "type": "object"}}}\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>\n'


def click_command(raw):
    """The fixed decode budget may end midway through the trailing tool wrapper."""
    match = re.fullmatch(
        r"\s*([0-9]{1,4}),\s*([0-9]{1,4})\]}{0,2}(?:\s*</tool_call>)?", raw
    )
    if not match:
        return None
    x, y = map(int, match.groups())
    if max(x, y) > 1000:
        return None
    return f"«click!{x},{y}»"


def screen_point(command, size):
    (event,) = ril.Reader().feed(command)
    if event[:2] != ("event", "click"):
        raise ValueError(event)
    return tuple(
        min(limit - 1, round(int(v) * limit / 1000))
        for v, limit in zip(event[2], size, strict=True)
    )


class Desktop:
    """One private RGBA buffer and one persistent AUV X11 process per desktop."""

    def __init__(self, executable, size):
        self.size = size
        self.tmp = tempfile.TemporaryDirectory(dir="/dev/shm")
        self.path = Path(self.tmp.name) / "frame.rgba"
        self.proc = subprocess.Popen(
            [executable, self.path], stdin=-1, stdout=-1, text=True
        )
        if self.proc.stdout.readline().strip() != "READY":
            self.close()
            raise RuntimeError("AUV X11 startup failed")

    def close(self):
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc.stdout.close()
        self.tmp.cleanup()

    def send(self, op):
        print(op, file=self.proc.stdin, flush=True)
        if not self.proc.stdout.readline().startswith("OK "):
            raise RuntimeError(f"AUV failed: {op}")

    def read_rgba(self):
        self.send("rgba")
        buf = self.path.read_bytes()
        if len(buf) != self.size[0] * self.size[1] * 4:
            raise ValueError("unexpected X11 frame size")
        return buf

    def capture(self):
        buf = self.read_rgba()
        return Image.frombuffer("RGBA", self.size, buf, "raw", "RGBA", 0, 1).convert(
            "RGB"
        )

    def click(self, x, y):
        self.send(f"click {x} {y}")


class Owl:
    def __init__(self, checkpoint, prompt, size):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.p = AutoProcessor.from_pretrained(checkpoint)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.size = size
        self.prompt = prompt
        self.run = None

    def prepare(self, frame):
        import torch

        if frame.size != self.size:
            raise ValueError("create a new session after resizing")
        if self.run is not None:
            return self.p.image_processor(
                images=[frame], return_tensors="pt"
            ).pixel_values
        im, p, system, prompt = frame, self.p, SYSTEM, self.prompt
        msg = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        prefix = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": ['
        text = (
            p.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            + prefix
        )
        inp = p(text=[text], images=[im], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            self.run = self._capture(inp)
        return inp.pixel_values

    def prepare_rgba(self, rgba, size):
        """GPU resize and pack a single GUI-Owl still image into merged patch order."""
        import torch
        from torch.nn.functional import interpolate

        w, h = self.size
        if w % 32 or h % 32:
            raise ValueError("GPU path requires a multiple of 32 on each axis")
        if self.run is None:
            self.prepare(Image.new("RGB", self.size))
        image = torch.frombuffer(bytearray(rgba), dtype=torch.uint8).view(
            size[1], size[0], 4
        )
        rgb = image.to("cuda")[:, :, :3].permute(2, 0, 1).unsqueeze(0).float()
        scaled = interpolate(
            rgb, (h, w), mode="bilinear", align_corners=False, antialias=True
        )
        frame = scaled.round().div_(127.5).sub_(1)
        # Each 2x2 group of 16px patches is contiguous. Repeat the still for both time slots.
        patches = frame.view(3, h // 32, 2, 16, w // 32, 2, 16).permute(
            1, 4, 2, 5, 0, 3, 6
        )
        return (
            patches.reshape(-1, 3, 1, 16, 16)
            .expand(-1, -1, 2, -1, -1)
            .reshape(-1, 1536)
        )

    def predict(self, pixels):
        import torch

        with torch.inference_mode():
            ids = self.run(pixels)
        return self.p.decode(ids, skip_special_tokens=True).strip()

    def _capture(self, inp):
        # Freeze the prompt and patch layout. Only pixel values change on replay.
        import torch

        model = self.model
        from transformers import StaticCache

        n = inp.input_ids.shape[-1]
        cache = StaticCache(config=model.config, max_cache_len=n + 9)
        graph = torch.cuda.CUDAGraph()
        positions = torch.arange(n + 9, device="cuda")
        token = torch.zeros((1, 1), device="cuda", dtype=torch.long)

        def decode():
            seq = [token]
            for j in range(n, n + 8):
                cp = positions[j : j + 1]
                result = model(
                    input_ids=seq[-1],
                    past_key_values=cache,
                    cache_position=cp,
                    attention_mask=(positions <= cp).view(1, 1, 1, -1),
                    position_ids=(cp + delta).view(1, 1, 1).expand(3, 1, 1),
                    use_cache=True,
                )
                seq.append(result.logits[:, -1].argmax(-1, keepdim=True))
            return torch.cat(seq, 1)

        core = model.model
        vit = core.visual
        grid = inp.image_grid_thw
        pos, delta = core.get_rope_index(
            inp.input_ids, grid, attention_mask=inp.attention_mask
        )
        pixels = inp.pixel_values.clone()
        base = core.get_input_embeddings()(inp.input_ids)
        idx = (inp.input_ids[0] == model.config.image_token_id).nonzero().flatten()
        vp = vit.fast_pos_embed_interpolate(grid)
        r = vit.rot_pos_emb(grid).reshape(len(pixels), -1)
        rr = torch.cat((r, r), -1)
        pe = (rr.cos(), rr.sin())
        cu = torch.tensor([0, len(pixels)], device="cpu")
        mask = (positions[None, :] <= positions[:n, None])[None, None]

        def add_features(hidden, indices, features):
            return hidden.index_add(1, indices, features[None])

        core.language_model._deepstack_process = add_features

        def full():
            h = vit.patch_embed(pixels.to(vit.dtype)) + vp
            deep = []
            for k, block in enumerate(vit.blocks):
                h = block(h, cu_seqlens=cu, position_embeddings=pe)
                if k in vit.deepstack_visual_indexes:
                    deep.append(vit.deepstack_merger_list[len(deep)](h))
            embeds = base.index_copy(1, idx, vit.merger(h)[None])
            last = core.language_model(
                inputs_embeds=embeds,
                position_ids=pos,
                attention_mask=mask,
                cache_position=positions[:n],
                past_key_values=cache,
                use_cache=True,
                visual_pos_masks=idx,
                deepstack_visual_embeds=deep,
            ).last_hidden_state
            token.copy_(model.lm_head(last[:, -1]).argmax(-1, keepdim=True))
            return decode()

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            full()
            full()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph):
            result = full()

        # Keep captured storage alive, including the cache and position tensors.
        def replay(source, keep=(full, inp)):
            if source.shape != pixels.shape:
                raise ValueError("patch layout changed")
            pixels.copy_(source)
            graph.replay()
            return result[0].tolist()

        return replay
