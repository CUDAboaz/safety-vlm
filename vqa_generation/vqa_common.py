"""공통 유틸: VQA json 로딩, Qwen2.5-VL 메시지 구성, 정답 마스킹, 베이스 모델 로딩."""
import json
import os
import random

USER_ROLES = ("human", "user")
ASSIST_ROLES = ("gpt", "assistant", "vlm")   # vqa_action.py는 "vlm"을 씀

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


def load_items(path, image_root=None, limit=None, seed=42):
    """json(list) 또는 jsonl을 읽어 [{"id", "image", "turns": [(질문, 답), ...]}]로 통일.

    지원 형식
      1) LLaVA 형식 (멀티턴 가능): {"image": ..., "conversations": [{"from": "human", ...},
                                                                {"from": "vlm"/"gpt", ...}, ...]}
      2) 단일 턴: {"image": ..., "question": ..., "answer": ...}
    """
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            data = [json.loads(line) for line in f if line.strip()]
        else:
            data = json.load(f)

    items = []
    for d in data:
        img = (d.get("image") or d.get("image_path")).replace("\\", "/")   # 윈도우 경로(\\)도 서버에서 읽히게
        if "conversations" in d:
            turns, q = [], None
            for c in d["conversations"]:
                if c["from"] in USER_ROLES:
                    q = c["value"].replace("<image>", "").strip()
                elif c["from"] in ASSIST_ROLES and q is not None:
                    turns.append((q, c["value"].strip()))
                    q = None
        else:
            turns = [(d["question"].replace("<image>", "").strip(), d["answer"].strip())]
        if not turns:
            continue
        if image_root and not os.path.isabs(img):
            img = os.path.join(image_root, img)
        items.append({"id": d.get("id"), "image": img, "turns": turns})

    if limit:
        random.Random(seed).shuffle(items)
        items = items[:limit]
    return items


def build_messages(turns, last_answer=True):
    """turns=[(q,a),...] → Qwen 채팅 메시지. 이미지는 첫 질문에만 붙임.
    last_answer=False면 마지막 질문의 답은 빼고(생성용) 만든다."""
    msgs = []
    for i, (q, a) in enumerate(turns):
        content = ([{"type": "image"}] if i == 0 else []) + [{"type": "text", "text": q}]
        msgs.append({"role": "user", "content": content})
        if a is not None and (last_answer or i < len(turns) - 1):
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": a}]})
    return msgs


def assistant_label_mask(ids, start_ids, end_id):
    """토큰 id 리스트에서 assistant 답변 구간만 True인 마스크.
    '<|im_start|>assistant\\n' 다음 토큰부터 '<|im_end|>'까지(포함) 학습 대상.
    멀티턴이면 모든 답변 턴이 학습된다."""
    mask = [False] * len(ids)
    n, i = len(start_ids), 0
    while i <= len(ids) - n:
        if ids[i:i + n] == start_ids:
            j = i + n
            while j < len(ids):
                mask[j] = True
                if ids[j] == end_id:
                    break
                j += 1
            i = j + 1
        else:
            i += 1
    return mask


def load_base(model_id=DEFAULT_MODEL, use_4bit=True):
    """베이스 VLM 로딩. use_4bit=True면 QLoRA용 4bit(NF4)로 올림 (4090 24GB 권장)."""
    import torch
    from transformers import BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    kw = dict(torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")
    if use_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw)