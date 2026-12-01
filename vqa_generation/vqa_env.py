"""
Env VQA Generator — vqa_action.py 와 같은 방식 (도메인별 파일이 아니라 'env' 하나로)
- 입력: 통합 포맷 json (construction, manufacturing, electrical)
- 출력: vqa_env_val.json / vqa_env_train.json (LLaVA 포맷, human/vlm 3턴)
- 대상: 모든 사진. action.label 이 null 인 사진(no-accident 제외)은 Turn 1·2 만 생성
        (INCLUDE_UNLABELED = False 로 바꾸면 vqa_action.py 와 같은 사진만 사용)
- Turn 1: 작업 공정   Turn 2: 장소(실내/실외·날씨)와 보이는 물체/설비
- Turn 3: (질문은 모두 Yes=위험 요소 있음 방향) 주변에 위험 요소(설비·표시된 위험 구역)가 있는가 — 위험 유무(action.is_danger)가 먼저, 박스는 문장에만 사용
    건설  N·C(위험) → Yes + 물체 + 표시된 위험 구역
          Y(정상)   → 박스가 있어도 No (구역은 표시되어 있지만 안전 조치가 되어 있음)
          박스 없음  → No
    제조·전기 위험  → Yes + 설비 + 위험 요인(사고가 났다고 단정하지 않는 서술)
          안전      → No
- 보호구(머리/손/몸통 착용 여부)는 PPE LoRA 몫이라 물체 목록에서 뺀다.

Usage:
  python vqa_env.py --input_dir ../json --output_dir vqa/vqa_env
"""
import argparse
import json
import os
import random
import re

SEED = 42

NICE_NAMES = {
    "injection-machine": "injection molding machine", "molding-machine": "molding machine",
    "overhead-crane": "overhead crane", "die-spotting-press": "die spotting press",
    "milling-machine": "milling machine", "machine-tool": "machine tool", "movable-stand": "movable stand",
    "mold-frame": "mold frame", "conveyor-belt": "conveyor belt",
}
BODY_PART = re.compile(r"^(Head|Hand|Torso)\s+(With|Without|Wearing)\b", re.I)
DEFAULT_PROCESS = {"manufacturing": "Manufacturing Operation", "electrical": "Electrical Facility Work"}

# 위험 요인 
HAZARD_SRC = {
    "Caught-in/Pinched": "moving parts or pinch points",
    "Fall": "work at an elevated position",
    "Falling Object": "objects that could drop from above",
    "Struck-by": "objects that may fall or fly off",
    "Electric Shock": "energized electrical parts",
    "Fire": "a fire",
}
HAZARD_SRC_MFG = {  
    "jam": "moving parts or pinch points",
    "fall-off": "an elevated work position",
    "hit": "objects that may fall or fly off",
    "bump": "moving equipment or parts",
    "fall-down": "a floor where a worker may slip or fall",
}

ENV_Q1 = [
    "What work process is being carried out here?",
    "What kind of work is going on in this image?",
    "Which work is being performed in this scene?",
    "What task are the workers doing here?",
]
ENV_Q2 = [
    "What objects or equipment are visible in this image?",
    "What can be seen in this scene?",
    "Which objects or equipment appear here?",
    "List the main objects and equipment in this image.",
]
ENV_Q3 = [   # 전부 'Yes = 위험 요소 있음' 방향 (환경 질문은 극성을 섞지 않는다)
    "Are there any nearby equipment or marked danger zones that could pose a hazard?",
    "Is there any equipment or area in this scene that could be hazardous?",
    "Does the surrounding area contain a possible source of danger?",
]


def nice(name):
    if name in NICE_NAMES:
        return NICE_NAMES[name]
    return " ".join(w if w.isupper() else w.lower() for w in name.replace("-", " ").split())


def art(n):
    return ("an " if n[:1].lower() in "aeiou" else "a ") + n


NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


def count_phrase(n, word="worker"):
    """1 → 'a worker', 3 → 'three workers', 12 → '12 workers'"""
    if n == 1:
        return art(word)
    return f"{NUM_WORDS[n] if n < len(NUM_WORDS) else n} {word}s"


def join(names, pre=()):
    """pre: 이미 관사·수량이 붙은 구절 (예: 'three workers') — 맨 앞에 그대로 둔다"""
    items = list(pre) + [art(n) for n in names]
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def uniq(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def is_worker(o):
    return o.get("category") == "Worker" or o["name"].lower() in ("worker", "person")


def visible_names(item):
    """작업자를 제외한 물체 이름 목록 (중복 제거)"""
    objs = (item.get("environment") or {}).get("objects") or []
    return uniq(o["name"] for o in objs if not BODY_PART.match(o["name"]) and not is_worker(o))


def worker_count(item):
    """사진에 라벨된 작업자 수 (객체 박스 1개 = 1명)"""
    objs = (item.get("environment") or {}).get("objects") or []
    return sum(1 for o in objs if not BODY_PART.match(o["name"]) and is_worker(o))


INCLUDE_UNLABELED = True   # False로 바꾸면 예전처럼 action.label 이 null 인 사진을 제외


def generate_env_vqa(item, source):
    act = item.get("action") or {}
    label, code, danger = act.get("label"), act.get("code") or "", bool(act.get("is_danger"))
    unlabeled = label is None and code != "no-accident"
    if unlabeled and not INCLUDE_UNLABELED:
        return None
    env = item.get("environment") or {}
    r = random.Random(f"{SEED}-env-{item['id']}")

    # Turn 1: 작업 공정
    proc = env.get("work_process") or DEFAULT_PROCESS.get(source, "General Construction Work")
    n_workers = worker_count(item)
    doer = "The worker is" if n_workers == 1 else "The workers are"
    a1 = r.choice([f"The {proc} is being carried out here.", f"This is {proc}.", f"{doer} doing {proc}."])

    # Turn 2: 장소 + 물체 (작업자는 인원수로 표시: 'a worker' / 'three workers')
    names = visible_names(item)
    place = {"Indoor": "an indoor", "Outdoor": "an outdoor"}.get(env.get("indoor_outdoor") or "", "")
    weather = (env.get("weather") or "").lower()
    head = f"This is {place} scene" + (f" with {weather} weather" if weather else "") + "." if place else ""
    pre = [count_phrase(n_workers)] if n_workers else []
    objs_txt = ("The image shows " + join([nice(n) for n in names], pre) + ".") if (names or pre) \
        else "No specific equipment is clearly visible."
    a2 = (head + " " + objs_txt).strip()

    # 사고유형 라벨이 없는 사진: 주변 위험 여부를 판단할 근거가 없으므로 Turn 1·2 만 만든다
    # (is_danger 가 보호구 미착용 때문에 True 이거나, 근거 없이 False 로 채워져 있을 수 있음)
    if unlabeled:
        conv = [
            {"from": "human", "value": "<image>\n" + r.choice(ENV_Q1)}, {"from": "vlm", "value": a1},
            {"from": "human", "value": r.choice(ENV_Q2)}, {"from": "vlm", "value": a2},
        ]
        return {"id": item["id"], "image": item["image"], "conversations": conv}

    # Turn 3: 주변 위험 요소 (위험 유무 우선)
    q3 = r.choice(ENV_Q3)
    near = [nice(n) for n in names if n != "Worker"][:3]
    be = "is" if len(near) == 1 else "are"
    dz = env.get("danger_zone")
    if source == "construction":
        if danger:
            body = (f"{join(near)} {be} nearby and " if near else "") + "a marked danger zone is present."
            hazard = True
        elif dz:     # Y: 박스가 있어도 안전
            body = "a zone is marked in this scene, but safety measures are in place and it does not pose an immediate hazard."
            hazard = False
        elif near:
            body = f"{join(near)} {be} nearby, but {'it does' if len(near) == 1 else 'they do'} not pose an immediate hazard."
            hazard = False
        else:
            body = "nothing in this scene poses an immediate hazard."
            hazard = False
    else:
        if danger:
            if code == "general-electric-fire" or label == "Fire":
                body = "a fire is visible nearby."
            else:
                src = HAZARD_SRC_MFG.get(code) if source == "manufacturing" else None
                src = src or HAZARD_SRC.get(label, "a possible source of danger")
                body = (f"{join(near)} {be} nearby, and the area involves {src}." if near
                        else f"the area involves {src}.")
            hazard = True
        else:
            body = (f"{join(near)} {be} nearby, but {'it does' if len(near) == 1 else 'they do'} not pose an immediate hazard."
                    if near else "there are no hazardous equipment or marked danger zones nearby.")
            hazard = False
    a3 = ("Yes, " if hazard else "No, ") + body
    conv = [
        {"from": "human", "value": "<image>\n" + r.choice(ENV_Q1)}, {"from": "vlm", "value": a1},
        {"from": "human", "value": r.choice(ENV_Q2)}, {"from": "vlm", "value": a2},
        {"from": "human", "value": q3}, {"from": "vlm", "value": a3},
    ]
    return {"id": item["id"], "image": item["image"], "conversations": conv}


def process_files(input_files, output_path):
    out, skipped, hz, two_turn = [], 0, 0, 0
    for source, path in input_files:
        if not os.path.exists(path):
            print(f"File not found, skipping: {path}")
            continue
        print(f"Reading: {path}")
        data = json.load(open(path, encoding="utf-8"))
        print(f"  Items: {len(data)}")
        for item in data:
            res = generate_env_vqa(item, source)
            if res is None:
                skipped += 1
            else:
                out.append(res)
                if len(res["conversations"]) == 4:
                    two_turn += 1
                else:
                    hz += bool((item.get("action") or {}).get("is_danger"))
    print(f"\nGenerated: {len(out)} VQA samples "
          f"(3턴: 위험 {hz} / 안전 {len(out) - two_turn - hz} | 라벨 없음 → 2턴: {two_turn}) | Skipped: {skipped}")
    json.dump(out, open(output_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate Env VQA dataset from unified JSON")
    ap.add_argument("--input_dir", required=True, help="Path to folder containing json files")
    ap.add_argument("--output_dir", required=True, help="Path to output folder for VQA files")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    domains = ["construction", "manufacturing", "electrical"]
    print("--- Processing Validation Data ---")
    process_files([(d, os.path.join(args.input_dir, f"val_{d}.json")) for d in domains],
                  os.path.join(args.output_dir, "vqa_env_val.json"))
    print("--- Processing Training Data ---")
    process_files([(d, os.path.join(args.input_dir, f"train_{d}.json")) for d in domains],
                  os.path.join(args.output_dir, "vqa_env_train.json"))
    print("=== All done ===")