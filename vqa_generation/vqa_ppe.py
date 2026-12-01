"""
PPE VQA Generator — vqa_action.py / vqa_env.py 와 같은 방식 (도메인별 파일이 아니라 'ppe' 하나로)
- 입력: 통합 포맷 json (construction, manufacturing, electrical) — 'ppe' 필드가 있는 사진만 대상
- 출력: vqa_ppe_val.json / vqa_ppe_train.json (LLaVA 포맷, human/vlm 3턴)
- 규칙: 팀 PPE 규칙(보호구 7종 고유 위험·조치 문구, 질문 극성에 맞춘 Yes/No, 턴별 질문 5개)
    · 준수 = ppe 항목이 전부 worn=True, 위반 = 하나라도 worn=False
    · 같은 보호구가 여러 번 나오면 하나라도 미착용이면 'not worn'으로 합침
    · 질문 템플릿은 (출처, 준수/위반) 그룹 안에서 순번(idx % 5)으로 균등 배분
    · 작업자 수는 environment.objects 의 'Worker' 개수 (전기는 0개 → 'a worker')
    · '사고가 났다'고 단정하지 않고 위험 요인만 서술

Usage:
  python vqa_ppe.py --input_dir ..\json --output_dir vqa\vqa_ppe
"""
import argparse
import json
import os
from collections import Counter

# ── 보호구별: (표시 이름, 복수형 여부, 위험 문구, 조치 문구) ──
PPE = {
    "Hard Hat": ("hard hat", False,
                 "which leaves their heads exposed to falling objects and head injuries.",
                 "Work should pause until hard hats are secured."),
    "Safety Shoes": ("safety shoes", True,
                     "which leaves their feet exposed to crushing and puncture injuries.",
                     "Work should pause until safety shoes are put on."),
    "Safety Gloves": ("safety gloves", True,
                      "which leaves their hands vulnerable to cuts, abrasions, and chemical burns.",
                      "Safety gloves must be equipped before resuming tasks."),
    "Safety Harness": ("safety harness", False,
                       "which creates a critical risk of fatal fall accidents from heights.",
                       "Workers must fasten safety harnesses to anchor points immediately."),
    "Welding Face Shield": ("welding face shield", False,
                            "which exposes their faces and eyes to intense ultraviolet radiation and sparks.",
                            "Welding face shields must be used before proceeding with hot work."),
    "Dust Mask": ("dust mask", False,
                  "which risks respiratory damage from inhaling airborne dust and toxic particles.",
                  "Dust masks must be properly fitted before continuing work in dusty conditions."),
    "Safety Glasses": ("safety glasses", True,
                       "which leaves their eyes unprotected against flying debris and liquid splashes.",
                       "Protective safety glasses must be worn immediately."),
}
ORDER = list(PPE)

Q1 = [  # (질문, Yes가 '준수'면 True)
    ("Is all required PPE being properly worn in this image?", True),
    ("Are all visible workers fully equipped with the necessary safety gear?", True),
    ("Does the personal protective equipment compliance meet safety standards in this scene?", True),
    ("Is any required PPE missing from the workers in this image?", False),
    ("Are there any personal protective equipment safety violations visible here?", False),
]
Q2 = [
    "List the status of each piece of PPE.",
    "What is the compliance status for each detected protective equipment item?",
    "Itemize the inspection status of all visible PPE in this scene.",
    "Detail whether each required safety gear item is worn or not.",
    "Provide a breakdown of each protective equipment item and its wearing status.",
]
Q3 = [
    "Summarize the PPE situation and what should be done.",
    "Provide an overall evaluation of PPE compliance along with necessary safety recommendations.",
    "Assess the safety gear compliance on site, describing the potential risks and corrective actions.",
    "What is the comprehensive assessment of protective equipment in this scene and the required response?",
    "Give a detailed summary of worker safety compliance, potential hazards, and recommended safety steps.",
]
NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


# ═════════════════════════ 도우미 ═════════════════════════
def merged_status(ppe):
    """[{'item','worn'}] → {item: worn}, 같은 보호구 중 하나라도 미착용이면 False"""
    st = {}
    for e in ppe:
        if e["item"] in PPE:
            st[e["item"]] = st.get(e["item"], True) and bool(e["worn"])
    return {k: st[k] for k in ORDER if k in st}


def name_list(items):
    names = [PPE[i][0] for i in items]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def be(items, past=False):
    plural = len(items) > 1 or PPE[items[0]][1]
    return ("were" if plural else "was") if past else ("are" if plural else "is")


def cap(s):
    return s[0].upper() + s[1:]


def lower1(s):
    return s[0].lower() + s[1:]


def worker_phrase(n):
    """(문장, 명사구) — 작업자 수 서술"""
    if n <= 0:
        return "A worker is in view.", "a worker in view"
    noun = f"{NUM.get(n, str(n))} worker" + ("" if n == 1 else "s")
    return f"{cap(noun)} {'is' if n == 1 else 'are'} visible.", noun


def risk_text(missing):
    """미착용 보호구들의 위험 문구 (첫 번째는 'which ...', 나머지는 'This also ...')"""
    first = PPE[missing[0]][2]
    extra = " ".join("This also " + PPE[m][2][len("which "):] for m in missing[1:])
    return first, extra


def action_text(missing):
    return " ".join(PPE[m][3] for m in missing)


def generate_ppe_vqa(item, source, k):
    """k = (출처, 준수/위반) 그룹 안에서의 순번 → 질문 템플릿 균등 배분"""
    ppe = item.get("ppe")
    if not ppe:
        return None
    st = merged_status(ppe)
    if not st:
        return None
    worn = [i for i, w in st.items() if w]
    missing = [i for i, w in st.items() if not w]
    violation = bool(missing)
    r_idx = {"q1": k % 5, "q2": (k // 5 + k) % 5, "q3": (k // 5 + 2 * k) % 5}
    n_workers = sum(1 for o in (item.get("environment") or {}).get("objects") or [] if o["name"] == "Worker")
    sent, noun = worker_phrase(n_workers)

    # Turn 1: 준수/위반 (질문 극성에 맞춘 Yes/No)
    q1, yes_is_ok = Q1[r_idx["q1"]]
    if violation:
        miss_txt = cap(name_list(missing)) + f" {be(missing)} missing."
        a1 = ("No. " if yes_is_ok else "Yes. ") + miss_txt
    else:
        a1 = "Yes. All required PPE is worn." if yes_is_ok else "No. No safety gear is missing."

    # Turn 2: 보호구별 상태
    a2 = " ".join(f"{cap(PPE[i][0])}: {'worn' if w else 'not worn'}." for i, w in st.items())

    # Turn 3: 종합 (작업자 수 + 착용/미착용 + 위험 + 조치)
    t = (k // 5 + k) % 3
    if not violation:
        L = name_list(worn)
        a3 = [
            f"{sent} The {L} {be(worn)} worn, so no PPE violation is visible. No corrective action is needed.",
            f"Safety inspection shows {noun}. The {L} {be(worn)} properly worn, so the PPE requirements are met. Work can continue.",
            f"Regarding PPE adherence, full compliance is observed for the {L} among {noun}. No safety action is required.",
        ][t]
    else:
        risk1, risk_extra = risk_text(missing)
        M = name_list(missing)
        act = action_text(missing)
        worn_part = f"The {name_list(worn)} {be(worn)} worn, but " if worn else ""
        if t == 0:
            a3 = f"{sent} {worn_part}{'the ' + M if worn else 'The ' + M} {be(missing)} not worn, {risk1}"
            a3 = a3 + (" " + risk_extra if risk_extra else "") + " " + act
        elif t == 1:
            lead = f"While the {name_list(worn)} {be(worn)} properly maintained, the {M} {be(missing)} missing, " if worn \
                else f"The {M} {be(missing)} missing, "
            a3 = f"Safety inspection shows {noun}. {lead}{risk1}"
            a3 = a3 + (" " + risk_extra if risk_extra else "") + " " + act
        else:
            verb = PPE[missing[0]][2][len("which "):]
            a3 = f"Regarding PPE adherence, the {M} {be(missing)} not worn among {noun}. This {verb}"
            a3 = a3 + (" " + risk_extra if risk_extra else "") + " " + act
    conv = [
        {"from": "human", "value": "<image>\n" + q1}, {"from": "vlm", "value": a1},
        {"from": "human", "value": Q2[r_idx["q2"]]}, {"from": "vlm", "value": a2},
        {"from": "human", "value": Q3[r_idx["q3"]]}, {"from": "vlm", "value": a3},
    ]
    return {"id": item["id"], "image": item["image"], "conversations": conv}, violation


def process_files(input_files, output_path):
    out, counters, viol = [], Counter(), 0
    for source, path in input_files:
        if not os.path.exists(path):
            print(f"File not found, skipping: {path}")
            continue
        print(f"Reading: {path}")
        data = json.load(open(path, encoding="utf-8"))
        print(f"  Items: {len(data)}")
        for item in sorted(data, key=lambda x: str(x["id"])):   # 순번을 id 순으로 고정 → 다시 만들어도 같은 결과
            ppe = item.get("ppe")
            if not ppe:
                continue
            st = merged_status(ppe)
            if not st:
                continue
            g = (source, any(not w for w in st.values()))
            res = generate_ppe_vqa(item, source, counters[g])
            counters[g] += 1
            out.append(res[0])
            viol += res[1]
    print(f"\nGenerated: {len(out)} VQA samples (위반 {viol} / 준수 {len(out) - viol})")
    for (s, v), n in sorted(counters.items()):
        print(f"   {s:14s} {'위반' if v else '준수'} {n}")
    json.dump(out, open(output_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate PPE VQA dataset from unified JSON")
    ap.add_argument("--input_dir", required=True, help="Path to folder containing json files")
    ap.add_argument("--output_dir", required=True, help="Path to output folder for VQA files")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    domains = ["construction", "manufacturing", "electrical"]
    print("--- Processing Validation Data ---")
    process_files([(d, os.path.join(args.input_dir, f"val_{d}.json")) for d in domains],
                  os.path.join(args.output_dir, "vqa_ppe_val.json"))
    print("--- Processing Training Data ---")
    process_files([(d, os.path.join(args.input_dir, f"train_{d}.json")) for d in domains],
                  os.path.join(args.output_dir, "vqa_ppe_train.json"))
    print("=== All done ===")
