"""
Action VQA Generator (v2 — 'VQA 생성 규칙 v2' 기준)
- 입력: 통합 포맷 json (construction, manufacturing, electrical)
- 출력: vqa_action_val.json / vqa_action_train.json (LLaVA 포맷, human/vlm 3턴)
- action.label이 null인 데이터는 제외 (단, 제조 정상 장면 code=no-accident는 '안전'으로 포함)
- 경고/안전 이진 분류: 데이터는 사고 장면이 아니라 사고가 날 수 있는 위험을 보이므로 '경고'로 답한다
  (주의요망작업 C-01~C-05도 위험. 건설은 사고 전 장면이라 'could'로, 제조·전기는 사고 순간 프레임도 있어
   사고 전/후 어느 쪽이어도 참인 '상황 묘사'로 서술한다)
- Turn 1: 경고/안전 판정 (질문 극성에 맞춘 Yes/No)
- Turn 2: 예상 사고 유형 (주의요망작업은 작업 종류)
- Turn 3: 왜 경고인가/왜 안전한가 — action.code → 시나리오 문장 (날씨·객체 목록·보호구는 넣지 않음)

※ 건설 시나리오 105종 영문 문장은 AI Hub 시나리오 표를 번역한 초안. 팀 검토 후 문장만 고치면 된다.
※ 사고 유형 label 매핑이 바뀌면 LABEL_RISK만 고치면 된다.

Usage:
  python vqa_action.py --input_dir ./json파일 --output_dir ./vqa
"""
import argparse
import json
import os
import random
import re

SEED = 42

# ═════════════════════════ 문장 사전 ═════════════════════════
# ── 사고 유형 label → Turn 2 문구 (팀이 매핑을 바꾸면 여기만 수정) ──
LABEL_RISK = {
    "Falling Object": "falling objects",
    "Fall": "falls from height",
    "Caught-in/Pinched": "being caught or pinched",
    "Fire": "fire",
    "Tip-over": "tip-over",
    "Struck-by": "being struck",
    "Electric Shock": "electric shock",
}

# ── 건설: 비정상(N) = 경고, 정상(Y) = 안전, 주의요망(C) = 경고 ──
CONSTRUCTION = {
    # 추락
    "N-01": "The work platform on the system scaffold is improperly installed, so a worker could fall from it.",
    "N-02": "The hatch of the work platform is left open, so a worker could fall through the opening.",
    "N-03": "The cover over the floor opening is improperly installed, so a worker could fall through the opening.",
    "N-04": "The safety railing around the opening is improperly installed, so a worker could fall into it.",
    "N-05": "The safety railing at the edge is improperly installed, so a worker could fall from the edge.",
    "N-06": "The vertical safety net at the edge is improperly installed, so a worker could fall from the edge.",
    "N-07": "The mobile scaffold has an improperly installed safety railing, so a worker on it could fall.",
    "N-08": "A step ladder is placed on top of the mobile scaffold platform, so a worker standing on it could lose balance and fall.",
    "N-09": "The ladder is set up on top of stacked materials, so it could slip and the worker could fall.",
    "N-10": "A worker is standing on the top step of the ladder, where they could lose balance and fall.",
    # 낙하
    "N-11": "Objects are left on the system scaffold where they could fall onto people below.",
    "N-12": "Workers are on the upper and lower levels of the system scaffold at the same time, so a dropped tool or material could strike the worker below.",
    "N-13": "The protective canopy over the entrance is improperly installed, so falling objects could strike people entering below.",
    "N-14": "The falling object prevention net is improperly installed, so debris could fall onto people below.",
    "N-15": "Materials are placed on the edge of the formwork where they could fall onto workers below.",
    "N-16": "Formwork is being installed or removed at upper and lower positions at the same time, so falling parts could strike the worker below.",
    "N-17": "The ladder truck is overloaded, so materials could fall from it during lifting.",
    "N-18": "The ladder truck is operating without a signal person, so lifted materials could fall onto people nearby.",
    "N-19": "The mobile crane is lifting without a signal person, so a load could fall onto workers in its path.",
    "N-20": "The mobile crane is lifting materials without a steel lifting box, so the load could fall.",
    # 협착
    "N-21": "Pipe work is being done without a signal person, so a worker could be caught by the equipment or pipes.",
    "N-22": "The excavator is lifting materials without a signal person, so a worker could be caught or crushed.",
    "N-23": "The over-rise prevention bar on the scissor lift is not set to the proper height, so a worker could be pinched against the structure above.",
    "N-24": "A worker is inside the danger radius of the aerial work platform and could be caught or crushed by it.",
    "N-25": "The dump truck is operating without a signal person, so a worker could be caught or run over.",
    "N-26": "A worker is inside the danger radius of the dump truck and could be caught or run over.",
    "N-27": "The excavator is operating without a signal person, so a worker could be struck or caught by it.",
    "N-28": "A worker is within the swing radius of the excavator and could be caught or crushed.",
    "N-29": "The concrete mixer truck is operating without a signal person, so a worker could be caught or run over.",
    "N-30": "A worker is inside the danger radius of the concrete mixer truck and could be caught or run over.",
    # 화재
    "N-31": "Indoor finishing work is being done without a portable ventilator, so fumes could build up and ignite.",
    "N-32": "A heater is placed near indoor finishing work, so flammable fumes or materials could catch fire.",
    "N-33": "Welding is being done with no fire extinguisher nearby, so a fire started by sparks could spread.",
    "N-34": "Welding is being done next to flammable materials, so sparks could start a fire.",
    "N-35": "A heater is used in the material storage yard with no fire extinguisher nearby, so a fire could spread.",
    "N-36": "An oxygen cutting torch is kept in the material storage yard with no fire extinguisher nearby, so a fire could spread.",
    "N-37": "There is no fire extinguisher outside the hazardous material storage, so a fire could not be controlled quickly.",
    "N-38": "Flammable materials are placed outside the hazardous material storage, so they could catch fire.",
    "N-39": "A circular saw is being used with no fire extinguisher nearby, so sparks could start a fire.",
    "N-40": "Flammable materials are placed near circular saw work, so sparks could ignite them.",
    # 전도
    "N-41": "The shoring post support is installed without a wedge, so it could tip over.",
    "N-42": "The formwork brace is improperly installed, so the formwork could tip over.",
    "N-43": "Materials are stacked at the end of the trestle scaffold, so it could tip over.",
    "N-44": "The trestle scaffold is set up on top of stacked materials, so it could tip over.",
    "N-45": "The concrete pump truck's anti-tip supports are not properly set, so it could tip over.",
    "N-46": "The concrete pump truck is operating without a signal person, so the boom could strike a worker or the truck could tip over.",
    "N-47": "The auger crane's anti-tip devices are not properly set, so it could tip over.",
    "N-48": "The auger crane is operating without a signal person, so it could tip over or strike a worker.",
    "N-49": "The forklift is operating without a signal person, so it could tip over or strike a worker.",
    "N-50": "The forklift is loaded above the driver's line of sight, so the load or the forklift could tip over.",
    # ── 정상(Y) ──
    "Y-01": "The work platform on the system scaffold is properly installed, so the risk of falling is controlled.",
    "Y-02": "The hatch of the work platform is closed, so the risk of falling through it is controlled.",
    "Y-03": "The floor opening is covered, so the risk of falling into it is controlled.",
    "Y-04": "A safety railing is installed around the opening, so the risk of falling is controlled.",
    "Y-05": "A safety railing is installed at the edge, so the risk of falling is controlled.",
    "Y-06": "A vertical safety net is installed at the edge, so the risk of falling is controlled.",
    "Y-07": "The mobile scaffold has a safety railing installed, so the risk of falling is controlled.",
    "Y-08": "No step ladder is placed on the mobile scaffold platform, so the risk of falling is controlled.",
    "Y-09": "The ladder is set up properly on stable ground, so the risk of falling is controlled.",
    "Y-10": "The worker is standing below the top step of the ladder, so the risk of falling is controlled.",
    "Y-11": "No loose objects are left on the system scaffold, so the risk of falling objects is controlled.",
    "Y-12": "Work on the system scaffold is done on only one level at a time, so no one is exposed to objects falling from above.",
    "Y-13": "A protective canopy is installed over the entrance, so people below are protected from falling objects.",
    "Y-14": "A falling object prevention net is installed, so people below are protected from falling debris.",
    "Y-15": "No materials are placed on the edge of the formwork, so the risk of falling objects is controlled.",
    "Y-16": "Formwork is installed or removed on only one level at a time, so no one is exposed to falling parts.",
    "Y-17": "The ladder truck is loaded within its limits, so the risk of materials falling is controlled.",
    "Y-18": "A signal person is guiding the ladder truck, so the risk of falling materials is controlled.",
    "Y-19": "A signal person is guiding the mobile crane, so the risk from falling loads is controlled.",
    "Y-20": "The mobile crane is lifting materials in a steel lifting box, so the risk of the load falling is controlled.",
    "Y-21": "A signal person is guiding the pipe work, so the risk of workers being caught is controlled.",
    "Y-22": "A signal person is guiding the excavator's lifting work, so the risk of workers being caught is controlled.",
    "Y-23": "The over-rise prevention bar on the scissor lift is set to the proper height, so the risk of being pinched is controlled.",
    "Y-24": "Workers stay outside the danger radius of the scissor lift, so the risk of being caught is controlled.",
    "Y-25": "A signal person is guiding the dump truck, so the risk of workers being caught is controlled.",
    "Y-26": "Workers stay outside the danger radius of the dump truck, so the risk of being caught is controlled.",
    "Y-27": "A signal person is guiding the excavator, so the risk of workers being caught is controlled.",
    "Y-28": "Workers stay outside the excavator's swing radius, so the risk of being caught is controlled.",
    "Y-29": "A signal person is guiding the concrete mixer truck, so the risk of workers being caught is controlled.",
    "Y-30": "Workers stay outside the danger radius of the concrete mixer truck, so the risk of being caught is controlled.",
    "Y-31": "A portable ventilator is set up for the indoor finishing work, so the risk of fumes igniting is controlled.",
    "Y-32": "No heater is placed near the indoor finishing work, so the risk of fire is controlled.",
    "Y-33": "A fire extinguisher is placed next to the welding machine, so the fire risk is controlled.",
    "Y-34": "Welding is done next to non-combustible materials only, so the fire risk is controlled.",
    "Y-35": "A fire extinguisher is placed near the heater in the material storage yard, so the fire risk is controlled.",
    "Y-36": "A fire extinguisher is placed near the oxygen cutting torch in the storage yard, so the fire risk is controlled.",
    "Y-37": "A fire extinguisher is placed outside the hazardous material storage, so the fire risk is controlled.",
    "Y-38": "Only non-combustible materials are placed outside the hazardous material storage, so the fire risk is controlled.",
    "Y-39": "A fire extinguisher and a spark guard are in place for the circular saw work, so the fire risk is controlled.",
    "Y-40": "The circular saw is used next to non-combustible materials only, so the fire risk is controlled.",
    "Y-41": "The shoring post supports are properly wedged, so the risk of tipping over is controlled.",
    "Y-42": "The formwork braces are properly installed, so the risk of the formwork tipping over is controlled.",
    "Y-43": "Materials and tools are placed properly on the trestle scaffold, so the risk of tipping over is controlled.",
    "Y-44": "The trestle scaffold is set up properly on stable ground, so the risk of tipping over is controlled.",
    "Y-45": "The concrete pump truck's anti-tip supports are properly set, so the risk of tipping over is controlled.",
    "Y-46": "A signal person is guiding the concrete pump truck, so the risk of tipping over or being struck is controlled.",
    "Y-47": "The auger crane's anti-tip devices are properly set, so the risk of tipping over is controlled.",
    "Y-48": "A signal person is guiding the auger crane, so the risk of tipping over or being struck is controlled.",
    "Y-49": "A signal person is guiding the forklift, so the risk of tipping over or being struck is controlled.",
    "Y-50": "The forklift load is kept below the driver's line of sight, so the risk of tipping over is controlled.",
}

# 주의요망작업: (Turn 2에 쓸 작업명, Turn 3 문장)
CAUTION = {
    "C-01": ("tower crane lifting work", "A tower crane is lifting loads overhead, so workers should stay clear of the area beneath the load."),
    "C-02": ("road roller work", "A road roller is operating, so workers nearby should keep clear of its path."),
    "C-03": ("loading and unloading work", "Materials are being loaded or unloaded, so workers should watch for falling or shifting cargo."),
    "C-04": ("waterproof painting work", "Waterproof paint is being applied, so workers should watch for slippery surfaces and paint fumes."),
    "C-05": ("pile driving work", "A pile driver is operating, so workers should stay outside its operating radius."),
}

# ── 제조: 이벤트별 문장 틀 ({m} = 설비명). 사고 직전·사고 순간 프레임 모두에 참인 상황 묘사 ──
MANUFACTURING = {
    "jam": [
        "A worker's hand or body is in the pinch zone of the {m}, which is a caught-in situation.",
        "This is a caught-in situation: the worker is inside the operating area of the {m}.",
    ],
    "fall-off": [
        "A worker is in a fall-from-height situation on or near the {m}.",
        "The scene shows a worker at an elevated position on the {m}, exposed to a fall from height.",
    ],
    "hit": [
        "A worker near the {m} is in the path of a falling or flying object.",
        "This is a struck-by-object situation near the {m}, with a worker exposed to being hit.",
    ],
    "bump": [
        "A worker is in a collision situation with the {m} or a moving object near it.",
        "The scene shows a worker in the path of moving parts near the {m}.",
    ],
    "fall-down": [
        "A worker near the {m} is involved in a slip, trip or fall-down situation.",
        "The scene shows a worker near the {m} losing balance or down on the floor.",
    ],
    "general-electric-fire": [
        "Fire or smoke is visible near the {m}, which can spread and injure workers.",
        "There is a fire near the {m} that needs to be controlled before it spreads.",
    ],
    "no-accident": [
        "A worker is operating the {m} normally while staying out of its danger area.",
        "Work around the {m} is proceeding normally with no one in a hazardous position.",
    ],
}

# ── 전기: 사고유형 × Positive(경고)/Negative(안전). {e} = 관여 장비 ──
ELECTRICAL = {
    "감전(Positive)": [
        "A worker is in contact with or very close to energized parts near {e}, which is an electric shock situation.",
        "The scene shows a worker handling live electrical equipment near {e} without enough clearance.",
        "Work near live lines around {e} exposes the worker to electric shock.",
    ],
    "감전(Negative)": [
        "The worker near {e} is keeping a safe distance from live parts, so the risk of electric shock is controlled.",
        "Work near {e} is done with proper clearance from energized parts, so an electric shock is unlikely.",
        "The worker is following safe procedures around the live equipment near {e}.",
    ],
    "추락(Positive)": [
        "A worker at height on {e} is in a fall situation.",
        "The worker at height near {e} is not adequately secured and is exposed to a fall.",
        "The scene shows elevated work on {e} with exposure to a fall from height.",
    ],
    "추락(Negative)": [
        "The worker at height on {e} appears secured, so the risk of falling is controlled.",
        "Work at height on {e} is being done in a stable position, so a fall is unlikely.",
        "The elevated work on {e} follows safe practice, keeping the fall risk under control.",
    ],
    "고소차량협착(Positive)": [
        "A worker is in the pinch zone between the boom or bucket of the aerial work vehicle and a nearby structure.",
        "The scene shows a caught-in situation involving the moving boom of the aerial work vehicle.",
        "The worker is positioned where the aerial work vehicle's bucket meets {e}, a pinch point.",
    ],
    "고소차량협착(Negative)": [
        "The worker is positioned clear of the aerial work vehicle's moving boom, so the risk of being caught is controlled.",
        "The aerial work vehicle is operated with the worker kept out of its pinch points.",
        "No one is in the path of the aerial work vehicle's boom, so a pinching accident is unlikely.",
    ],
    "케이블협착(Positive)": [
        "A worker's hand or body is in the pinch zone between the cable and {e}.",
        "The worker is handling the cable near {e} with a hand inside the pinch zone.",
        "Cable work near {e} places the worker in a caught-in situation.",
    ],
    "케이블협착(Negative)": [
        "The worker is handling the cable near {e} while keeping clear of pinch points.",
        "Cable work near {e} is done in a safe position, so the risk of being caught is controlled.",
        "The worker keeps their hands away from the moving cable and {e}.",
    ],
    "낙하(Positive)": [
        "Workers near {e} are exposed to tools or materials falling from the elevated work position.",
        "A worker is below work at height near {e}, in the path of falling objects.",
        "Materials are handled at height near {e} without protection, exposing people below to falling objects.",
    ],
    "낙하(Negative)": [
        "Tools and materials at height near {e} are secured, so the risk of falling objects is controlled.",
        "No one is working below the elevated work near {e}, so falling objects are unlikely to hit anyone.",
        "The work at height near {e} is organized so that nothing can drop onto people below.",
    ],
}

# ── 사진에 관여 장비가 라벨되지 않은 경우의 문장 (전기 약 80%, 제조 화재·정상 장면) ──
ELECTRICAL_NOEQ = {
    "감전(Positive)": [
        "A worker is in contact with or very close to energized parts, which is an electric shock situation.",
        "The scene shows a worker handling live electrical equipment without enough clearance.",
        "Work near live lines exposes the worker to electric shock.",
    ],
    "감전(Negative)": [
        "The worker is keeping a safe distance from live parts, so the risk of electric shock is controlled.",
        "Work is done with proper clearance from energized parts, so an electric shock is unlikely.",
        "The worker is following safe procedures around the live electrical equipment.",
    ],
    "추락(Positive)": [
        "A worker at height is in a fall situation.",
        "The worker at height is not adequately secured and is exposed to a fall.",
        "The scene shows elevated work with exposure to a fall from height.",
    ],
    "추락(Negative)": [
        "The worker at height appears secured, so the risk of falling is controlled.",
        "Work at height is being done in a stable position, so a fall is unlikely.",
        "The elevated work follows safe practice, keeping the fall risk under control.",
    ],
    "고소차량협착(Positive)": ELECTRICAL["고소차량협착(Positive)"][:2],
    "고소차량협착(Negative)": ELECTRICAL["고소차량협착(Negative)"],
    "케이블협착(Positive)": [
        "A worker's hand or body is in the pinch zone of the moving cable.",
        "The worker is handling the cable with a hand inside the pinch zone.",
        "Cable work places the worker in a caught-in situation.",
    ],
    "케이블협착(Negative)": [
        "The worker is handling the cable while keeping clear of pinch points.",
        "Cable work is done in a safe position, so the risk of being caught is controlled.",
        "The worker keeps their hands away from the moving cable.",
    ],
    "낙하(Positive)": [
        "Workers are exposed to tools or materials falling from the elevated work position.",
        "A worker is below work at height, in the path of falling objects.",
        "Materials are handled at height without protection, exposing people below to falling objects.",
    ],
    "낙하(Negative)": [
        "Tools and materials at height are secured, so the risk of falling objects is controlled.",
        "No one is working below the elevated work, so falling objects are unlikely to hit anyone.",
        "The work at height is organized so that nothing can drop onto people below.",
    ],
}
# 전기 사진의 스마트스틱(활선 작업용 절연봉) 사용 여부 — 사진에 보이는 사실이라 감전 서술에 덧붙임
SMART_STICK = {
    "Hand Wearing Smart Stick": "The worker is using a hot stick for the live-line work.",
    "Hand Without Smart Stick": "The worker is not using a hot stick for the live-line work.",
}
MANUFACTURING_NOEQ = {
    "general-electric-fire": [
        "Fire or smoke is visible in the facility, which can spread and injure workers.",
        "There is a fire inside the facility that needs to be controlled before it spreads.",
    ],
    "no-accident": [
        "A worker is carrying out normal work while staying out of any danger area.",
        "Work in the facility is proceeding normally with no one in a hazardous position.",
    ],
}
GENERIC_EQ = "the equipment"   # 위 사전에 없는 경우의 마지막 대체어


# ═════════════════════════ 도우미 ═════════════════════════
HEAVY_NAMES = {
    "injection-machine", "molding-machine", "overhead-crane", "die-spotting-press",
    "milling-machine", "machine-tool", "conveyor-belt",
    "Work Vehicle", "Cable Laying Equipment", "Substation Equipment",
}
NICE_NAMES = {
    "injection-machine": "injection molding machine", "molding-machine": "molding machine",
    "overhead-crane": "overhead crane", "die-spotting-press": "die spotting press",
    "milling-machine": "milling machine", "machine-tool": "machine tool", "movable-stand": "movable stand",
    "mold-frame": "mold frame", "conveyor-belt": "conveyor belt",
    "Work Vehicle": "the aerial work vehicle", "Cable Laying Equipment": "the cable laying equipment",
    "Transmission Tower": "the transmission tower", "Substation Equipment": "the substation equipment",
}
BODY_PART = re.compile(r"^(Head|Hand|Torso)\s+(With|Without|Wearing)\b", re.I)


def nice(name):
    if name in NICE_NAMES:
        return NICE_NAMES[name].replace("the ", "", 1)
    return " ".join(w if w.isupper() else w.lower() for w in name.replace("-", " ").split())


def main_equipment(item):
    """사고에 관여하는 설비/장비 1개 (제조·전기 Turn 3용)"""
    for o in (item.get("environment") or {}).get("objects") or []:
        if BODY_PART.match(o["name"]):
            continue
        if o["name"] in HEAVY_NAMES or o.get("category") in ("Production Equipment", "Electrical Equipment"):
            return o["name"]
    return None


# ═════════════════════════ 질문 템플릿 ═════════════════════════
ACT_Q1 = [  # (질문, Yes가 '경고'면 True)
    ("Is there a potentially dangerous situation in this image?", True),
    ("Does this image show a hazardous condition?", True),
    ("Should a safety warning be issued for this scene?", True),
    ("Is there a risk of an accident in this scene?", True),
    ("Is the work environment in this image safe?", False),
    ("Is this scene free of accident risk?", False),
]
ACT_Q2 = [
    "What type of accident is involved here?",
    "What kind of hazard can be identified?",
    "What safety risk does this scene involve?",
    "Which accident type is this scene related to?",
    "What is the main risk in this situation?",
]
ACT_Q3 = [
    "Explain why this situation is or is not dangerous.",
    "Describe the safety situation in this scene.",
    "What is happening in terms of safety in this image?",
    "Why did you make that judgment?",
    "Explain the hazard, or why the scene is safe.",
]
WARN_SUFFIX = ["", " This should be corrected before work continues.", " Immediate corrective action is needed."]
SAFE_SUFFIX = ["", " No corrective action appears necessary."]
CAUTION_SUFFIX = ["", " Workers should stay alert throughout this work.", " Extra care is needed while this work is under way."]
# 제조·전기 위험 장면: 사고 직전/순간 모두에 맞는 '즉시 조치' 표현 (건설의 'corrected'는 사고 전 장면용)
ACCIDENT_SUFFIX = ["", " Immediate safety action is needed.", " Work should be stopped and the situation checked right away."]
FIRE_SUFFIX = ["", " The fire should be put out and workers moved away immediately.", " An immediate fire response is needed."]


# ═════════════════════════ 생성 ═════════════════════════
def generate_action_vqa(item, source):
    """하나의 데이터에서 Action 3-turn VQA 생성. 대상 아니면 None, 문장 사전에 없는 code면 'MISSING:...'"""
    act = item.get("action") or {}
    label, code, warn = act.get("label"), act.get("code") or "", bool(act.get("is_danger"))
    if label is None and code != "no-accident":
        return None
    r = random.Random(f"{SEED}-action-{item['id']}")   # 다시 만들어도 같은 결과

    # Turn 3 문장
    if source == "construction":
        s3 = CAUTION[code][1] if code in CAUTION else CONSTRUCTION.get(code)
    elif source == "manufacturing":
        m = main_equipment(item)
        if m:
            tmpl = MANUFACTURING.get(code)
            s3 = r.choice(tmpl).format(m=nice(m)) if tmpl else None
        elif code in MANUFACTURING_NOEQ:
            s3 = r.choice(MANUFACTURING_NOEQ[code])
        else:
            tmpl = MANUFACTURING.get(code)
            s3 = r.choice(tmpl).format(m="equipment") if tmpl else None
    else:
        e = main_equipment(item)
        if e:
            tmpl = ELECTRICAL.get(code)
            s3 = r.choice(tmpl).format(e=NICE_NAMES.get(e, nice(e))) if tmpl else None
        else:
            tmpl = ELECTRICAL_NOEQ.get(code)
            s3 = r.choice(tmpl).format(e=GENERIC_EQ) if tmpl else None
        if s3 and code.startswith("감전"):
            names = {o["name"] for o in (item.get("environment") or {}).get("objects") or []}
            s3 += "".join(" " + v for k, v in SMART_STICK.items() if k in names)
    if not s3:
        return f"MISSING:{source}/{code}"

    # Turn 1: 경고/안전
    q1, yes_is_warn = r.choice(ACT_Q1)
    yes = warn == yes_is_warn
    if warn:
        a1 = ("Yes. " if yes else "No. ") + r.choice(["This situation calls for a safety warning.",
                                                      "There is a potential hazard.", "This is a dangerous situation."])
    else:
        a1 = ("Yes. " if yes else "No. ") + r.choice(["The situation appears safe.", "No immediate risk is visible."])

    # Turn 2: 예상 사고 유형
    if code in CAUTION:
        a2 = f"Caution is required for {CAUTION[code][0]}."
    elif code == "no-accident":
        a2 = "No immediate accident risk. Normal work is in progress."
    elif warn:
        a2 = r.choice([f"There is a risk of {LABEL_RISK.get(label, label.lower())}.",
                       f"{label}: the main risk is {LABEL_RISK.get(label, label.lower())}."])
    else:
        a2 = f"No immediate risk. The scene is related to {LABEL_RISK.get(label, label.lower())}, but safety measures appear to be in place."

    # Turn 3: 왜 경고/안전인가
    pre = r.choice(["", "In this scene, ", "Here, "])
    s3 = pre + (s3[0].lower() + s3[1:] if pre else s3)
    if code in CAUTION:   # 주의요망작업은 '고칠 것'이 아니라 '주의할 작업'
        s3 += r.choice(CAUTION_SUFFIX)
    elif code == "general-electric-fire":
        s3 += r.choice(FIRE_SUFFIX)
    elif warn and source in ("manufacturing", "electrical"):
        s3 += r.choice(ACCIDENT_SUFFIX)
    else:
        s3 += r.choice(WARN_SUFFIX if warn else SAFE_SUFFIX)

    conversations = [
        {"from": "human", "value": "<image>\n" + q1}, {"from": "vlm", "value": a1},
        {"from": "human", "value": r.choice(ACT_Q2)}, {"from": "vlm", "value": a2},
        {"from": "human", "value": r.choice(ACT_Q3)}, {"from": "vlm", "value": s3},
    ]
    return {"id": item["id"], "image": item["image"], "conversations": conversations}


def process_files(input_files, output_path):
    """여러 JSON 파일을 읽고 병합하여 하나의 VQA 파일을 생성"""
    vqa_data, skipped, missing = [], 0, {}
    for source, input_path in input_files:
        if not os.path.exists(input_path):
            print(f"File not found, skipping: {input_path}")
            continue
        print(f"Reading: {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  Items: {len(data)}")
        for item in data:
            result = generate_action_vqa(item, source)
            if result is None:
                skipped += 1
            elif isinstance(result, str):
                missing[result] = missing.get(result, 0) + 1
            else:
                vqa_data.append(result)

    n_warn = sum(v["conversations"][1]["value"].startswith(("Yes. This", "Yes. There", "Yes. An", "No. This", "No. There", "No. An"))
                 for v in vqa_data)
    print(f"\nGenerated: {len(vqa_data)} VQA samples (위험 {n_warn} / 안전 {len(vqa_data) - n_warn})")
    print(f"Skipped (null label): {skipped}")
    if missing:
        print(f"⚠ 문장 사전에 없는 code (제외됨): {missing}")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(vqa_data, f, ensure_ascii=False, indent=2)
    print(f"Saved: {output_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Action VQA dataset (v2) from unified JSON")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to folder containing json files")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to output folder for VQA files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    domains = ["construction", "manufacturing", "electrical"]

    print("--- Processing Validation Data ---")
    process_files([(d, os.path.join(args.input_dir, f"val_{d}.json")) for d in domains],
                  os.path.join(args.output_dir, "vqa_action_val.json"))

    print("--- Processing Training Data ---")
    process_files([(d, os.path.join(args.input_dir, f"train_{d}.json")) for d in domains],
                  os.path.join(args.output_dir, "vqa_action_train.json"))

    print("=== All done ===")