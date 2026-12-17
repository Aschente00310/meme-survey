"""迷因用語理解問卷：模型施測核心程式。

只讀「公開版題庫」（不含正確答案）。計分在 score.py 另外做。
API 金鑰一律由使用者在 Colab「密鑰」欄自己輸入，本檔不讀檔、不存、不印出金鑰。

防止模型上網：所有 API 請求都不帶任何工具（沒有網路搜尋、沒有 grounding）；
名稱含 search 的型號直接拒絕；若回應仍出現工具呼叫、網頁引用或搜尋 grounding，
該筆作答記為 SearchDetected 錯誤、不重試、不計分。開源模型在 Colab 本機推論，沒有連網能力。

用法（Colab）見 ai_eval.ipynb；本機測試：python test_meme_eval.py
"""
import csv
import io
import json
import math
import os
import re
import time
import urllib.request
from datetime import datetime, timezone

PROMPT_VERSION = "v2-2026-12-17"  # v2：新增 seq 條件；其他條件的提示文字不變
PUBLIC_ITEMS_URL = ("https://raw.githubusercontent.com/Aschente00310/meme-survey/main/"
                    "items/%E9%A1%8C%E5%BA%AB_%E5%85%AC%E9%96%8B%E7%89%88.csv")
DK = "不知道"
FAMILIARITY = ["沒看過", "看過但不懂", "看過也懂", "自己會用"]   # 與人類問卷相同
LETTERS = "ABCDEFGH"

OUT_FIELDS = ["model_label", "model_id", "condition", "item_id", "rotation", "repeat",
              "option_order", "chosen_letter", "chosen_option", "probs", "letter_mass",
              "raw_output", "error", "prompt_version", "timestamp"]


# ---------------------------------------------------------------- 題目

def load_items(source=PUBLIC_ITEMS_URL, version="B"):
    """讀公開版題庫，只取該版問卷的題目。source 可以是網址或本機路徑。"""
    if source.startswith("http"):
        with urllib.request.urlopen(source, timeout=30) as r:
            text = r.read().decode("utf-8-sig")
    else:
        with open(source, encoding="utf-8-sig") as f:
            text = f.read()
    rows = list(csv.DictReader(io.StringIO(text)))
    if rows and "正確答案" in rows[0]:
        raise ValueError("這份題庫含有正確答案欄，施測請用公開版題庫。")
    items = [r for r in rows if (r.get("問卷") or "").strip() == version]
    for it in items:
        if (it.get("圖片") or "").strip():
            raise ValueError(f"{it['item_id']} 有圖片，目前的純文字施測不支援。")
    return items


def substantive_options(item):
    opts = [o.strip() for o in item["選項"].split("|") if o.strip()]
    return [o for o in opts if o != DK]


# ---------------------------------------------------------------- 施測工作

def build_tasks(items, conditions=("dk", "forced", "fam", "seq", "text"), repeats=1):
    """展開成一筆一筆的提問。

    dk     ：保留「不知道」（放最後），實質選項輪轉 n 次
    forced ：拿掉「不知道」，實質選項輪轉 n 次
    fam    ：熟悉度 4 選 1，輪轉 4 次（獨立提問）
    seq    ：照人類問卷的順序，同一段對話裡先答熟悉度、再答題意（保留「不知道」）。
             熟悉度那一輪的回答，依序固定成四個等級各跑一次（條件名稱 seq:沒看過 等），
             題意選項輪轉 n 次。計分時再用 fam 條件的熟悉度機率加權，
             得到「模型自評某個等級時，選不知道、選對的機率」，和人類資料逐格對照。
    text   ：填空題直接作答一次
    """
    tasks = []
    for it in items:
        if it["題型"] == "text":
            if "text" in conditions:
                for rep in range(repeats):
                    tasks.append(dict(item=it, condition="text", rotation=0, repeat=rep, options=[]))
        else:
            subs = substantive_options(it)
            for cond in ("dk", "forced"):
                if cond not in conditions:
                    continue
                for r in range(len(subs)):
                    order = subs[r:] + subs[:r]
                    if cond == "dk":
                        order = order + [DK]
                    for rep in range(repeats):
                        tasks.append(dict(item=it, condition=cond, rotation=r, repeat=rep, options=order))
        if ("seq" in conditions and it["題型"] != "text"
                and it.get("注意力檢查", "").strip().upper() != "Y"):
            subs = substantive_options(it)
            for f in FAMILIARITY:
                for r in range(len(subs)):
                    order = subs[r:] + subs[:r] + [DK]
                    for rep in range(repeats):
                        tasks.append(dict(item=it, condition=f"seq:{f}", rotation=r, repeat=rep,
                                          options=order, prior_fam=f))
        if "fam" in conditions and it.get("注意力檢查", "").strip().upper() != "Y":
            for r in range(len(FAMILIARITY)):
                order = FAMILIARITY[r:] + FAMILIARITY[:r]
                for rep in range(repeats):
                    tasks.append(dict(item=it, condition="fam", rotation=r, repeat=rep, options=order))
    for t in tasks:
        t["key"] = f"{t['item']['item_id']}|{t['condition']}|{t['rotation']}|{t['repeat']}"
    return tasks


def load_background(path):
    """讀「背景提示」檔（item_id, 背景）。這個檔只放使用者雲端硬碟，不進 GitHub。"""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {r["item_id"].strip(): r["背景"].strip() for r in rows if (r.get("背景") or "").strip()}


def build_bg_tasks(items, background):
    """背景知識條件：只對有背景的選擇題，在題目前加一段背景，再做 dk 與 forced（各自輪轉）。

    背景只寫來源、時間、原始情境與必要的文化指涉，不說明語言機制、不暗示答案。
    條件名稱為 bg_dk、bg_forced，和沒有背景的 dk、forced 對照。
    """
    tasks = []
    for it in items:
        bg = background.get(it["item_id"])
        if not bg or it["題型"] == "text":
            continue
        for t in build_tasks([it], conditions=("dk", "forced")):
            t["condition"] = "bg_" + t["condition"]
            t["background"] = bg
            t["key"] = f"{it['item_id']}|{t['condition']}|{t['rotation']}|{t['repeat']}"
            tasks.append(t)
    return tasks


SYSTEM_PROMPT = ("你將作答一份關於臺灣網路用語的問卷。請依你自己的理解作答，"
                 "不要查資料。")


def make_messages(task):
    it = task["item"]
    ctx = (it.get("情境") or "").strip()
    shown = (it.get("顯示文字") or "").strip()
    head = (ctx + "\n" if ctx else "") + f"「{shown}」"
    cond = task["condition"]
    if cond.startswith("bg_"):
        head = f"背景資料：{task['background']}\n\n" + head
        cond = cond[3:]
    if cond.startswith("seq:"):
        # 和人類問卷相同的流程：先看情境與迷因、答熟悉度（固定順序），再答題意
        fam_lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(FAMILIARITY))
        fam_letter = LETTERS[FAMILIARITY.index(task["prior_fam"])]
        lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(task["options"]))
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"{head}\n\n你看過這個說法嗎？\n{fam_lines}\n\n只回答一個字母。"},
                {"role": "assistant", "content": fam_letter},
                {"role": "user", "content": f"{it['問題'].strip()}\n{lines}\n\n不確定可以選「不知道」。只回答一個字母。"}]
    if cond == "text":
        body = (f"{head}\n\n{it['問題'].strip()}\n\n"
                "請直接寫出答案，不需要解釋。")
    elif cond == "fam":
        lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(task["options"]))
        body = f"「{shown}」\n\n你看過這個說法嗎？\n{lines}\n\n只回答一個字母。"
    else:
        lines = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(task["options"]))
        note = "不確定可以選「不知道」。" if cond == "dk" else "請選出最可能的一個。"
        body = f"{head}\n\n{it['問題'].strip()}\n{lines}\n\n{note}只回答一個字母。"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]


_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-H])(?![A-Za-z])")


def parse_letter(text, n_options):
    """從模型回覆取出第一個合法的選項字母；取不到回傳 ''。"""
    if not text:
        return ""
    for m in _LETTER_RE.finditer(text.strip()):
        letter = m.group(1)
        if LETTERS.index(letter) < n_options:
            return letter
    return ""


# ---------------------------------------------------------------- 模型後端

class SearchDetected(RuntimeError):
    """回應顯示模型用了搜尋或其他工具：這筆作答作廢，不重試。"""


def _check_model_id(model_id):
    """擋掉內建網路搜尋的型號（例如 OpenAI 名稱含 search 的型號）。"""
    if not model_id:
        raise ValueError("請填入模型代碼。")
    if "search" in model_id.lower():
        raise ValueError(f"{model_id} 是內建網路搜尋的型號，請改用一般型號。")


class Backend:
    """所有後端共同介面。label：寫進紀錄的名字；model_id：實際模型代碼。"""
    label = "base"
    model_id = ""
    min_interval = 0.0          # 兩次請求最少間隔（秒）

    def choose(self, messages, n_options):
        """回傳 dict(raw=原始輸出, probs={字母: 機率} 或 None, mass=字母機率總和 或 None)。"""
        raise NotImplementedError

    def generate(self, messages, max_tokens=40):
        raise NotImplementedError


class FakeBackend(Backend):
    """本機測試用：不連任何模型，依題號固定地挑一個選項。"""

    def __init__(self, label="fake", with_probs=True):
        self.label, self.model_id, self.with_probs = label, "fake-0", with_probs

    def choose(self, messages, n_options):
        h = sum(map(ord, messages[-1]["content"])) % n_options
        letter = LETTERS[h]
        if not self.with_probs:
            return dict(raw=f"{letter}", probs=None, mass=None)
        probs = {LETTERS[i]: (0.7 if i == h else 0.3 / (n_options - 1)) for i in range(n_options)}
        return dict(raw=letter, probs=probs, mass=0.95)

    def generate(self, messages, max_tokens=40):
        return "不知道"


class HFBackend(Backend):
    """Hugging Face 開源模型：直接讀「下一個字是哪個字母」的機率。"""

    def __init__(self, label, model_id, load_in_4bit=False, chat_template=None, trust_remote_code=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.label, self.model_id = label, model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
        if chat_template:
            self.tok.chat_template = chat_template
        kw = dict(device_map="auto", trust_remote_code=trust_remote_code)
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        # 每個字母可能的 token（有無前導空白都算）
        self.letter_ids = {}
        for L in LETTERS:
            ids = set()
            for s in (L, " " + L):
                enc = self.tok.encode(s, add_special_tokens=False)
                if len(enc) == 1:
                    ids.add(enc[0])
            self.letter_ids[L] = sorted(ids)
        missing = [L for L in LETTERS if not self.letter_ids[L]]
        if missing:
            raise ValueError(f"{model_id} 的 tokenizer 找不到單一 token 的選項字母：{missing}；"
                             "不能用下一個字的機率計分，需改選項標記或改用整段序列評分。")
        self.load_in_4bit = load_in_4bit

    def env_info(self):
        """可重現性紀錄：模型與 tokenizer 版本、套件版本、精度、選項字母的 token id、對話模板雜湊。"""
        import hashlib
        import transformers
        tmpl = self.tok.chat_template or ""
        return {"label": self.label, "model_id": self.model_id,
                "model_revision": getattr(self.model.config, "_commit_hash", None),
                "tokenizer_class": type(self.tok).__name__,
                "transformers": transformers.__version__, "torch": self.torch.__version__,
                "precision": "4-bit（bitsandbytes，fp16 計算）" if self.load_in_4bit else "fp16",
                "device": str(self.model.device), "letter_token_ids": self.letter_ids,
                "chat_template_sha1": hashlib.sha1(tmpl.encode()).hexdigest() if tmpl else None,
                "prompt_version": PROMPT_VERSION}

    def inspect(self, messages, n_options, top_k=10):
        """試跑用：回傳模型實際收到的提示結尾、下一個字的前 k 名，以及各選項字母的原始機率與正規化機率。"""
        ids = self._prompt_ids(messages)
        with self.torch.no_grad():
            logits = self.model(ids).logits[0, -1].float()
        p = self.torch.softmax(logits, dim=-1)
        top = self.torch.topk(p, top_k)
        raw = {L: float(p[self.letter_ids[L]].sum()) for L in LETTERS[:n_options]}
        mass = sum(raw.values())
        return {"prompt_tail": self.tok.decode(ids[0, -40:]),
                "last_token_ids": ids[0, -5:].tolist(),
                "top_next_tokens": [(self.tok.decode([int(i)]), int(i), round(float(v), 4)) for v, i in zip(top.values, top.indices)],
                "letter_raw_prob": {L: round(v, 5) for L, v in raw.items()}, "letter_mass": round(mass, 5),
                "letter_norm_prob": {L: round(v / mass, 4) for L, v in raw.items()} if mass else None}

    def _prompt_ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(self.model.device)

    def choose(self, messages, n_options):
        ids = self._prompt_ids(messages)
        with self.torch.no_grad():
            logits = self.model(ids).logits[0, -1].float()
        p = self.torch.softmax(logits, dim=-1)
        raw = {L: float(p[self.letter_ids[L]].sum()) for L in LETTERS[:n_options]}
        mass = sum(raw.values())
        probs = {L: v / mass for L, v in raw.items()} if mass > 0 else None
        top = self.tok.decode([int(p.argmax())])
        return dict(raw=top, probs=probs, mass=mass)

    def generate(self, messages, max_tokens=40):
        ids = self._prompt_ids(messages)
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=max_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


class OpenAIBackend(Backend):
    """ChatGPT（一般型）：溫度 0，只產生 1 個字，並讀前 20 個候選字的機率。"""
    min_interval = 0.2

    def __init__(self, model_id, api_key, label="chatgpt"):
        from openai import OpenAI
        _check_model_id(model_id)
        self.client = OpenAI(api_key=api_key)
        self.label, self.model_id = label, model_id

    def choose(self, messages, n_options):
        r = self.client.chat.completions.create(
            model=self.model_id, messages=messages, temperature=0,
            max_completion_tokens=1, logprobs=True, top_logprobs=20)
        ch = r.choices[0]
        self._guard(ch)
        raw = ch.message.content or ""
        probs, mass = None, None
        lp = getattr(ch, "logprobs", None)
        if lp and lp.content:
            acc = {L: 0.0 for L in LETTERS[:n_options]}
            for t in lp.content[0].top_logprobs:
                s = t.token.strip()
                if s in acc:
                    acc[s] += math.exp(t.logprob)
            mass = sum(acc.values())
            if mass > 0:
                probs = {L: v / mass for L, v in acc.items()}
        return dict(raw=raw, probs=probs, mass=mass)

    def generate(self, messages, max_tokens=40):
        r = self.client.chat.completions.create(
            model=self.model_id, messages=messages, temperature=0, max_completion_tokens=max_tokens)
        self._guard(r.choices[0])
        return (r.choices[0].message.content or "").strip()

    @staticmethod
    def _guard(ch):
        """請求沒有帶任何工具；若回應仍出現工具呼叫或網頁引用，視為搜尋過。"""
        if getattr(ch.message, "tool_calls", None) or getattr(ch.message, "annotations", None):
            raise SearchDetected("回應含工具呼叫或網頁引用")


class GeminiBackend(Backend):
    """Gemini：溫度 0，不讀機率。免費額度有每分鐘次數上限，min_interval 可調大。"""
    min_interval = 4.5

    def __init__(self, model_id, api_key, label="gemini", thinking_budget=0):
        from google import genai
        from google.genai import types
        _check_model_id(model_id)
        self.client, self.types = genai.Client(api_key=api_key), types
        self.label, self.model_id, self.thinking_budget = label, model_id, thinking_budget

    def _call(self, messages, max_tokens):
        sys_msg = "\n".join(m["content"] for m in messages if m["role"] == "system")
        # 多輪對話（seq 條件）要保留 assistant 那一輪；Gemini 的角色名稱是 model
        contents = [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
                    for m in messages if m["role"] != "system"]
        kw = dict(system_instruction=sys_msg, temperature=0, max_output_tokens=max_tokens)
        if self.thinking_budget is not None:
            kw["thinking_config"] = self.types.ThinkingConfig(thinking_budget=self.thinking_budget)
        r = self.client.models.generate_content(
            model=self.model_id, contents=contents, config=self.types.GenerateContentConfig(**kw))
        for cand in (r.candidates or []):       # 沒開 Google 搜尋工具時不應有 grounding 資料
            gm = getattr(cand, "grounding_metadata", None)
            if gm and (getattr(gm, "web_search_queries", None) or getattr(gm, "grounding_chunks", None)):
                raise SearchDetected("回應含 Google 搜尋 grounding")
        return (r.text or "").strip()

    def choose(self, messages, n_options):
        return dict(raw=self._call(messages, 16), probs=None, mass=None)

    def generate(self, messages, max_tokens=40):
        return self._call(messages, max_tokens + 20)


class ClaudeBackend(Backend):
    """Claude：溫度 0，不提供機率。"""
    min_interval = 0.5

    def __init__(self, model_id, api_key, label="claude"):
        import anthropic
        _check_model_id(model_id)
        self.client = anthropic.Anthropic(api_key=api_key)
        self.label, self.model_id = label, model_id

    def _call(self, messages, max_tokens):
        sys_msg = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        r = self.client.messages.create(model=self.model_id, system=sys_msg, messages=msgs,
                                        max_tokens=max_tokens, temperature=0)
        if any(getattr(b, "type", "") not in ("text", "thinking") for b in r.content):
            raise SearchDetected("回應含工具或搜尋區塊")
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()

    def choose(self, messages, n_options):
        return dict(raw=self._call(messages, 5), probs=None, mass=None)

    def generate(self, messages, max_tokens=40):
        return self._call(messages, max_tokens + 20)


# ---------------------------------------------------------------- 執行

def done_keys(out_path, label):
    """已經成功寫進紀錄的工作（用來斷點續跑）。"""
    if not os.path.exists(out_path):
        return set()
    with open(out_path, encoding="utf-8-sig") as f:
        return {f"{r['item_id']}|{r['condition']}|{r['rotation']}|{r['repeat']}"
                for r in csv.DictReader(f) if r["model_label"] == label and not r["error"]}


def run(backend, tasks, out_path, max_retries=5, progress=True):
    """依序施測並逐筆附加到 CSV。已完成的工作會跳過；失敗的工作記錯誤，下次重跑會再試。"""
    new_file = not os.path.exists(out_path)
    skip = done_keys(out_path, backend.label)
    todo = [t for t in tasks if t["key"] not in skip]
    if progress:
        print(f"[{backend.label}] 共 {len(tasks)} 筆，已完成 {len(tasks) - len(todo)}，這次要跑 {len(todo)}")
    last = 0.0
    with open(out_path, "a", encoding="utf-8-sig" if new_file else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        if new_file:
            w.writeheader()
        for i, t in enumerate(todo, 1):
            msgs = make_messages(t)
            n = len(t["options"])
            res, err = None, ""
            for attempt in range(max_retries):
                wait = backend.min_interval - (time.time() - last)
                if wait > 0:
                    time.sleep(wait)
                last = time.time()
                try:
                    if t["condition"] == "text":
                        res = dict(raw=backend.generate(msgs), probs=None, mass=None)
                    else:
                        res = backend.choose(msgs, n)
                    err = ""
                    break
                except SearchDetected as e:                  # 用了搜尋：作廢、不重試
                    err = f"SearchDetected: {e}"
                    break
                except Exception as e:                       # 網路錯誤、次數上限等：等一下再試
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    time.sleep(min(60, 2 ** attempt * 3))
            row = dict(model_label=backend.label, model_id=backend.model_id, condition=t["condition"],
                       item_id=t["item"]["item_id"], rotation=t["rotation"], repeat=t["repeat"],
                       option_order=json.dumps(t["options"], ensure_ascii=False),
                       prompt_version=PROMPT_VERSION, error=err,
                       timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            if res is not None:
                row["raw_output"] = res["raw"]
                if t["condition"] == "text":
                    row["chosen_option"] = res["raw"]
                else:
                    if res["probs"]:
                        letter = max(res["probs"], key=res["probs"].get)
                        row["probs"] = json.dumps({t["options"][LETTERS.index(L)]: round(p, 6)
                                                   for L, p in res["probs"].items()}, ensure_ascii=False)
                    else:
                        letter = parse_letter(res["raw"], n)
                    row["chosen_letter"] = letter
                    row["chosen_option"] = t["options"][LETTERS.index(letter)] if letter else ""
                    row["letter_mass"] = "" if res["mass"] is None else round(res["mass"], 4)
            w.writerow(row)
            f.flush()
            if progress and (i % 25 == 0 or i == len(todo)):
                print(f"[{backend.label}] {i}/{len(todo)}")
    return out_path


def summary(out_path):
    """快速檢查：每個模型、每個條件的筆數、錯誤數、無法計分數、平均字母機率總和。"""
    with open(out_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    stats = {}
    for r in rows:
        s = stats.setdefault((r["model_label"], r["condition"]), dict(n=0, err=0, unparsed=0, mass=[]))
        s["n"] += 1
        s["err"] += bool(r["error"])
        s["unparsed"] += (not r["error"] and r["condition"] != "text" and not r["chosen_option"])
        if r["letter_mass"]:
            s["mass"].append(float(r["letter_mass"]))
    for (m, c), s in sorted(stats.items()):
        mass = f"{sum(s['mass']) / len(s['mass']):.2f}" if s["mass"] else "-"
        print(f"{m:12s} {c:7s} 筆數 {s['n']:4d}  錯誤 {s['err']:3d}  無法計分 {s['unparsed']:3d}  字母機率總和 {mass}")
    return stats
