"""計分與人機比較。

輸入（都是本機檔案，請勿上傳到 GitHub）：
  --responses  model_responses.csv（meme_eval.run 的輸出）
  --key        含「正確答案」的題目表（試算表「題目」分頁下載成 CSV）
  --answers    試算表「作答」分頁下載成 CSV
  --people     試算表「參與者」分頁下載成 CSV
  --exclude    要排除的參與者 ID（例如先導測試），逗號分隔
  --mechanisms （選用）機制標註 CSV：item_id, 次要機制（、分隔）［, 標註者2_主要技巧, 標註者2_次要機制］
  --sources    （選用）迷因源頭標註 CSV：item_id, 源頭［, 源頭大類］（其他欄位會被忽略）
  --recode     （選用）填空題人工判定規則 CSV：item_id, pattern（正規表示式）, 判定（正確／錯誤／不知道）, 理由
               依檔案順序比對，第一條符合的規則決定結果；都不符合才用正確答案比對。
               這個檔案含答案線索，請和其他資料一起放在雲端硬碟，不要上傳 GitHub。
輸出到 --out 資料夾：
  per_item.csv          每題一列：人類與各模型的指標
  by_model_type.csv     各模型 × 題型的平均
  calibration.csv       熟悉度自評各級的答對率（人類與模型）
  familiarity.csv       熟悉度自評 × 正確率交叉：自評懂／不懂各自的答對率、過度自信率、跨題相關
  error_cases.csv       人機落差排序（全部題目，最前面的是落差最大者），附空白欄位供質性錯誤分析
  by_model_source.csv   （有 --sources 時）各模型 × 迷因源頭的平均
  by_model_source_group.csv （源頭檔有「源頭大類」欄時）各模型 × 源頭大類的平均
  by_model_mechanism.csv（有 --mechanisms 時）各模型 × 機制（主要＋次要，一題可屬多組）
  mechanism_agreement.csv（機制檔有第二位標註者時）主要技巧一致率、kappa、次要機制 Jaccard
  by_model_time.csv     （源頭檔有「開始流行」欄時）各模型 × 時間類別（A 較可能在訓練資料中／B 晚於模型／C 不確定）
  yugan.csv             迷因語感三面向摘要（社群慣例共識、理解狀態覺知、陌生形式推導），人類與各模型一列
  yugan_by_group.csv    同上，依機制、題目、源頭、形式透明度、文化知識依賴、可推導度分組，附「模型−人類」的差
  inferability.csv      逐題人類可推導度（原始、收縮後、90% 區間）與各模型選社群參照的機率
  inferability_corr.csv 模型表現與人類可推導度的 Spearman 相關（後驗直接抽樣區間；先驗強度敏感度；描述用）
  inferability_prior.csv 各類題目的 Beta 先驗：邊際概似估計、動差法交叉檢查、是否碰到邊界或用備援
  seq_by_familiarity.csv（敏感度分析）依熟悉度分層：人類實際作答 vs 模型 seq 條件的自評加權條件回答分布
  background.csv        （有跑背景知識條件時）同題有無背景的答對率、不知道比例與最常選答案
  agreement.csv         依人類共識程度（共識／有爭議／反轉）分組，各模型對設定答案與對人類多數的符合率
  plots/*.png           兩張圖
"""
import argparse
import json
import math
import os
import re

import pandas as pd

DK = "不知道"

# 時間類別：比較迷因「開始流行」時間與各模型的公開時間。
# 開源模型多半沒有公布訓練資料截止日，所以用保守的規則：
#   A 較可能在訓練資料中：流行起點不晚於 A_BEFORE（Llama 系基底模型公布的截止日 2023-12 再往前留半年）
#   B 晚於模型：流行起點不早於該模型公開的月份
#   C 不確定：介於兩者之間，或流行起點查不到
# 只有年份時，視為該年 1 月到 12 月都有可能，三類都用最保守的一端判定。
A_BEFORE = (2023, 6)
MODEL_RELEASE = {            # 模型標籤 → 公開月份（Hugging Face／官方公告）
    "qwen2.5-3b": (2024, 9), "qwen2.5-7b": (2024, 9),
    "breeze2-3b": (2025, 1), "breeze-7b": (2024, 3),
    "taide-8b": (2025, 2),
}


def _ym_range(text):
    """'2024-06' → ((2024,6),(2024,6))；'2024' → ((2024,1),(2024,12))；空白 → None。"""
    text = (text or "").strip()
    m = re.match(r"^(\d{4})(?:-(\d{1,2}))?$", text)
    if not m:
        return None
    y = int(m.group(1))
    return ((y, int(m.group(2))),) * 2 if m.group(2) else ((y, 1), (y, 12))


def time_class(start, model):
    """依迷因流行起點與模型公開月份回傳 A／B／C；不認得的模型回傳空字串。"""
    if model not in MODEL_RELEASE:
        return ""
    rng = _ym_range(start)
    if rng is None:
        return "C"
    earliest, latest = rng
    if latest <= A_BEFORE:
        return "A"
    if earliest >= MODEL_RELEASE[model]:
        return "B"
    return "C"
FAM = ["沒看過", "看過但不懂", "看過也懂", "自己會用"]
_PUNCT = re.compile(r"[\s　，。、！？；：「」『』（）,.!?;:'\"()\-—～~…]")


def norm(s):
    return _PUNCT.sub("", str(s if s is not None else "")).lower()


def same_answer(given, key):
    """與問卷後端相同的比對規則：去掉空白與標點；正確答案可用 | 列出多個。"""
    g = norm(given)
    return any(norm(k) == g for k in str(key).split("|") if k.strip())


def load_recode(path):
    if not path:
        return {}
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig").fillna("")
    rules = {}
    for _, r in df.iterrows():
        rules.setdefault(r["item_id"].strip(), []).append((re.compile(r["pattern"]), r["判定"].strip()))
    return rules


def judge(item_id, answer, key_answer, rules, is_text):
    """回傳 (是否正確 0/1, 是否為「不知道」)。人類與模型共用同一套判定。"""
    ans = str(answer if answer is not None else "")
    for pat, verdict in rules.get(item_id, []):
        if pat.search(ans):
            return (1 if verdict == "正確" else 0), verdict == "不知道"
    if norm(ans).startswith(norm(DK)):
        return 0, True
    return (1 if same_answer(ans, key_answer) else 0), False


def jsd(p, q):
    """Jensen–Shannon 距離（以 2 為底，0＝完全相同，1＝完全不同）。"""
    keys = set(p) | set(q)
    m = {k: (p.get(k, 0) + q.get(k, 0)) / 2 for k in keys}

    def kl(a):
        return sum(a.get(k, 0) * math.log2(a.get(k, 0) / m[k]) for k in keys if a.get(k, 0) > 0)
    return math.sqrt(max(0.0, (kl(p) + kl(q)) / 2))


# ---------------------------------------------------------------- 人類

def human_tables(answers, people, key, exclude=(), rules=None):
    a = answers.copy()
    a = a[~a["參與者ID"].isin(exclude)]
    a = a[a["item_id"].isin(key.index)]
    a = a.drop_duplicates(["參與者ID", "item_id"], keep="first")      # 同一人同一題只取最早一筆
    done = set(people.loc[people["完成"].astype(str).str.strip() == "是", "參與者ID"])
    att = key.index[key["注意力檢查"].astype(str).str.upper().eq("Y")]
    failed = set(a[a["item_id"].isin(att) & (a["是否正確"].astype(str) != "1")]["參與者ID"])
    a["完成且通過"] = a["參與者ID"].isin(done - failed)
    # 依目前的正確答案與人工規則重新判定（試算表裡的「是否正確」是作答當下的判定，答案表後來改過）
    j = a.apply(lambda r: judge(r["item_id"], r["回答"], key.at[r["item_id"], "正確答案"], rules or {},
                                key.at[r["item_id"], "題型"] == "text"), axis=1)
    a["correct"] = [c for c, _ in j]
    a["is_dk"] = [d for _, d in j]
    a["fam_level"] = a["熟悉度"].map({f: i for i, f in enumerate(FAM)})
    # 選擇題的答案若不在目前的選項裡（選項改版前作答），排除
    def stale(r):
        if key.at[r["item_id"], "題型"] != "mc":
            return False
        opts = [norm(o) for o in str(key.at[r["item_id"], "選項"]).split("|")]
        return norm(r["回答"]) not in opts
    a["stale"] = a.apply(stale, axis=1)
    if a["stale"].any():
        print("排除選項改版前的作答：", a.loc[a["stale"], "item_id"].value_counts().to_dict())
    return a[~a["stale"]]


CONTESTED = 0.85   # 有作答者中選設定答案的比例低於此值 →「有爭議」（描述用門檻，可調）

# 可推導度（陌生形式推導的條件成功率 S，由人類資料導出）：
#   只描述題目，不當成語言學分類。估計值用 beta-binomial 往同類題目（迷因／文字遊戲）的平均收縮，附 90% 區間。
#   HIGH_INFER 只用來把題目粗分成高／低可推導度，結論以連續值與區間為準。
HIGH_INFER, MIN_UNK_ANS = 0.8, 2


def human_item_stats(a, key):
    """逐題：含未完成者（依既定規則）。"""
    out = {}
    for iid, g in a.groupby("item_id"):
        opts = [o for o in str(key.at[iid, "選項"]).split("|") if o.strip()] if key.at[iid, "題型"] == "mc" else []
        dist = {}
        if opts:
            for o in opts:
                dist[o] = float((g["回答"].map(norm) == norm(o)).mean())
        # 人類主流解讀：只看有作答（非「不知道」）的人
        sub = {o: v for o, v in dist.items() if norm(o) != norm(DK)}
        tot = sum(sub.values())
        sub = {o: v / tot for o, v in sub.items()} if tot else {}
        major = max(sub, key=sub.get) if sub else ""
        keyans = key.at[iid, "正確答案"]
        key_share = sum(v for o, v in sub.items() if same_answer(o, keyans)) if sub else float("nan")
        if not sub:
            agree = ""
        elif not same_answer(major, keyans):
            agree = "反轉"            # 多數人選的不是設定答案
        elif key_share < CONTESTED:
            agree = "有爭議"          # 設定答案仍是多數，但有穩定的少數另解
        else:
            agree = "共識"
        # 語感的社群參照：只用「自評懂」（看過也懂、自己會用）且有作答的人，取多數解讀
        ref, ref_share, R, R_n, unk_dk = major, float("nan"), float("nan"), 0, float("nan")
        unk_n, R_x = 0, 0
        if opts:
            kn = g[(g["fam_level"] >= 2) & ~g["is_dk"]]
            if len(kn):
                vc = kn["回答"].map(norm).value_counts()
                ref = next(o for o in opts if norm(o) == vc.index[0])
                ref_share = float(vc.iloc[0] / len(kn))
            unk = g[g["fam_level"] <= 1]
            unk_ans = unk[~unk["is_dk"]]
            R_n = len(unk_ans)
            unk_n = len(unk)
            R_x = int((unk_ans["回答"].map(norm) == norm(ref)).sum())
            if R_n:
                R = R_x / R_n
            if unk_n:
                unk_dk = float(unk["is_dk"].mean())
        K = float((g["fam_level"] >= 2).mean()) if g["fam_level"].notna().any() else float("nan")
        out[iid] = dict(
            human_ref=ref, human_ref_share=ref_share, human_K=K, human_unk_dk=unk_dk,
            # 陌生形式推導（自評不懂＝沒看過＋看過但不懂）：嘗試率 T、條件成功率 S、整體成功率 J＝T×S
            human_unk_n=unk_n, human_T=(1 - unk_dk) if unk_n else float("nan"),
            human_R=R, human_R_n=R_n, human_R_x=R_x,
            human_J=(R_x / unk_n) if unk_n else float("nan"),
            human_n=len(g),
            human_acc=g["correct"].mean(),
            human_dk=float(g["is_dk"].mean()),
            human_majority=ref,                       # 社群參照（自評懂者的多數；沒有懂的人時才用全部作答者）
            human_majority_all=major,
            human_major_share=sub.get(major, float("nan")) if sub else float("nan"),
            human_key_share=key_share,
            human_agreement=agree,
            human_dist=dist,
            human_fam_mean=g["fam_level"].mean(),
            human_know=float((g["fam_level"] >= 2).mean()) if g["fam_level"].notna().any() else float("nan"),
            human_answers=g["回答"].map(lambda x: str(x).strip()).value_counts().head(5).to_dict(),
        )
    return out


# ---------------------------------------------------------------- 模型

def option_dist(rows):
    """把同一題、同一條件的多次輪轉合成一個選項分布（有機率用機率平均，沒有就用次數）。"""
    acc, n = {}, 0
    for _, r in rows.iterrows():
        if r.get("probs"):
            for o, p in json.loads(r["probs"]).items():
                acc[o] = acc.get(o, 0) + p
            n += 1
        elif r.get("chosen_option"):
            acc[r["chosen_option"]] = acc.get(r["chosen_option"], 0) + 1
            n += 1
    return {o: v / n for o, v in acc.items()} if n else {}


def model_item_stats(resp, key, rules=None):
    out = {}
    resp = resp[(resp["error"].fillna("") == "")].fillna({"probs": "", "chosen_option": ""})
    for (model, iid), g in resp.groupby(["model_label", "item_id"]):
        if iid not in key.index:
            continue
        ans = key.at[iid, "正確答案"]
        s = {}
        if key.at[iid, "題型"] == "text":
            t = g[g["condition"] == "text"]
            s["acc_text"] = float(t["chosen_option"].map(lambda x: judge(iid, x, ans, rules or {}, True)[0]).mean()) if len(t) else float("nan")
            s["acc_dk"] = s["acc_text"]
            s["text_answer"] = t["chosen_option"].iloc[0] if len(t) else ""
        else:
            for cond in ("dk", "forced", "bg_dk", "bg_forced"):
                d = option_dist(g[g["condition"] == cond])
                s[f"acc_{cond}"] = d.get(ans, 0.0) if d else float("nan")
                s[f"dist_{cond}"] = d
                s[f"modal_{cond}"] = max(d, key=d.get) if d else ""
            s["dk_rate"] = s["dist_dk"].get(DK, 0.0) if s["dist_dk"] else float("nan")
            f = g[g["condition"] == "forced"]
            s["order_consistency"] = float((f["chosen_option"] == s["modal_forced"]).mean()) if len(f) else float("nan")
        if key.at[iid, "題型"] != "text":
            # seq：先自評熟悉度、再答題意；每個熟悉度等級一個選項分布
            s["dist_seq"] = {f: option_dist(g[g["condition"] == f"seq:{f}"]) for f in FAM}
        fam = option_dist(g[g["condition"] == "fam"])
        s["dist_fam"] = fam
        s["fam_mean"] = sum(FAM.index(k) * v for k, v in fam.items() if k in FAM) if fam else float("nan")
        s["fam_modal"] = max(fam, key=fam.get) if fam else ""
        s["fam_know"] = (fam.get("看過也懂", 0) + fam.get("自己會用", 0)) if fam else float("nan")
        tot = sum(fam.get(f, 0) for f in FAM) if fam else 0
        s["fam_unk"] = (fam.get("沒看過", 0) + fam.get("看過但不懂", 0)) / tot if tot else float("nan")
        out[(model, iid)] = s
    return out


def _wordplay(iid):
    return "文字遊戲" if str(iid).startswith("W") else "迷因"


def _fit_beta_binomial(x, n):
    """Beta-binomial 邊際概似估計先驗 (α, β)：每題的分母都納入。回傳 (α, β, 是否碰到邊界)。"""
    import numpy as np
    from scipy.optimize import minimize
    from scipy.stats import betabinom
    x, n = np.asarray(x, float), np.asarray(n, float)
    lo, hi = np.log(0.5), np.log(1000.0)          # 先驗強度 α+β 的搜尋範圍（數值穩定用）

    def nll(th):
        mu = 1 / (1 + np.exp(-th[0]))
        k = np.exp(np.clip(th[1], lo, hi))
        return -betabinom.logpmf(x, n, mu * k, (1 - mu) * k).sum()
    m0 = min(max(x.sum() / n.sum(), 0.02), 0.98)
    res = minimize(nll, [np.log(m0 / (1 - m0)), np.log(10.0)], method="Nelder-Mead")
    mu = 1 / (1 + np.exp(-res.x[0]))
    k = float(np.exp(np.clip(res.x[1], lo, hi)))
    hit = bool(res.x[1] <= lo + 1e-3 or res.x[1] >= hi - 1e-3) or not res.success
    return mu * k, (1 - mu) * k, hit


def _moment_strength(p):
    m, v = p.mean(), p.var(ddof=1) if len(p) > 1 else 0.0
    return (m * (1 - m) / v - 1) if (v and v > 0 and m * (1 - m) / v > 1) else float("nan")


def add_inferability(per_item):
    """人類可推導度 S（陌生形式推導的條件成功率）的收縮估計。

    同類題目（迷因／文字遊戲）各自以 beta-binomial 邊際概似估計 Beta 先驗（主要方法），
    動差法只當交叉檢查；後驗 Beta(α+x, β+n−x) 的平均與 90% 後驗可信區間。
    另存先驗強度 2／10／20／50（平均不變）時的收縮值，作敏感度分析。
    不懂而作答 1 人：只描述；2–4 人：納入但標「高度不確定」；5 人以上：一般。
    """
    from scipy.stats import beta as _beta
    pi = per_item.copy()
    for c in ("human_S_shrunk", "human_S_lo", "human_S_hi", "post_a", "post_b",
              "S_k2", "S_k10", "S_k20", "S_k50"):
        pi[c] = float("nan")
    pi["可推導度"] = ""
    pi["可推導度可靠度"] = ""
    priors = []
    for grp, g in pi.groupby("題目"):
        ok = g[(g["human_R_n"].fillna(0) >= MIN_UNK_ANS)]
        if not len(ok):
            continue
        x, n = ok["human_R_x"].astype(float), ok["human_R_n"].astype(float)
        fallback = False
        try:
            a0, b0, hit = _fit_beta_binomial(x, n)
        except Exception:
            m = x.sum() / n.sum()
            a0, b0, hit, fallback = m * 10, (1 - m) * 10, True, True
        mom = _moment_strength(x / n)
        priors.append({"題目": grp, "題數": len(ok), "先驗平均": a0 / (a0 + b0), "先驗強度（邊際概似）": a0 + b0,
                       "先驗強度（動差法，交叉檢查）": mom, "碰到搜尋邊界": hit, "使用備援先驗": fallback})
        mprior = a0 / (a0 + b0)
        for i, r in ok.iterrows():
            xi, ni = r["human_R_x"], r["human_R_n"]
            a1, b1 = a0 + xi, b0 + ni - xi
            pi.at[i, "post_a"], pi.at[i, "post_b"] = a1, b1
            pi.at[i, "human_S_shrunk"] = a1 / (a1 + b1)
            pi.at[i, "human_S_lo"], pi.at[i, "human_S_hi"] = _beta.ppf([0.05, 0.95], a1, b1)
            for k in (2, 10, 20, 50):
                pi.at[i, f"S_k{k}"] = (mprior * k + xi) / (k + ni)
            pi.at[i, "可推導度"] = "高" if a1 / (a1 + b1) >= HIGH_INFER else "低"
            pi.at[i, "可推導度可靠度"] = "高度不確定（2–4 人）" if ni < 5 else "一般（≥5 人）"
    one = (pi["human_R_n"].fillna(0) == 1) & (pi["題型"] == "mc")
    pi.loc[one, "可推導度可靠度"] = "只描述（1 人）"
    pi.loc[(pi["可推導度"] == "") & (pi["題型"] == "mc"), "可推導度"] = "無法估計"
    pi.attrs["priors"] = pd.DataFrame(priors)
    return pi


def _human_rows(a, ids, hstats):
    h = a[a["item_id"].isin(ids) & a["fam_level"].notna()].copy()
    h["agree"] = h["回答"].map(norm) == h["item_id"].map(lambda i: norm(hstats[i]["human_majority"]))
    h["unk"] = h["fam_level"] <= 1
    return h


def _human_metrics(h, pi):
    """人類三面向。micro＝把作答合併計算；macro＝逐題比例再平均（只用有分母的題目）。"""
    unk, kn = h[h["unk"]], h[~h["unk"]]
    r = {"題數": pi["item_id"].nunique(),
         "共識：選社群參照（macro）": pi["human_ref_share"].mean(),
         "覺知計算方式": "同一人先自評再作答（micro）",
         "覺知：自評不懂棄答率": unk["is_dk"].mean() if len(unk) else float("nan"),
         "覺知：自評理解棄答率": kn["is_dk"].mean() if len(kn) else float("nan"),
         "覺知：過度自信（micro）": ((~h["is_dk"]) & (~h["agree"])).mean() if len(h) else float("nan"),
         "推導：嘗試率 T（micro）": (1 - unk["is_dk"].mean()) if len(unk) else float("nan"),
         "推導：條件成功率 S（micro）": unk.loc[~unk["is_dk"], "agree"].mean() if (~unk["is_dk"]).any() else float("nan"),
         "推導：整體成功率 J（micro）": (unk["agree"] & ~unk["is_dk"]).mean() if len(unk) else float("nan"),
         "推導：整體成功率 J（macro）": pi.loc[pi["human_unk_n"].fillna(0) > 0, "human_J"].mean(),
         "自評不懂的作答數": len(unk), "自評懂的比例": pi["human_K"].mean()}
    r["覺知：棄答差"] = r["覺知：自評不懂棄答率"] - r["覺知：自評理解棄答率"]
    return r


T_MIN = 0.1   # 加權嘗試率低於此值時，條件成功率 S 不解讀（分母太小）


def _weighted(w, dk, ref):
    import numpy as np
    w, dk, ref = np.asarray(w, float), np.asarray(dk, float), np.asarray(ref, float)
    ws, ks = w.sum(), (1 - w).sum()
    dk_u = (w * dk).sum() / ws if ws else float("nan")
    dk_k = ((1 - w) * dk).sum() / ks if ks else float("nan")
    j = (w * ref).sum() / ws if ws else float("nan")
    return dk_u, dk_k, j


def _model_metrics(m, pi):
    """模型三面向（兩次獨立提問的組合）：fam 條件自評「不懂」的機率 w 當權重，對照 dk 條件的作答。

    這是「自評不懂加權棄答率」等加權指標，不是觀察到的聯合條件機率。
    附權重診斷（總權重 W、有效題數 ESS、最大單題占比）與逐題移除的敏感度範圍。
    """
    import numpy as np
    col = lambda c: pi.get(f"{m}_{c}", pd.Series(index=pi.index, dtype=float)).astype(float)
    w, dk, ref = col("fam_unk"), col("dk_rate"), col("ref_dk").fillna(0)
    ok = (w.notna() & dk.notna()).to_numpy()
    W, D, F = w.to_numpy()[ok], dk.to_numpy()[ok], ref.to_numpy()[ok]
    dk_u, dk_k, j = _weighted(W, D, F) if ok.any() else (float("nan"),) * 3
    t = 1 - dk_u if dk_u == dk_u else float("nan")
    ess = (W.sum() ** 2 / (W ** 2).sum()) if ok.any() and (W ** 2).sum() else float("nan")
    loo_gap, loo_j = [], []
    for k in range(len(W)):
        keep = np.arange(len(W)) != k
        if keep.sum():
            a, b, c = _weighted(W[keep], D[keep], F[keep])
            loo_gap.append(a - b)
            loo_j.append(c)
    r = {"題數": pi["item_id"].nunique(),
         "共識：選社群參照（macro）": col("acc_majority").mean(),
         "共識：最常選＝社群參照": col("majority_match").mean(),
         "共識：與人類分布距離 JSD": col("jsd").mean(),
         "覺知計算方式": "獨立提問，以自評不懂機率加權",
         "覺知：自評不懂棄答率": dk_u,
         "覺知：自評理解棄答率": dk_k,
         "覺知：過度自信（micro）": col("overconf").mean(),
         "覺知：自評懂與選不知道的等級相關": col("fam_know").corr(dk, method="spearman") if ok.sum() > 2 else float("nan"),
         "推導：嘗試率 T（micro）": t,
         "推導：條件成功率 S（micro）": (j / t) if t == t and t >= T_MIN else float("nan"),
         "推導：整體成功率 J（micro）": j,
         "權重：總權重 W": float(W.sum()) if ok.any() else float("nan"),
         "權重：有效題數 ESS": ess,
         "權重：最大單題占比": float(W.max() / W.sum()) if ok.any() and W.sum() else float("nan"),
         "權重：穩定度": ("" if ess != ess else "高度集中（ESS<5）" if ess < 5 else "低穩定（ESS 5–10）" if ess < 10 else "一般"),
         "敏感度：棄答差（逐題移除）最小": min(loo_gap) if loo_gap else float("nan"),
         "敏感度：棄答差（逐題移除）最大": max(loo_gap) if loo_gap else float("nan"),
         "敏感度：J（逐題移除）最小": min(loo_j) if loo_j else float("nan"),
         "敏感度：J（逐題移除）最大": max(loo_j) if loo_j else float("nan"),
         "自評懂的比例": col("fam_know").mean()}
    if t == t and t < T_MIN:
        r["推導：備註"] = f"加權嘗試率低於 {T_MIN}，S 不解讀"
    r["覺知：棄答差"] = dk_u - dk_k if dk_u == dk_u and dk_k == dk_k else float("nan")
    return r


def yugan_summary(a, per_item, models, hstats, starts, fam_tab):
    """yugan.csv：每個作答者一列的語感三面向摘要。

    模型另附兩個推導的對照：
      公開後才流行的題目（時間 B 類）上的 T、S、J——較客觀的對照；但不等於模型確定沒接觸過（可能看過前身或原作）。
      seq（敏感度分析）：被指定為「沒看過」時的 T、S、J——量的是指定熟悉度下的行為，不是自我覺知。
    """
    pi = per_item[(per_item["題型"] == "mc") & per_item["human_ref"].fillna("").ne("")]
    rows = []
    if a is not None:
        r = {"作答者": "human"}
        r.update(_human_metrics(_human_rows(a, pi["item_id"], hstats), pi))
        r["人類：自評懂與選不知道的等級相關"] = pi["human_K"].corr(pi["human_dk"], method="spearman")
        rows.append(r)
    for m in models:
        r = {"作答者": m}
        r.update(_model_metrics(m, pi))
        if starts:
            b = pi[pi["item_id"].map(lambda i: time_class(starts.get(i, ""), m)) == "B"]
            if len(b) and f"{m}_dk_rate" in b:
                t = 1 - b[f"{m}_dk_rate"].mean()
                j = b[f"{m}_ref_dk"].mean()
                r.update({"推導（公開後才流行的題目）：題數": len(b), "推導（公開後才流行的題目）：T": t,
                          "推導（公開後才流行的題目）：S": j / t if t else float("nan"), "推導（公開後才流行的題目）：J": j})
        if len(fam_tab):
            x = fam_tab[(fam_tab["作答者"] == m) & (fam_tab["題目"] == "全部") & (fam_tab["熟悉度"] == "沒看過")]
            if len(x):
                dk, ag = float(x["選不知道"].iloc[0]), float(x["作答者與參照一致"].iloc[0])
                r.update({"推導（seq 指定沒看過）：T": 1 - dk, "推導（seq 指定沒看過）：S": ag,
                          "推導（seq 指定沒看過）：J": (1 - dk) * ag})
        rows.append(r)
    return pd.DataFrame(rows)


def yugan_by_group(a, per_item, models, hstats, key, mech):
    """yugan_by_group.csv：依各種分組（機制、題目、源頭、形式透明度、文化知識依賴、可推導度），
    每組列出人類與各模型的三面向，模型另附「模型−人類」的差。一題可屬多個機制組，各組不能相加。"""
    pi = per_item[(per_item["題型"] == "mc") & per_item["human_ref"].fillna("").ne("")].copy()
    prim_map = dict(zip(pi["item_id"], pi["主要技巧"]))     # per_item 的主要技巧已套用最終標註

    def mech_labels(iid):
        prim = prim_map.get(iid, "")
        out = set(prim.split("／")) if prim == "語用／典故" else {prim}
        v = mech.get(iid, {})
        sec = v["final_sec"] if v.get("final_sec") is not None else v.get("次要", [])
        out |= {"斷句／字序重組" if x == "斷句／重新分析" else x for x in sec}
        return sorted(x for x in out if x)
    groupings = {"題目": pi.assign(_g=pi["題目"]),
                 "主要技巧": pi.assign(_g=pi["主要技巧"]),
                 "可推導度": pi.assign(_g=pi["可推導度"])}
    if mech:
        groupings["機制（主要＋次要）"] = pi.assign(_g=pi["item_id"].map(mech_labels)).explode("_g")
        for col in ("形式透明度", "文化知識依賴"):
            groupings[col] = pi.assign(_g=pi[col])
    if pi["源頭大類"].fillna("").ne("").any():
        groupings["源頭大類"] = pi.assign(_g=pi["源頭大類"])
    rows = []
    for gname, df in groupings.items():
        for gval, g in df[df["_g"].fillna("").ne("")].groupby("_g"):
            base = {"分組方式": gname, "組別": gval, "題目清單": "、".join(sorted(g["item_id"].unique()))}
            hm = _human_metrics(_human_rows(a, g["item_id"], hstats), g) if a is not None else {}
            if hm:
                rows.append({**base, "作答者": "human", **hm})
            for m in models:
                mm = _model_metrics(m, g)
                num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == v
                diff = {f"差：{k}": mm[k] - hm[k] for k in mm if k in hm and k != "題數" and num(mm[k]) and num(hm[k])}
                rows.append({**base, "作答者": m, **mm, **diff})
    return pd.DataFrame(rows)


def inferability_tables(per_item, models, draws=10000, seed=0):
    """inferability.csv：逐題人類可推導度（原始、收縮、90% 後驗可信區間、先驗強度敏感度）與各模型選社群參照的機率。
    inferability_corr.csv：模型表現與人類可推導度的 Spearman 相關。區間＝從每題後驗 Beta(α+x, β+n−x)
    直接抽樣後計算 ρ 的 5–95 百分位；只反映人類可推導度的估計不確定性（不含先驗超參數、模型、題庫抽樣）。"""
    import numpy as np
    pi = per_item[(per_item["題型"] == "mc") & per_item["human_S_shrunk"].notna()].copy()
    cols = ["item_id", "標籤", "題目", "主要技巧", "human_R_n", "human_R_x", "human_R", "human_S_shrunk", "human_S_lo",
            "human_S_hi", "S_k2", "S_k10", "S_k20", "S_k50", "可推導度", "可推導度可靠度", "human_K", "形式透明度", "文化知識依賴"]
    cols += [c for m in models for c in (f"{m}_acc_majority", f"{m}_ref_dk") if c in pi]
    items = pi[[c for c in cols if c in pi]].sort_values("human_S_shrunk")
    rows = []
    if len(pi) >= 5:
        rng = np.random.default_rng(seed)
        sims = rng.beta(pi["post_a"].to_numpy(), pi["post_b"].to_numpy(), size=(draws, len(pi)))
        for m in models:
            for metric, label in ((f"{m}_acc_majority", "拿掉不知道時選社群參照"), (f"{m}_ref_dk", "保留不知道時選社群參照")):
                if metric not in pi:
                    continue
                y = pi[metric].astype(float)
                ok = y.notna().to_numpy()
                if ok.sum() < 5 or y[ok].nunique() < 2:
                    continue
                yr = pd.Series(y[ok].to_numpy()).rank().to_numpy()
                sr = np.argsort(np.argsort(sims[:, ok], axis=1), axis=1).astype(float)
                rhos = [np.corrcoef(s, yr)[0, 1] for s in sr]
                r = {"模型": m, "模型指標": label, "題數": int(ok.sum()),
                     "Spearman（後驗平均）": pi.loc[ok, "human_S_shrunk"].corr(y[ok], method="spearman"),
                     "Spearman 90% 區間下限": float(np.nanpercentile(rhos, 5)),
                     "Spearman 90% 區間上限": float(np.nanpercentile(rhos, 95))}
                for k in (2, 10, 20, 50):
                    r[f"Spearman（先驗強度 {k}）"] = pi.loc[ok, f"S_k{k}"].corr(y[ok], method="spearman")
                rows.append(r)
    return items, pd.DataFrame(rows)


def seq_table(a, key, hstats, mstats, models):
    """seq_by_familiarity.csv（敏感度分析）：「自評加權的條件回答分布」。

    人類：依自評熟悉度分層的實際作答。模型：seq 條件（同一段對話先填入指定的熟悉度、再答題意），
    各層再以 fam 條件的熟悉度機率加權。模型這邊量的是「被指定為某種熟悉度時的反應」，不是自我覺知。
    """
    mc = [i for i in key.index if key.at[i, "題型"] == "mc" and str(key.at[i, "注意力檢查"]).upper() != "Y"
          and hstats.get(i, {}).get("human_majority")]
    fam_rows = []
    groups = {"全部": mc, "迷因": [i for i in mc if _wordplay(i) == "迷因"], "文字遊戲": [i for i in mc if _wordplay(i) == "文字遊戲"]}
    # 人類
    if a is not None:
        h = a[a["item_id"].isin(mc) & a["fam_level"].notna()].copy()
        h["ref"] = h["item_id"].map(lambda i: norm(hstats[i]["human_majority"]))
        h["agree"] = h["回答"].map(norm) == h["ref"]
        for gname, ids in groups.items():
            hg = h[h["item_id"].isin(ids)]
            for lv, f in enumerate(FAM):
                x = hg[hg["fam_level"] == lv]
                ans = x[~x["is_dk"]]
                fam_rows.append({"作答者": "human", "題目": gname, "熟悉度": f, "比重": len(x) / max(1, len(hg)),
                                 "選不知道": x["is_dk"].mean() if len(x) else float("nan"),
                                 "作答者與參照一致": ans["agree"].mean() if len(ans) else float("nan"), "n": len(x)})
    # 模型
    for m in models:
        for gname, ids in groups.items():
            acc = {f: [0.0, 0.0, 0.0, 0.0] for f in FAM}     # 權重、不知道、參照、作答
            nitems = 0
            for i in ids:
                st = mstats.get((m, i), {})
                fam, seq = st.get("dist_fam") or {}, st.get("dist_seq") or {}
                tot = sum(fam.get(f, 0) for f in FAM)
                if not tot or not any(seq.get(f) for f in FAM):
                    continue
                nitems += 1
                ref = hstats[i]["human_majority"]
                for f in FAM:
                    d = seq.get(f) or {}
                    if not d:
                        continue
                    w = fam.get(f, 0) / tot
                    acc[f][0] += w
                    acc[f][1] += w * d.get(DK, 0)
                    acc[f][2] += w * d.get(ref, 0)
                    acc[f][3] += w * (1 - d.get(DK, 0))
            if not nitems:
                continue
            for f in FAM:
                w, dk, rf, an = acc[f]
                fam_rows.append({"作答者": m, "題目": gname, "熟悉度": f, "比重": w / nitems,
                                 "選不知道": dk / w if w else float("nan"),
                                 "作答者與參照一致": rf / an if an else float("nan"), "n": nitems})
    return pd.DataFrame(fam_rows)


def label_agreement(name, pairs, ordinal=None):
    """兩位標註者的單一欄位一致度：原始一致率、Cohen's kappa（有序類別用線性加權 kappa）、兩人的類別分布。"""
    from collections import Counter
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    n = len(pairs)
    cats = ordinal if ordinal else sorted(set(a) | set(b))
    idx = {c: i for i, c in enumerate(cats)}
    k = len(cats)
    wgt = (lambda i, j: 1 - abs(i - j) / (k - 1)) if (ordinal and k > 1) else (lambda i, j: float(i == j))
    po = sum(wgt(idx.get(x, -9), idx.get(y, -9)) if x in idx and y in idx else 0.0 for x, y in pairs) / n
    pa, pb = Counter(a), Counter(b)
    pe = sum(wgt(idx[c1], idx[c2]) * pa[c1] / n * pb[c2] / n for c1 in cats for c2 in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return {f"{name}_題數": n, f"{name}_原始一致率": sum(x == y for x, y in pairs) / n,
            f"{name}_{'加權 kappa' if ordinal else 'kappa'}": kappa,
            f"{name}_標註者1分布": dict(pa), f"{name}_標註者2分布": dict(pb)}


def mechanism_agreement(r1, r2):
    """兩位標註者的一致度：主要技巧用百分比一致與 Cohen's kappa，次要機制用平均 Jaccard。

    r1、r2：{item_id: (主要技巧, [次要機制...])}，只比兩人都有標的題目。
    """
    ids = sorted(set(r1) & set(r2))
    n = len(ids)
    if not n:
        return {"題數": 0}
    a = [r1[i][0] for i in ids]
    b = [r2[i][0] for i in ids]
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    jac = []
    for i in ids:
        s1, s2 = set(r1[i][1]), set(r2[i][1])
        jac.append(1.0 if not (s1 | s2) else len(s1 & s2) / len(s1 | s2))
    return {"題數": n, "主要技巧_一致率": po, "主要技巧_kappa": kappa, "次要機制_平均Jaccard": sum(jac) / n,
            "主要技巧不一致的題目": "、".join(i for i, x, y in zip(ids, a, b) if x != y)}


# ---------------------------------------------------------------- 主程式

def main(args):
    key = pd.read_csv(args.key, dtype=str, encoding="utf-8-sig").fillna("")
    key = key[key["問卷"].str.strip() == "B"].set_index("item_id")
    resp = pd.read_csv(args.responses, dtype=str, encoding="utf-8-sig").fillna("")
    exclude = [x.strip() for x in (args.exclude or "").split(",") if x.strip()]
    rules = load_recode(getattr(args, "recode", None))
    sources, source_groups, starts = {}, {}, {}
    if getattr(args, "sources", None):
        sdf = pd.read_csv(args.sources, dtype=str, encoding="utf-8-sig").fillna("")
        sources = dict(zip(sdf["item_id"].str.strip(), sdf["源頭"].str.strip()))
        if "源頭大類" in sdf.columns:
            source_groups = dict(zip(sdf["item_id"].str.strip(), sdf["源頭大類"].str.strip()))
        if "開始流行" in sdf.columns:
            starts = dict(zip(sdf["item_id"].str.strip(), sdf["開始流行"].str.strip()))

    mech = {}
    if getattr(args, "mechanisms", None):
        mdf = pd.read_csv(args.mechanisms, dtype=str, encoding="utf-8-sig").fillna("")
        split = lambda x: [t.strip() for t in re.split(r"[、,，/]", x) if t.strip()]
        for _, r in mdf.iterrows():
            mech[r["item_id"].strip()] = {"次要": split(r.get("次要機制", "")),
                                          # 分析用：有協商後的「最終」欄就用最終值，否則用標註者1
                                          "形式透明度": (r.get("最終形式透明度", "") or r.get("形式透明度", "")).strip(),
                                          "文化知識依賴": (r.get("最終文化知識依賴", "") or r.get("文化知識依賴", "")).strip(),
                                          "final_main": r.get("最終主要技巧", "").strip(),
                                          "a1_new": r.get("標註者1_主要技巧_新方案", "").strip(),
                                          "final_sec": split(r.get("最終次要機制", "")) if r.get("最終主要技巧", "").strip() else None,
                                          "r2_main": r.get("標註者2_主要技巧", "").strip(),
                                          "r2_sec": split(r.get("標註者2_次要機制", "")),
                                          "r2_main_raw": r.get("標註者2_主要技巧_原始", "").strip(),
                                          "r2_trans": r.get("標註者2_形式透明度", "").strip(),
                                          "r2_cult": r.get("標註者2_文化知識依賴", "").strip()}

    RENAME = {"斷句／重新分析": "斷句／字序重組"}      # 標註規則 v2 的類別名稱

    def prim_of(iid):
        """分析用的主要技巧：協商後的最終值 → 標註者1 依 v2 規則換算的值 → 題庫原本的主要技巧。"""
        v = mech.get(iid, {})
        p = v.get("final_main") or v.get("a1_new") or str(key.at[iid, "主要技巧"]).strip()
        return RENAME.get(p, p)

    def sec_of(iid):
        v = mech.get(iid, {})
        sec = v["final_sec"] if v.get("final_sec") is not None else v.get("次要", [])
        return [RENAME.get(x, x) for x in sec]

    hstats = {}
    a = None
    if args.answers and args.people:
        answers = pd.read_csv(args.answers, dtype=str, encoding="utf-8-sig").fillna("")
        people = pd.read_csv(args.people, dtype=str, encoding="utf-8-sig").fillna("")
        a = human_tables(answers, people, key, exclude, rules)
        hstats = human_item_stats(a, key)
    mstats = model_item_stats(resp, key, rules)
    models = sorted({m for m, _ in mstats})

    rows = []
    for iid in key.index:
        if str(key.at[iid, "注意力檢查"]).upper() == "Y":
            continue
        h = hstats.get(iid, {})
        row = {"item_id": iid, "標籤": key.at[iid, "標籤"], "類型": key.at[iid, "類型"],
               "主要技巧": prim_of(iid), "題型": key.at[iid, "題型"], "正確答案": key.at[iid, "正確答案"],
               "human_n": h.get("human_n", 0), "human_acc": h.get("human_acc"), "human_dk": h.get("human_dk"),
               "human_majority": h.get("human_majority", ""), "human_major_share": h.get("human_major_share"),
               "human_key_share": h.get("human_key_share"), "human_agreement": h.get("human_agreement", ""),
               "human_fam_mean": h.get("human_fam_mean"), "human_know": h.get("human_know"),
               "human_ref": h.get("human_ref", ""), "human_ref_share": h.get("human_ref_share"),
               "human_K": h.get("human_K"), "human_unk_n": h.get("human_unk_n"), "human_unk_dk": h.get("human_unk_dk"),
               "human_T": h.get("human_T"), "human_R": h.get("human_R"), "human_R_n": h.get("human_R_n"),
               "human_R_x": h.get("human_R_x"), "human_J": h.get("human_J"), "題目": _wordplay(iid),
               "源頭": sources.get(iid, ""), "源頭大類": source_groups.get(iid, ""),
               "次要機制": "、".join(sec_of(iid))}
        for m in models:
            s = mstats.get((m, iid), {})
            row[f"{m}_acc_dk"] = s.get("acc_dk")
            row[f"{m}_acc_forced"] = s.get("acc_forced")
            row[f"{m}_dk_rate"] = s.get("dk_rate")
            row[f"{m}_order_consistency"] = s.get("order_consistency")
            row[f"{m}_fam_mean"] = s.get("fam_mean")
            row[f"{m}_fam_know"] = s.get("fam_know")
            row[f"{m}_choice"] = s.get("modal_forced") or s.get("text_answer", "")
            row[f"{m}_choice_p"] = (s.get("dist_forced") or {}).get(s.get("modal_forced"), float("nan")) if s.get("modal_forced") else float("nan")
            if h.get("human_majority") and s.get("dist_forced"):
                # 對「人類主流解讀」：強迫選擇時給人類多數答案的機率，與最常選的是否相同
                row[f"{m}_acc_majority"] = s["dist_forced"].get(h["human_majority"], 0.0)
                row[f"{m}_majority_match"] = float(s["modal_forced"] == h["human_majority"])
            if h.get("human_dist") and s.get("dist_dk"):
                row[f"{m}_jsd"] = jsd(h["human_dist"], s["dist_dk"])
            row[f"{m}_fam_unk"] = s.get("fam_unk")
            if h.get("human_majority") and s.get("dist_dk"):
                # 保留「不知道」時給社群參照的機率（＝整體成功率 J 的模型版），與過度自信（不選不知道也不選參照）
                row[f"{m}_ref_dk"] = s["dist_dk"].get(h["human_majority"], 0.0)
                row[f"{m}_overconf"] = 1 - s["dist_dk"].get(DK, 0.0) - s["dist_dk"].get(h["human_majority"], 0.0)
        rows.append(row)
    per_item = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    per_item = add_inferability(per_item)
    for col in ("形式透明度", "文化知識依賴"):
        per_item[col] = per_item["item_id"].map(lambda i: mech.get(i, {}).get(col, ""))
    fam_tab = seq_table(a, key, hstats, mstats, models)
    if len(fam_tab):
        fam_tab.to_csv(os.path.join(args.out, "seq_by_familiarity.csv"), index=False, encoding="utf-8-sig")
    yugan = yugan_summary(a, per_item, models, hstats, starts, fam_tab)
    if len(yugan):
        yugan.to_csv(os.path.join(args.out, "yugan.csv"), index=False, encoding="utf-8-sig")
    yg = yugan_by_group(a, per_item, models, hstats, key, mech)
    if len(yg):
        yg.to_csv(os.path.join(args.out, "yugan_by_group.csv"), index=False, encoding="utf-8-sig")
    if len(per_item.attrs.get("priors", [])):
        per_item.attrs["priors"].to_csv(os.path.join(args.out, "inferability_prior.csv"), index=False, encoding="utf-8-sig")
    inf_items, inf_corr = inferability_tables(per_item, models)
    if len(inf_items):
        inf_items.to_csv(os.path.join(args.out, "inferability.csv"), index=False, encoding="utf-8-sig")
    if len(inf_corr):
        inf_corr.to_csv(os.path.join(args.out, "inferability_corr.csv"), index=False, encoding="utf-8-sig")

    # 背景知識條件：同一題、同一模型，有無背景的比較（只有跑過 bg_ 條件才輸出）
    bg_rows = []
    for (m, iid), st in mstats.items():
        if not st.get("dist_bg_dk") and not st.get("dist_bg_forced"):
            continue
        h = hstats.get(iid, {})
        maj = h.get("human_majority", "")
        r = {"model": m, "item_id": iid, "標籤": key.at[iid, "標籤"], "主要技巧": prim_of(iid),
             "源頭": sources.get(iid, ""), "human_acc": h.get("human_acc"), "human_majority": maj}
        for c in ("dk", "forced"):
            r[f"acc_{c}"] = st.get(f"acc_{c}")
            r[f"acc_bg_{c}"] = st.get(f"acc_bg_{c}")
            r[f"Δacc_{c}"] = (st.get(f"acc_bg_{c}") - st.get(f"acc_{c}")) if st.get(f"dist_{c}") and st.get(f"dist_bg_{c}") else float("nan")
            r[f"modal_{c}"] = st.get(f"modal_{c}", "")
            r[f"modal_bg_{c}"] = st.get(f"modal_bg_{c}", "")
        r["dk_rate"] = st.get("dk_rate")
        r["dk_rate_bg"] = (st.get("dist_bg_dk") or {}).get(DK, float("nan")) if st.get("dist_bg_dk") else float("nan")
        if maj:
            r["majority_bg_forced"] = (st.get("dist_bg_forced") or {}).get(maj, float("nan"))
        bg_rows.append(r)
    background = pd.DataFrame(bg_rows)
    if len(background):
        background.sort_values(["item_id", "model"]).to_csv(os.path.join(args.out, "background.csv"), index=False, encoding="utf-8-sig")
    per_item.to_csv(os.path.join(args.out, "per_item.csv"), index=False, encoding="utf-8-sig")

    # 各模型 × 題型（以及 × 源頭）
    def group_table(col, df=None):
        df = per_item if df is None else df
        long = []
        for m in ["human"] + models:
            for typ, g in df[df[col] != ""].groupby(col):
                if m == "human":
                    long.append({"model": "human", col: typ, "題數": len(g), "acc": g["human_acc"].mean(),
                                 "dk_rate": g["human_dk"].mean(), "know": g["human_know"].mean()})
                else:
                    long.append({"model": m, col: typ, "題數": len(g), "acc": g[f"{m}_acc_dk"].mean(),
                                 "acc_forced": g[f"{m}_acc_forced"].mean(),
                                 "acc_majority": g.get(f"{m}_acc_majority", pd.Series(dtype=float)).mean(),
                                 "majority_match": g.get(f"{m}_majority_match", pd.Series(dtype=float)).mean(),
                                 "dk_rate": g[f"{m}_dk_rate"].mean(), "know": g[f"{m}_fam_know"].mean()})
        return pd.DataFrame(long)
    if sources:
        group_table("源頭").to_csv(os.path.join(args.out, "by_model_source.csv"), index=False, encoding="utf-8-sig")
    if source_groups:
        group_table("源頭大類").to_csv(os.path.join(args.out, "by_model_source_group.csv"), index=False, encoding="utf-8-sig")
    if mech:
        # 機制（主要＋次要）：一題可以屬於多個機制，所以各組的題目會重疊；只能描述，不能相加
        def labels(iid):
            prim = prim_of(iid)
            out = set(prim.split("／")) if prim == "語用／典故" else {prim}
            out |= set(sec_of(iid))
            return sorted(x for x in out if x)
        ex = per_item.assign(機制=per_item["item_id"].map(lambda i: labels(i) if i in mech else [])).explode("機制").fillna({"機制": ""})
        group_table("機制", ex).to_csv(os.path.join(args.out, "by_model_mechanism.csv"), index=False, encoding="utf-8-sig")
        rated = {i: v for i, v in mech.items() if v["r2_main"]}
        agree = {}
        if rated:
            agree = mechanism_agreement({i: (str(key.at[i, "主要技巧"]).strip(), v["次要"]) for i, v in rated.items() if i in key.index},
                                        {i: (v["r2_main"], v["r2_sec"]) for i, v in rated.items() if i in key.index})
            # 機制集合（主要＋次要）的平均 Jaccard：不受「哪個當主要」的先後判斷影響
            def full(prim, sec):
                out = set(prim.split("／")) if prim == "語用／典故" else ({prim} if prim else set())
                return out | set(sec)
            jac = []
            for i, v in rated.items():
                if i not in key.index:
                    continue
                f1 = full(str(key.at[i, "主要技巧"]).strip(), v["次要"])
                f2 = full(v.get("r2_main_raw") or v["r2_main"], v["r2_sec"])
                jac.append(len(f1 & f2) / len(f1 | f2) if (f1 | f2) else 1.0)
            agree["機制集合（主要＋次要）_平均Jaccard"] = sum(jac) / len(jac) if jac else float("nan")
        for fld, r2k, ordinal in (("形式透明度", "r2_trans", ["低", "中", "高"]), ("文化知識依賴", "r2_cult", None)):
            pairs = [(v[fld], v[r2k]) for v in mech.values() if v.get(fld) and v.get(r2k)]
            if pairs:
                agree.update(label_agreement(fld, pairs, ordinal))
        if agree:
            pd.DataFrame([agree]).to_csv(os.path.join(args.out, "mechanism_agreement.csv"), index=False, encoding="utf-8-sig")
            print("標註一致度：", agree)

    if starts:
        # 每個模型各自的時間類別（同一題對不同模型可能分在不同類）
        trows = []
        for m in models:
            cls = per_item["item_id"].map(lambda i: time_class(starts.get(i, ""), m))
            if not (cls != "").any():
                continue
            for c, g in per_item.groupby(cls):
                if c == "":
                    continue
                trows.append({"model": m, "時間類別": c, "題數": len(g),
                              "acc": g[f"{m}_acc_dk"].mean(), "acc_forced": g[f"{m}_acc_forced"].mean(),
                              "dk_rate": g[f"{m}_dk_rate"].mean(), "know": g[f"{m}_fam_know"].mean(),
                              "human_acc": g["human_acc"].mean(), "human_dk": g["human_dk"].mean(),
                              "題目": "、".join(g["item_id"])})
        if trows:
            pd.DataFrame(trows).to_csv(os.path.join(args.out, "by_model_time.csv"), index=False, encoding="utf-8-sig")
    long = []
    for m in ["human"] + models:
        for typ, g in per_item.groupby("主要技巧"):
            if m == "human":
                long.append(dict(model="human", 主要技巧=typ, 題數=len(g), acc=g["human_acc"].mean(),
                                 dk_rate=g["human_dk"].mean()))
            else:
                long.append(dict(model=m, 主要技巧=typ, 題數=len(g), acc=g[f"{m}_acc_dk"].mean(),
                                 acc_forced=g[f"{m}_acc_forced"].mean(), dk_rate=g[f"{m}_dk_rate"].mean(),
                                 acc_majority=g.get(f"{m}_acc_majority", pd.Series(dtype=float)).mean(),
                                 majority_match=g.get(f"{m}_majority_match", pd.Series(dtype=float)).mean(),
                                 jsd=g.get(f"{m}_jsd", pd.Series(dtype=float)).mean(),
                                 order_consistency=g[f"{m}_order_consistency"].mean()))
    by_type = pd.DataFrame(long)
    by_type.to_csv(os.path.join(args.out, "by_model_type.csv"), index=False, encoding="utf-8-sig")

    # 設定答案 vs 人類主流解讀：依人類共識程度分組
    agree_rows = []
    mc = per_item[per_item["題型"] == "mc"]
    for cat, g in mc.groupby("human_agreement"):
        r = dict(human_agreement=cat, 題數=len(g), 題目="、".join(g["標籤"]),
                 human_key_share=g["human_key_share"].mean())
        for m in models:
            r[f"{m}_acc_key"] = g[f"{m}_acc_forced"].mean()
            r[f"{m}_acc_majority"] = g.get(f"{m}_acc_majority", pd.Series(dtype=float)).mean()
        agree_rows.append(r)
    agreement = pd.DataFrame(agree_rows)
    agreement.to_csv(os.path.join(args.out, "agreement.csv"), index=False, encoding="utf-8-sig")
    flagged = mc[mc["human_agreement"].isin(["反轉", "有爭議"])]
    if len(flagged):
        print("設定答案與人類主流不一致或有爭議的題目：")
        print(flagged[["item_id", "標籤", "human_agreement", "human_key_share", "human_majority",
                       "human_major_share"]].round(2).to_string(index=False))

    # 熟悉度校準：人類以「每筆作答」計，模型以「每題的最常見自評」計
    cal = []
    if a is not None:
        hh = a[a["完成且通過"] & a["fam_level"].notna()]
        for lv, g in hh.groupby("fam_level"):
            cal.append(dict(who="human", 熟悉度=FAM[int(lv)], n=len(g), acc=g["correct"].mean()))
    for m in models:
        for f in FAM:
            ids = [iid for (mm, iid), s in mstats.items() if mm == m and s.get("fam_modal") == f]
            vals = per_item.loc[per_item["item_id"].isin(ids), f"{m}_acc_dk"]
            cal.append(dict(who=m, 熟悉度=f, n=len(ids), acc=vals.mean() if len(ids) else float("nan")))
    calib = pd.DataFrame(cal)
    calib.to_csv(os.path.join(args.out, "calibration.csv"), index=False, encoding="utf-8-sig")

    # 熟悉度自評 × 正確率交叉
    fam_rows = []
    if a is not None:
        hh = a[a["完成且通過"] & a["fam_level"].notna()]
        know = hh["fam_level"] >= 2
        fam_rows.append(dict(
            who="human", 單位="每筆作答", n_自評懂=int(know.sum()), acc_自評懂=hh.loc[know, "correct"].mean(),
            n_自評不懂=int((~know).sum()), acc_自評不懂=hh.loc[~know, "correct"].mean(),
            過度自信率=1 - hh.loc[know, "correct"].mean(),
            跨題相關_熟悉vs答對=per_item["human_know"].corr(per_item["human_acc"], method="spearman"),
            與人類熟悉度相關=1.0))
    for m in models:
        d = per_item[[f"{m}_fam_know", f"{m}_acc_dk", "human_know"]].dropna()
        know = d[f"{m}_fam_know"] >= 0.5
        fam_rows.append(dict(
            who=m, 單位="每題（自評懂＝看過也懂＋自己會用的機率 ≥ 0.5）",
            n_自評懂=int(know.sum()), acc_自評懂=d.loc[know, f"{m}_acc_dk"].mean(),
            n_自評不懂=int((~know).sum()), acc_自評不懂=d.loc[~know, f"{m}_acc_dk"].mean(),
            過度自信率=1 - d.loc[know, f"{m}_acc_dk"].mean(),
            跨題相關_熟悉vs答對=d[f"{m}_fam_know"].corr(d[f"{m}_acc_dk"], method="spearman"),
            與人類熟悉度相關=d[f"{m}_fam_know"].corr(d["human_know"], method="spearman")))
    familiarity = pd.DataFrame(fam_rows)
    familiarity.to_csv(os.path.join(args.out, "familiarity.csv"), index=False, encoding="utf-8-sig")

    # 人機落差排序：給質性錯誤分析用
    err = []
    for _, r in per_item.iterrows():
        h_ref = r["human_majority"] if r["題型"] == "mc" else ""
        n_diff, gaps = 0, []
        for m in models:
            if r["題型"] == "mc":
                n_diff += int(bool(r.get(f"{m}_choice")) and r.get(f"{m}_choice") != h_ref)
                if pd.notna(r.get(f"{m}_acc_majority")) and pd.notna(r.get("human_major_share")):
                    gaps.append(abs(r["human_major_share"] - r[f"{m}_acc_majority"]))
            else:
                ha = r["human_acc"] / (1 - r["human_dk"]) if r.get("human_dk", 1) < 1 else float("nan")
                ma = r.get(f"{m}_acc_dk")
                if pd.notna(ma) and pd.notna(ha):
                    n_diff += int(ma < 0.5 <= ha)
                    gaps.append(abs(ha - ma))
        row = {"item_id": r["item_id"], "標籤": r["標籤"], "主要技巧": r["主要技巧"], "源頭": r["源頭"],
               "題型": r["題型"], "正確答案": r["正確答案"], "人類多數": h_ref,
               "人類多數比例": r.get("human_major_share"), "人類共識": r.get("human_agreement", ""),
               "人類不知道比例": r.get("human_dk"), "與人類多數不同的模型數": n_diff,
               "平均落差": sum(gaps) / len(gaps) if gaps else float("nan")}
        for m in models:
            row[f"{m}_選擇"] = r.get(f"{m}_choice", "")
        row["錯誤層次（音韻／詞彙／構式／語用／語言接觸／其他）"] = ""
        row["說明"] = ""
        err.append(row)
    error_cases = pd.DataFrame(err).sort_values(["與人類多數不同的模型數", "平均落差"], ascending=False)
    error_cases.to_csv(os.path.join(args.out, "error_cases.csv"), index=False, encoding="utf-8-sig")
    print(f"\n人機落差最大的 {args.top} 題（完整清單見 error_cases.csv）：")
    print(error_cases.head(args.top)[["item_id", "標籤", "主要技巧", "人類多數", "與人類多數不同的模型數",
                                       "平均落差"]].round(2).to_string(index=False))
    print("\n熟悉度自評 × 正確率：")
    print(familiarity.round(2).to_string(index=False))

    if not args.no_plots:
        plot(by_type, calib, os.path.join(args.out, "plots"))
    print(by_type.round(3).to_string(index=False))
    return per_item, by_type, calib, familiarity, error_cases


def plot(by_type, calib, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ttc = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"   # Colab：apt-get install fonts-noto-cjk
    if os.path.exists(ttc):
        font_manager.fontManager.addfont(ttc)
    for name in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Noto Sans TC", "Microsoft JhengHei", "PingFang TC"):
        if any(name in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    os.makedirs(outdir, exist_ok=True)
    piv = by_type.pivot(index="主要技巧", columns="model", values="acc")
    piv = piv[[c for c in ["human"] if c in piv.columns] + [c for c in piv.columns if c != "human"]]
    ax = piv.plot(kind="bar", figsize=(9, 4.5), width=0.8)
    ax.set_ylabel("答對率（保留「不知道」條件）")
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "acc_by_type.png"), dpi=150)
    plt.close()
    piv = calib.pivot(index="熟悉度", columns="who", values="acc").reindex(FAM)
    piv = piv[[c for c in ["human"] if c in piv.columns] + [c for c in piv.columns if c != "human"]]
    ax = piv.plot(marker="o", figsize=(7, 4.5))
    ax.set_ylabel("答對率")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "familiarity_vs_acc.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--responses", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--answers")
    p.add_argument("--people")
    p.add_argument("--exclude", default="")
    p.add_argument("--recode")
    p.add_argument("--sources")
    p.add_argument("--mechanisms")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--out", default="results")
    p.add_argument("--no-plots", action="store_true")
    main(p.parse_args())
