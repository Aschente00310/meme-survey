"""產生 ai_eval.ipynb（在本機執行：python make_notebook.py）。"""
import json

RAW = "https://raw.githubusercontent.com/Aschente00310/meme-survey/main/ai/"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# 迷因用語理解問卷：AI 施測

讓開源模型做和人類相同的 50 題。**這一版不掛載 Google 雲端硬碟**：所有私有檔案（題庫、人工標註等）用上傳視窗直接選檔案上傳到這個 Colab 虛擬機裡，作答紀錄與結果也用下載視窗存回你的電腦。Colab 完全不會取得雲端硬碟的存取權。全程免費：只用 Colab 免費 T4，不需要任何付費 API。

- 題目來自 GitHub 上的**公開版題庫**（不含正確答案），模型看不到答案。
- 不需要 API 金鑰。只有選用的 TAIDE 需要 Hugging Face 讀取權杖（見第 2b 段），自己貼進左側欄「🔑 密鑰」，不要貼進程式格。
- 開源模型需要 GPU：上方選單「執行階段 → 變更執行階段類型 → T4 GPU」。
- **重要**：這台虛擬機裡的檔案只存在這個 session，執行階段逾時、斷線或手動中斷都會清空（跟雲端硬碟不同）。每跑完一個模型，記得跑一次「備份作答紀錄」那格，把 `model_responses.csv` 下載到電腦；中途斷線的話，重新連線後先跑「還原作答紀錄」那格，把剛剛下載的檔案傳回去，就能接著跑。

### 設計主軸：迷因語感的三個面向

本研究把「迷因語感」操作化為：使用者對網路迷因形式與社群慣例化意義之間對應關係的掌握。分成三個**分開報告、不加總**的面向，人類與模型用同一套指標（模型那邊只稱「表現」，不主張與人類有相同的認知能力）：

| 面向 | 意思 | 人類怎麼量 | 模型怎麼量（主要） |
|---|---|---|---|
| 社群慣例共識 | 理解成社群公認的意思 | 自評懂的人的多數解讀＝社群參照（不用研究者設定答案）；參照的強度 | `forced`：給參照的機率、最常選是否＝參照；`dk`：與人類分布的距離 |
| 理解狀態覺知 | 知道自己懂不懂 | 自評不懂 vs 懂時選「不知道」的比例，兩者相減＝棄答落差；過度自信 | 兩次**獨立**提問的對應：`fam` 自評不懂的機率當權重，看 `dk` 條件的棄答率；過度自信 |
| 陌生形式推導 | 沒看過也能從形式推出意思 | 自評不懂者的嘗試率 T、條件成功率 S、整體成功率 J＝T×S（以 J 為主） | 同上加權的 T、S、J；較客觀的對照：晚於模型公開才流行的題目（時間 B 題） |

研究問題二另用：各語言機制組的三面向「人／模型／差」；研究者標註的形式透明度、文化知識依賴；人類可推導度（收縮估計，附區間）與模型表現的等級相關。

`seq` 條件（同一段對話先填入指定的熟悉度、再答題意）是**敏感度分析**：量的是「被指定為某種熟悉度時的反應」，不是模型的自我覺知。另有 `text`（4 題填空）與背景知識子實驗（10 題）。每個模型約 1,300 次提問（3B 模型在 T4 上約 15–25 分鐘）。
""")

md("## 1. 準備")
code(f"""
!pip -q install -U transformers accelerate bitsandbytes openai google-genai anthropic
!apt-get -qq install -y fonts-noto-cjk > /dev/null
!wget -q -O meme_eval.py {RAW}meme_eval.py
!wget -q -O score.py {RAW}score.py

from google.colab import files, userdata
import os, gc, importlib, shutil
import meme_eval as me
importlib.reload(me)

WORK = '/content/meme_ai'          # 只存在這台虛擬機裡，不是雲端硬碟；斷線或逾時會清空，要自己下載備份
os.makedirs(f'{{WORK}}/data', exist_ok=True)
os.makedirs(f'{{WORK}}/results', exist_ok=True)
OUT = f'{{WORK}}/model_responses.csv'
TRIAL = f'{{WORK}}/trial.csv'

def upload_to(folder):
    \"\"\"跳出上傳視窗，把選擇的檔案存進 folder（保留原始檔名）。取消不選檔案也沒關係。\"\"\"
    os.makedirs(folder, exist_ok=True)
    up = files.upload()
    for name, content in up.items():
        with open(f'{{folder}}/{{name}}', 'wb') as f:
            f.write(content)
    print('已上傳：', list(up.keys()) or '（沒有選檔案）')
    return list(up.keys())

items = me.load_items()                           # 公開版題庫，問卷 B
tasks = me.build_tasks(items)
print('題數', len(items), '；基本提問數', len(tasks), '次（還沒加背景知識條件）')
""")

md("""
背景知識子實驗（探索性，可跳過）：有「背景提示.csv」才會加入。下面這格會跳出上傳視窗；不想跑這個子實驗就直接按「取消」。這個檔只放在這個 Colab session，不進 GitHub；之後想加也可以晚點回來重跑這兩格，會自動補上新加的提問。
""")
code("""
upload_to(f'{WORK}/data')
BG = f'{WORK}/data/背景提示.csv'
if os.path.exists(BG):
    bg_tasks = me.build_bg_tasks(items, me.load_background(BG))
    tasks += bg_tasks
    print('背景知識條件：', len({t['item']['item_id'] for t in bg_tasks}), '題，', len(bg_tasks), '次提問')
else:
    print('沒有背景提示.csv：本次不跑背景知識條件')
print('每個模型要問', len(tasks), '次')
print(me.make_messages(tasks[0])[1]['content'])
""")

md("""
如果是接續之前中斷的 session：先跑這格，把你之前下載備份的 `model_responses.csv` 傳回來（檔名不要改），`me.run` 會自動跳過已經跑過的提問，接著跑。第一次跑就直接跳過這格。
""")
code("""
upload_to(WORK)
""")

code("""
# 正式施測前的完整試跑：5 題選擇題（含文字遊戲、典故、語感反轉、動漫空耳）＋1 題填空，
# 所有條件都跑（保留／拿掉不知道、熟悉度、seq、背景提示若有），並存下原始機率供人工核對。
PILOT = ['M003', 'W002', 'M042', 'M062', 'M022', 'M030']
trial_tasks = [t for t in tasks if t['item']['item_id'] in PILOT]
print('試跑提問數：', len(trial_tasks))

def trial(backend):
    \"\"\"跑試跑題目，檢查三件事：①選項字母的 token 對應 ②letter_mass 接近 1 ③每種條件的提示與機率都合理。
    原始資料存到 results/pilot_<模型>.json 與 results/env_<模型>.json，跑正式施測前請人工看過。\"\"\"
    import json, pandas as pd
    if os.path.exists(TRIAL):
        os.remove(TRIAL)
    me.run(backend, trial_tasks, TRIAL, progress=False)
    df = pd.read_csv(TRIAL)
    display(df[['condition', 'item_id', 'rotation', 'raw_output', 'chosen_option', 'letter_mass', 'error']])
    low = df[pd.to_numeric(df['letter_mass'], errors='coerce') < 0.3]
    print('letter_mass < 0.3 的提問數：', len(low), '（應為 0；不是 0 就先回報）')
    if hasattr(backend, 'inspect'):
        env = backend.env_info()
        json.dump(env, open(f'{WORK}/results/env_{backend.label}.json', 'w'), ensure_ascii=False, indent=1)
        print('版本紀錄：', env)
        detail = {}
        for cond in ['dk', 'forced', 'fam', 'seq:沒看過', 'seq:看過也懂', 'bg_dk']:
            t = next((x for x in trial_tasks if x['condition'] == cond), None)
            if t is None:
                continue
            info = backend.inspect(me.make_messages(t), len(t['options']))
            info['options'] = t['options']
            detail[f"{t['item']['item_id']}|{cond}"] = info
            print('\\n===', t['item']['item_id'], cond, '===')
            print('提示結尾：', repr(info['prompt_tail'][-120:]))
            print('下一個字前 10 名：', info['top_next_tokens'])
            print('選項字母機率（正規化）：', dict(zip(t['options'], info['letter_norm_prob'].values())) if info['letter_norm_prob'] else None)
        json.dump(detail, open(f'{WORK}/results/pilot_{backend.label}.json', 'w'), ensure_ascii=False, indent=1)

def free(backend):
    \"\"\"跑完開源模型後釋放 GPU 記憶體。\"\"\"
    import torch
    del backend.model
    gc.collect(); torch.cuda.empty_cache()

def backup():
    \"\"\"把目前的作答紀錄下載到你的電腦（這台虛擬機不是雲端硬碟，斷線會清空）。\"\"\"
    files.download(OUT)
""")

md("""
## 2. 開源模型（需要 T4 GPU）

每個模型先跑 `trial`（約 100 次提問，1–2 分鐘），確認以下三點再跑正式施測：

1. 載入時沒有出現「找不到單一 token 的選項字母」的錯誤（程式會自動檢查，找不到就停）。
2. `letter_mass`（下一個字落在選項字母上的機率總和）都接近 1；低於 0.3 代表模型想說別的。
3. 各條件的「提示結尾」都停在模型該回答的位置，「下一個字前 10 名」大多是選項字母。

試跑的原始機率存在雲端硬碟 `pilot_<模型>.json`，模型版本、套件版本、精度、字母 token id 存在 `results/env_<模型>.json`（報告的方法一節要用）。
""")
code("""
qwen = me.HFBackend('qwen2.5-3b', 'Qwen/Qwen2.5-3B-Instruct')
trial(qwen)
""")
code("""
me.run(qwen, tasks, OUT)      # 約 5–10 分鐘
free(qwen)
backup()      # 下載目前的作答紀錄備份到電腦
""")

code("""
# Breeze 2 代 3B（社群的純文字版本）。載入失敗就跳過這格，改跑下一格的 7B。
breeze = me.HFBackend('breeze2-3b', 'PenutChen/Llama-Breeze2-3B-Instruct-Text')
trial(breeze)
""")
code("""
me.run(breeze, tasks, OUT)
free(breeze)
backup()
""")
code("""
# 備案：Breeze 7B（4 位元量化才放得進 T4）。上面成功就不用跑這兩格。
# breeze = me.HFBackend('breeze-7b', 'MediaTek-Research/Breeze-7B-Instruct-v1_0', load_in_4bit=True)
# trial(breeze)
""")
code("""
# me.run(breeze, tasks, OUT)
# free(breeze)
""")

md("""
## 2b. 加測的開源模型（選用，建議至少跑一個）

只用兩個 3B 模型，比較面太窄。下面兩個都能在免費 T4 上以 4 位元量化執行（各約 15–25 分鐘），而且剛好形成對照：

- **Qwen2.5-7B**：和上面的 Qwen 3B 同一家、只差大小，看「模型變大」有沒有幫助。
- **TAIDE 8B**：以臺灣正體中文資料續訓的模型，和 Breeze 一起代表「臺灣語料」，對照以中國語料為主的 Qwen；可搭配迷因源頭分組看。

TAIDE 需要先在 Hugging Face 網站登入、到模型頁面同意授權條款，再到 Hugging Face 設定頁建立一把「讀取」權杖，自己貼進 Colab 左側「🔑 密鑰」，名稱填 `HF_TOKEN` 並開啟筆記本存取權（Colab 會自動使用）。
""")
code("""
qwen7 = me.HFBackend('qwen2.5-7b', 'Qwen/Qwen2.5-7B-Instruct', load_in_4bit=True)
trial(qwen7)
""")
code("""
me.run(qwen7, tasks, OUT)
free(qwen7)
backup()
""")
code("""
taide = me.HFBackend('taide-8b', 'taide/Llama-3.1-TAIDE-LX-8B-Chat', load_in_4bit=True)
trial(taide)
""")
code("""
me.run(taide, tasks, OUT)
free(taide)
backup()
""")

md("""
## 3. 商用模型（API，本次不跑）

**這次作業只用開源模型，整段跳過，直接到第 4 段。** 程式保留，日後若要加測商用模型再用；計分會自動只比較有作答紀錄的模型。

先執行「列出可用模型」那格，從清單挑出型號，填進 `MODEL` 再往下跑。施測當天的型號名稱會記錄在作答紀錄裡。

- ChatGPT 用**一般型**（不是推理型），才讀得到選項機率；不要選名稱含 `search` 的型號（程式會拒絕）。
- 模型不能上網：所有請求都不帶搜尋工具；若回應仍出現網頁引用或搜尋紀錄，該筆會記成 `SearchDetected` 並作廢，`me.summary` 會顯示在「錯誤」欄。
- Gemini 免費額度有每分鐘、每天的次數上限：程式預設每 4.5 秒問一次；被擋時會自動等待重試，當天用完就隔天再執行同一格，會接著跑。
""")
code("""
from openai import OpenAI
print(sorted(m.id for m in OpenAI(api_key=userdata.get('OPENAI_API_KEY')).models.list() if m.id.startswith('gpt')))
""")
code("""
OPENAI_MODEL = ''     # ← 從上面清單填入一般型的型號
gpt = me.OpenAIBackend(OPENAI_MODEL, userdata.get('OPENAI_API_KEY'), label='chatgpt')
trial(gpt)
""")
code("""
me.run(gpt, tasks, OUT)
""")

code("""
from google import genai
print(sorted(m.name for m in genai.Client(api_key=userdata.get('GEMINI_API_KEY')).models.list() if 'gemini' in m.name))
""")
code("""
GEMINI_MODEL = ''     # ← 例如清單中的 Flash 型號（填 models/ 後面的部分）
gem = me.GeminiBackend(GEMINI_MODEL, userdata.get('GEMINI_API_KEY'), label='gemini')
# 若出現「thinking」相關錯誤，改成 me.GeminiBackend(..., thinking_budget=None)
trial(gem)
""")
code("""
me.run(gem, tasks, OUT)
""")

code("""
import anthropic
print(sorted(m.id for m in anthropic.Anthropic(api_key=userdata.get('ANTHROPIC_API_KEY')).models.list()))
""")
code("""
CLAUDE_MODEL = ''     # ← 從上面清單填入
cl = me.ClaudeBackend(CLAUDE_MODEL, userdata.get('ANTHROPIC_API_KEY'), label='claude')
trial(cl)
""")
code("""
me.run(cl, tasks, OUT)
""")

md("""
## 4. 檢查作答紀錄

如果這是新開的 session（還沒在這裡跑過模型，只是要接著算分數），先跑這格把之前備份的 `model_responses.csv` 傳回來；同一個 session 剛跑完模型的話，直接跳過這格。
""")
code("""
upload_to(WORK)
""")
code("""
me.summary(OUT)
""")

md("""
## 5. 計分與人機比較（人類資料收集截止後再跑）

從試算表把「題目」「作答」「參與者」三個分頁各下載成 CSV（檔案 → 下載 → 逗號分隔值），檔名分別改成 `key.csv`、`answers.csv`、`people.csv`。

填空題的人工判定規則（`填空題人工判定.csv`）、迷因源頭標註（`迷因源頭.csv`）與機制標註（`機制標註.csv`，含次要機制、形式透明度、文化知識依賴；若有第二位標註者，填在「標註者2」欄就會算一致度）也準備好（若前面已經上傳過背景提示.csv，這裡不用重傳）。

下面這格會跳出上傳視窗，一次全選這些檔案上傳到這個 Colab session（不會碰你雲端硬碟其他東西，這幾份本來也都只放在你自己電腦，不進 GitHub）。

`EXCLUDE` 填要排除的參與者 ID（例如先導測試），用逗號分隔。
""")
code("""
upload_to(f'{WORK}/data')
""")
code("""
import argparse, score
importlib.reload(score)
EXCLUDE = ''
D = f'{WORK}/data'
opt = lambda name: f'{D}/{name}' if os.path.exists(f'{D}/{name}') else None
per_item, by_type, calib, familiarity, error_cases = score.main(argparse.Namespace(
    responses=OUT, key=f'{D}/key.csv', answers=f'{D}/answers.csv', people=f'{D}/people.csv',
    exclude=EXCLUDE, out=f'{WORK}/results', no_plots=False, top=10,
    recode=opt('填空題人工判定.csv'), sources=opt('迷因源頭.csv'),
    mechanisms=opt('機制標註.csv')))
from IPython.display import Image
display(Image(f'{WORK}/results/plots/acc_by_type.png'))
display(Image(f'{WORK}/results/plots/familiarity_vs_acc.png'))
""")

md("""
## 6. 迷因語感三面向：人機對照

- `yugan.csv`：每個作答者一列。micro＝把作答合併計算（人多的題目影響大）；macro＝逐題比例再平均（每題權重相同）。兩者差很多時，代表結果被少數題目主導。
- `yugan_by_group.csv`：依機制、題目、源頭、形式透明度、文化知識依賴、可推導度分組，模型列附「差：」欄＝模型減人類。一題可屬多個機制組，各組不能相加。
- `inferability_corr.csv`：模型選社群參照的機率與人類可推導度的等級相關。正相關＝模型在「可從形式推出」的題目表現較好；區間跨過 0 就不下結論。
- `seq_by_familiarity.csv`：敏感度分析，只當輔助。
- 人類資料少（很多題自評不懂者不到 5 人），全部只做描述，不報 p 值。
""")
code("""
import pandas as pd
R = f'{WORK}/results'
display(pd.read_csv(f'{R}/yugan.csv').set_index('作答者').T.round(2))
yg = pd.read_csv(f'{R}/yugan_by_group.csv')
show = ['組別', '作答者', '題數', '共識：選社群參照（macro）', '覺知：棄答落差', '覺知：過度自信（micro）', '推導：整體成功率 J（micro）']
for g in yg['分組方式'].unique():
    print(g); display(yg.loc[yg['分組方式'] == g, [c for c in show if c in yg]].round(2))
for f in ['inferability_corr.csv', 'inferability.csv', 'seq_by_familiarity.csv']:
    if os.path.exists(f'{R}/{f}'):
        print(f); display(pd.read_csv(f'{R}/{f}').round(2))
""")

md("""
## 7. 質性錯誤分析清單

`error_cases.csv` 依「有幾個模型跟人類多數選得不同」與「平均落差」排序。最前面的題目是錯誤分析的首選：下載下來後在最後兩欄填上錯誤層次與說明（用試算表或 Excel 開啟編輯）。

`background.csv` 是背景知識子實驗：事先選定的 10 題（涵蓋六種主要技巧與不同源頭，W016 是背景不含有用資訊的對照），比較同一模型有無背景時的答對率（`Δacc_dk`、`Δacc_forced`）與選「不知道」的比例。解讀時注意：給了背景就答對，只表示背景有幫助，不直接等於原本是知識缺口；給了還答錯，也不直接等於語言機制障礙。
""")
code("""
display(error_cases.head(10))
display(familiarity)
import pandas as pd
# 迷因源頭分組（有放 迷因源頭.csv 才會產生）；背景知識條件（有跑才會產生）
for f in ['by_model_mechanism.csv', 'mechanism_agreement.csv', 'by_model_time.csv',
          'by_model_source_group.csv', 'by_model_source.csv', 'background.csv']:
    p = f'{WORK}/results/{f}'
    if os.path.exists(p):
        print(f); display(pd.read_csv(p))
""")

md("""
## 8. 下載所有結果

把整個 `results/` 資料夾（所有 CSV、圖、pilot／env 紀錄）打包成一個 zip 下載到電腦；之後要重跑分析或換電腦，再上傳回對應資料夾就好，不需要雲端硬碟。
""")
code("""
shutil.make_archive(f'{WORK}/results_export', 'zip', f'{WORK}/results')
files.download(f'{WORK}/results_export.zip')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
with open("ai_eval.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("cells", len(cells))
