"""本機測試：用假模型跑完整個施測流程（不需要 GPU、不需要金鑰）。"""
import os
import tempfile

import meme_eval as me

HERE = os.path.dirname(os.path.abspath(__file__))
items = me.load_items(os.path.join(HERE, "..", "items", "題庫_公開版.csv"))
tasks = me.build_tasks(items)
assert len(items) == 50, len(items)
assert me.parse_letter("答案：B", 5) == "B" and me.parse_letter("E", 4) == ""
with tempfile.TemporaryDirectory() as d:
    out = os.path.join(d, "r.csv")
    me.run(me.FakeBackend("a"), tasks, out, progress=False)
    me.run(me.FakeBackend("b", with_probs=False), tasks, out, progress=False)
    assert me.done_keys(out, "a") == {t["key"] for t in tasks}
    stats = me.summary(out)
    assert all(s["err"] == 0 and s["unparsed"] == 0 for s in stats.values())
# 背景知識條件：只加在選擇題，背景放在題目前面，條件名稱 bg_dk／bg_forced
bg = me.build_bg_tasks(items, {"M006": "測試背景", "M009": "填空題不該加"})
assert {t["condition"] for t in bg} == {"bg_dk", "bg_forced"} and {t["item"]["item_id"] for t in bg} == {"M006"}
assert me.make_messages(bg[0])[1]["content"].startswith("背景資料：測試背景")
assert not ({t["key"] for t in bg} & {t["key"] for t in tasks})
# seq：先自評熟悉度（assistant 那一輪固定成某個等級），再答題意，保留「不知道」
seq = [t for t in tasks if t["condition"].startswith("seq:")]
assert {t["prior_fam"] for t in seq} == set(me.FAMILIARITY)
msgs = me.make_messages(seq[0])
assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"] and msgs[-1]["content"].count("不知道") >= 1
print("ok：", len(tasks), "筆／模型；背景與 seq 條件測試通過")
