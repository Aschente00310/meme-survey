/**
 * @OnlyCurrentDoc  限制這支程式只能存取它所在的這一份試算表，不能碰你雲端硬碟裡的其他檔案。
 */

/**
 * 迷因語感問卷：Google Apps Script 後端（資料 API）
 *
 * 問卷網頁放在 GitHub Pages；這支程式只負責：
 *   GET  ?action=survey&v=A|B   → 回傳設定與題目（不含正確答案）
 *   POST {action:'start'|'save'|'finish', data:{…}} → 寫入試算表
 *
 * 使用方式（詳見「部署說明.md」）：
 * 1. 在 Google 試算表中開啟「擴充功能 → Apps Script」，貼上本檔。
 * 2. 在編輯器選擇函式 setup，按「執行」一次（會建立四個工作表與範例題目）。
 * 3. 部署 → 新增部署作業 → 網頁應用程式；執行身分「我」，存取權「所有人」。
 * 4. 把部署網址貼到 GitHub 上 index.html 的 API_URL。
 */

var SHEETS = {
  CONFIG: '設定',
  ITEMS: '題目',
  RESP: '作答',
  PART: '參與者'
};

var ITEM_HEADERS = ['item_id', '問卷', '標籤', '情境', '顯示文字', '圖片', '題型', '問題', '選項', '正確答案', '注意力檢查', '類型', '主要技巧'];
var RESP_HEADERS = ['時間', '參與者ID', '問卷版本', '順序', 'item_id', '熟悉度', '回答', '選項呈現順序', '是否正確', '作答時間ms', '首次點選ms'];
var PART_HEADERS = ['參與者ID', '問卷版本', '開始時間', '結束時間', '完成', '裝置'];

var FAMILIARITY = ['沒看過', '看過但不懂', '看過也懂', '自己會用'];

/* ---------- 防灌資料的檢查（2026-12-14 加入） ---------- */
// 背景資料只接受這些欄位（和 index.html 的 DEMOGRAPHICS 一致），其他欄位一律丟掉，
// 避免有人送奇怪的欄位名稱，讓「參與者」工作表多出一堆欄。
var DEMO_KEYS = ['暱稱', '年齡層', '成長地', '社群時間', '常用平台', '迷因接觸頻率', '迷因使用頻率', '迷因自評熟悉度', '台語程度', '動漫頻率'];
var MAX_WRITES_PER_MINUTE = 600;   // 整個問卷每分鐘最多寫入幾筆；超過就請網頁稍後重試
var CACHE_SECONDS = 21600;         // 6 小時（CacheService 的上限）

/* ---------- API 入口 ---------- */

function doGet(e) {
  var p = (e && e.parameter) || {};
  try {
    if (p.action === 'survey') return json_(merge_({ ok: true }, getSurvey(p.v)));
    return json_({ ok: true, message: 'survey api running' });
  } catch (err) {
    return json_({ ok: false, error: String(err && err.message || err) });
  }
}

function doPost(e) {
  try {
    var body = JSON.parse(e.postData.contents);
    var data = body.data || {};
    if (!data.pid || !/^[A-Z0-9]{6,12}$/.test(String(data.pid))) throw new Error('bad request');
    if (!underRateLimit_()) return json_({ ok: false, error: 'busy' });   // 網頁會自動稍後重試
    var out;
    if (body.action === 'start') out = startSession(data);
    else if (body.action === 'save') out = saveItem(data);
    else if (body.action === 'finish') out = finishSession(data.pid);
    else throw new Error('bad request');
    return json_(out);
  } catch (err) {
    return json_({ ok: false, error: 'bad request' });   // 不把內部錯誤訊息回傳給外部
  }
}

/** 全站每分鐘寫入次數上限。 */
function underRateLimit_() {
  // 不上鎖的粗略計數就夠用了（同時有幾筆一起進來，差幾筆沒關係），避免多搶一次鎖拖慢速度
  var cache = CacheService.getScriptCache();
  var key = 'rate_' + Math.floor(Date.now() / 60000);
  var n = Number(cache.get(key) || 0) + 1;
  cache.put(key, String(n), 120);
  return n <= MAX_WRITES_PER_MINUTE;
}

function json_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

function merge_(a, b) {
  Object.keys(b).forEach(function (k) { a[k] = b[k]; });
  return a;
}

/* ---------- 資料處理 ---------- */

/** 回傳設定與該版本的題目（不含正確答案與分類欄位）。 */
function getSurvey(version) {
  version = normalizeVersion_(version);
  var cfg = getConfig_();
  var items = readItems_().filter(function (it) {
    return String(it['問卷'] || '').toUpperCase().indexOf(version) !== -1;
  }).map(function (it) {
    var isAttention = isYes_(it['注意力檢查']);
    var type = String(it['題型'] || 'none').trim().toLowerCase();
    if (version === 'A') type = 'none';              // A 版只問熟悉度
    return {
      id: String(it['item_id']),
      context: String(it['情境'] || ''),
      text: String(it['顯示文字'] || ''),
      type: type,                                     // mc / text / none
      question: String(it['問題'] || ''),
      options: splitOptions_(it['選項']),
      image: String(it['圖片'] || '').trim(),          // 圖片網址，或 images/檔名（放在 GitHub 儲存庫）
      askFamiliarity: !(isAttention && type !== 'none'),
      attention: isAttention
    };
  });
  items = pickItems_(version, items, cfg);
  return { version: version, config: cfg, familiarity: FAMILIARITY, items: items };
}

/**
 * 每人題數：「設定」工作表的「每人題數A」「每人題數B」。
 * 留白或沒有這一列時，題庫裡的題目全部都做。注意力檢查題不算在內、一定出現。
 * 抽題方式是「平均分配」：優先出被派出次數最少的題目，同樣少的再隨機挑，
 * 讓每一題累積的作答人數盡量一樣。
 */
function pickItems_(version, items, cfg) {
  var raw = String(cfg['每人題數' + version] || '').trim();
  var n = raw === '' ? 0 : parseInt(raw, 10);
  var att = items.filter(function (it) { return it.attention; });
  var pool = items.filter(function (it) { return !it.attention; });
  if (!n || n <= 0 || n >= pool.length) return pool.concat(att);

  var props = PropertiesService.getScriptProperties();
  var key = 'served_' + version;
  var lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    var counts = JSON.parse(props.getProperty(key) || '{}');
    var picked = pool.map(function (it) { return { it: it, c: counts[it.id] || 0, r: Math.random() }; })
      .sort(function (a, b) { return a.c - b.c || a.r - b.r; })
      .slice(0, n)
      .map(function (x) { return x.it; });
    picked.forEach(function (it) { counts[it.id] = (counts[it.id] || 0) + 1; });
    props.setProperty(key, JSON.stringify(counts));
    return picked.concat(att);
  } finally {
    lock.releaseLock();
  }
}

/** 想重新開始平均分配（例如正式施測前清掉測試次數）時，在編輯器執行一次。 */
function resetServedCounts() {
  var props = PropertiesService.getScriptProperties();
  props.deleteProperty('served_A');
  props.deleteProperty('served_B');
}

/** 開始作答：記錄參與者與基本資料。同一個代碼重送時不會重複寫入。
 *  （2026-12-14 晚：不再使用全域鎖。之前有一筆請求在 Google 端卡住 6 分鐘，
 *    一直占著鎖，其他人全部寫不進去；appendRow 本身就是原子操作，不需要鎖。）*/
function startSession(payload) {
  var cache = CacheService.getScriptCache();
  if (pidStarted_(payload.pid)) return { ok: true };
  var row = {
    '參與者ID': payload.pid,
    '問卷版本': normalizeVersion_(payload.version),
    '開始時間': new Date(),
    '完成': '否',
    '裝置': String(payload.ua || '').slice(0, 200)
  };
  var demo = payload.demographics || {};
  DEMO_KEYS.forEach(function (k) {
    if (demo.hasOwnProperty(k)) row[k] = String(demo[k]).slice(0, k === '暱稱' ? 20 : 200);
  });
  appendByHeaders_(getSheet_(SHEETS.PART, PART_HEADERS), row);
  cache.put('started_' + payload.pid, '1', CACHE_SECONDS);
  return { ok: true };
}

/** 這個代碼是否已經開始作答（先查快取，查不到再查工作表）。 */
function pidStarted_(pid) {
  var cache = CacheService.getScriptCache();
  if (cache.get('started_' + pid)) return true;
  var sheet = getSheet_(SHEETS.PART, PART_HEADERS);
  var found = sheet.getRange('A:A').createTextFinder(String(pid)).matchEntireCell(true).findNext();
  if (found) cache.put('started_' + pid, '1', CACHE_SECONDS);
  return !!found;
}

/** 儲存一題作答，並在伺服器端計分。 */
function saveItem(r) {
  var version = normalizeVersion_(r.version);
  var item = findItem_(r.itemId);
  // 以下情況直接略過、不寫入，但回傳 ok，讓網頁不會一直重試：
  //   沒有先「開始作答」的代碼、不存在或不屬於這個版本的題目、同一題重複送出、單一代碼送太多筆
  if (!pidStarted_(r.pid)) return { ok: true, ignored: true };
  if (!item || String(item['問卷'] || '').toUpperCase().indexOf(version) === -1) return { ok: true, ignored: true };
  var cache = CacheService.getScriptCache();
  var doneKey = 'done_' + r.pid + '_' + String(item['item_id']);
  var countKey = 'count_' + r.pid;
  var familiarity = FAMILIARITY.indexOf(String(r.familiarity || '')) !== -1 ? String(r.familiarity) : '';
  var correct = '';
  if (item && String(item['正確答案'] || '').trim() !== '') {
    var type = String(item['題型'] || 'none').trim().toLowerCase();
    if (version === 'B' && type !== 'none') {
      correct = sameAnswer_(r.answer, item['正確答案']) ? 1 : 0;        // 主問卷：比對回答
    } else if (isYes_(item['注意力檢查'])) {
      correct = sameAnswer_(familiarity, item['正確答案']) ? 1 : 0;   // 只問熟悉度的注意力檢查
    }
  }
  // 不用全域鎖：先在快取標記「寫入中」，避免同一題同時寫兩次；
  // 標記超過 60 秒還沒完成（那次請求卡住了），就允許重送的請求接手寫入。
  var mark = cache.get(doneKey);
  if (mark === '1') return { ok: true, ignored: true };
  if (mark && Date.now() - Number(mark.slice(2)) < 60000) return { ok: false, error: 'busy' };
  var count = Number(cache.get(countKey) || 0);
  if (count >= readItems_().length + 5) return { ok: true, ignored: true };
  cache.put(doneKey, 'p:' + Date.now(), CACHE_SECONDS);
  try {
    appendByHeaders_(getSheet_(SHEETS.RESP, RESP_HEADERS), {
      '時間': new Date(),
      '參與者ID': r.pid,
      '問卷版本': version,
      '順序': Number(r.order) || '',
      'item_id': String(item['item_id']),
      '熟悉度': familiarity,
      '回答': String(r.answer || '').slice(0, 200),
      '選項呈現順序': String(r.optionOrder || '').slice(0, 500),
      '是否正確': correct,
      '作答時間ms': Number(r.rt) || '',
      '首次點選ms': r.rtFirst == null ? '' : Number(r.rtFirst)
    });
  } catch (e) {
    cache.remove(doneKey);
    throw e;
  }
  cache.put(doneKey, '1', CACHE_SECONDS);
  cache.put(countKey, String(count + 1), CACHE_SECONDS);
  return { ok: true };
}

/** 作答結束：在參與者表填上結束時間。 */
function finishSession(pid) {
  var sheet = getSheet_(SHEETS.PART, PART_HEADERS);
  var found = sheet.getRange('A:A').createTextFinder(String(pid)).matchEntireCell(true).findNext();
  if (!found) return { ok: false };
  var headers = sheet.getRange(1, 1, 1, sheet.getLastColumn()).getValues()[0];
  sheet.getRange(found.getRow(), headers.indexOf('結束時間') + 1).setValue(new Date());
  sheet.getRange(found.getRow(), headers.indexOf('完成') + 1).setValue('是');
  return { ok: true };
}

/* ---------- 第一次使用：建立工作表 ---------- */

function setup() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();

  var cfg = ss.getSheetByName(SHEETS.CONFIG);
  if (!cfg) {
    cfg = ss.insertSheet(SHEETS.CONFIG);
    var rows = [
      ['設定', '內容（留白＝使用網頁內建的預設文字）'],
      ['問卷標題', '迷因用語理解問卷'],
      ['預估時間A', '10'],
      ['預估時間B', '15'],
      ['每人題數A', ''],
      ['每人題數B', ''],
      ['課程名稱', ''],
      ['研究目的', ''],
      ['實驗流程A', ''],
      ['實驗流程B', ''],
      ['可能的風險', ''],
      ['資料使用', ''],
      ['自願參與', ''],
      ['聯絡方式', ''],
      ['結束訊息', '感謝你的作答！如對研究有任何問題，或想撤回自己的資料，請聯絡研究者，並提供你的暱稱和下方代碼。']
    ];
    cfg.getRange(1, 1, rows.length, 2).setValues(rows);
    cfg.setColumnWidth(2, 600);
    cfg.getRange('B:B').setWrap(true);
  }

  var items = ss.getSheetByName(SHEETS.ITEMS);
  if (!items) {
    items = ss.insertSheet(SHEETS.ITEMS);
    items.getRange(1, 1, 1, ITEM_HEADERS.length).setValues([ITEM_HEADERS]);
    var demo = [
      ['D01', 'AB', '什枕能夢', '朋友在 Threads 一張很美的旅遊照下留言：', '什枕能夢', 'mc', '這句留言最可能是什麼意思？',
        '太美好了，羨慕到像在做夢|勸對方不要想太多，做夢就好|推薦一款可以幫助睡眠的枕頭|不知道', '太美好了，羨慕到像在做夢', '', '迷因', '語法'],
      ['D02', 'AB', '黃仁勳這就是你想要的世界嗎', '看到一支很荒謬的 AI 生成影片，留言區有人說：', '黃仁勳，這就是你想要的世界嗎', 'mc', '這句留言最可能想表達什麼？',
        '吐槽 AI 做出來的東西很荒謬|真心詢問黃仁勳對未來的看法|稱讚輝達的顯示卡很好用|不知道', '吐槽 AI 做出來的東西很荒謬', '', '迷因', '語用／典故'],
      ['D03', 'B', '一袋米要扛幾樓', '請接下去：', '一袋米要扛＿＿', 'text', '你會怎麼接？（不知道可以填「不知道」）',
        '', '幾樓', '', '迷因', '語音'],
      ['ATT1', 'B', '注意力檢查', '這題是確認你有仔細閱讀。', '請直接選「香蕉」', 'mc', '請依照上面的指示作答。',
        '蘋果|香蕉|芭樂|不知道', '香蕉', 'Y', '', ''],
      ['ATT2', 'A', '注意力檢查（A版）', '這題是確認你有仔細閱讀。', '請直接選「自己會用」', 'none', '',
        '', '自己會用', 'Y', '', '']
    ];
    demo = demo.map(function (r) { return r.slice(0, 5).concat([''], r.slice(5)); });   // 補上「圖片」欄
    items.getRange(2, 1, demo.length, ITEM_HEADERS.length).setValues(demo);
    items.setFrozenRows(1);
  }

  getSheet_(SHEETS.RESP, RESP_HEADERS);
  getSheet_(SHEETS.PART, PART_HEADERS);
  SpreadsheetApp.flush();
}

/* ---------- 內部工具 ---------- */

function getSheet_(name, headers) {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var sh = ss.getSheetByName(name);
  if (!sh) {
    sh = ss.insertSheet(name);
    sh.getRange(1, 1, 1, headers.length).setValues([headers]);
    sh.setFrozenRows(1);
  }
  return sh;
}

/** 依標題列寫入一列；沒有的欄位自動加在最右邊。 */
function appendByHeaders_(sheet, obj) {
  var lastCol = Math.max(sheet.getLastColumn(), 1);
  var headers = sheet.getRange(1, 1, 1, lastCol).getValues()[0].map(String);
  Object.keys(obj).forEach(function (k) {
    if (headers.indexOf(k) === -1) {
      headers.push(k);
      sheet.getRange(1, headers.length).setValue(k);
    }
  });
  var row = headers.map(function (h) {
    var v = obj.hasOwnProperty(h) ? obj[h] : '';
    // 防止受試者輸入被當成公式
    if (typeof v === 'string' && /^[=+\-@]/.test(v)) v = "'" + v;
    return v;
  });
  sheet.appendRow(row);
}

function getConfig_() {
  var sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEETS.CONFIG);
  var out = {};
  if (!sh || sh.getLastRow() < 2) return out;
  sh.getRange(2, 1, sh.getLastRow() - 1, 2).getValues().forEach(function (r) {
    if (r[0] !== '') out[String(r[0]).trim()] = String(r[1]);
  });
  return out;
}

/** 讀取題目（快取 60 秒，減少每次作答都要整張表重讀的時間；改題目後最多 1 分鐘生效）。 */
function readItems_() {
  var cache = CacheService.getScriptCache();
  var hit = cache.get('items_cache');
  if (hit) return JSON.parse(hit);
  var sh = SpreadsheetApp.getActiveSpreadsheet().getSheetByName(SHEETS.ITEMS);
  if (!sh || sh.getLastRow() < 2) return [];
  var values = sh.getRange(1, 1, sh.getLastRow(), sh.getLastColumn()).getValues();
  var headers = values.shift().map(function (h) { return String(h).trim(); });
  var items = values.filter(function (r) { return String(r[0]).trim() !== ''; }).map(function (r) {
    var o = {};
    headers.forEach(function (h, i) { o[h] = String(r[i]); });
    return o;
  });
  var json = JSON.stringify(items);
  if (json.length < 90000) cache.put('items_cache', json, 60);
  return items;
}

function findItem_(id) {
  var all = readItems_();
  for (var i = 0; i < all.length; i++) {
    if (String(all[i]['item_id']) === String(id)) return all[i];
  }
  return null;
}

function splitOptions_(s) {
  return String(s || '').split('|').map(function (x) { return x.trim(); }).filter(function (x) { return x !== ''; });
}

function normalizeVersion_(v) {
  v = String(v || 'B').trim().toUpperCase();
  return v === 'A' ? 'A' : 'B';
}

function isYes_(v) {
  v = String(v || '').trim().toUpperCase();
  return v === 'Y' || v === 'YES' || v === '是' || v === 'TRUE';
}

/** 比對答案：去掉空白與標點後比較；正確答案可用 | 列出多個可接受答案。 */
function sameAnswer_(given, key) {
  var norm = function (s) {
    return String(s || '').replace(/[\s　，。、！？；：「」『』（）,.!?;:'"()\-—～~…]/g, '').toLowerCase();
  };
  var g = norm(given);
  return splitOptions_(key).some(function (k) { return norm(k) === g; });
}
