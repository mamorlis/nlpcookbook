# 感情分析と意見・有害表現の分析

レビューや SNS の投稿からポジティブ・ネガティブを判定する（学習済みモデルと評価極性辞書）、二重否定・婉曲表現・皮肉を含むレビューの極性判定、8 種類の感情の強さを推定する (WRIME)、観点ごとの極性を判定する（アスペクトベース感情分析）、議題に対する立場（賛成・反対・中立）を判定する（スタンス検出）、有害な表現を検出する。一般的なテキスト分類の手法は「テキスト分類」の章を参照。評価極性分析の基礎と実践については、姉妹編『[自然言語処理の教科書](https://github.com/mamorlis/nlpbook)』の第 2 章も参照。

## 日本語の感情分析（ポジネガ判定）をする {sentiment_ja}

レビューや SNS の投稿がポジティブかネガティブかを、学習済みモデルですぐ判定したい。

```python
from transformers import pipeline

clf = pipeline("text-classification", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student")
texts = ["この映画は本当に素晴らしかった。もう一度観たい。", "最悪の接客で、二度と行かないと決めた。", "明日は月曜日です。",
         "期待していたほどではなかったが、悪くはない。", "面白くないわけがない。", "すごいね、また遅刻したんだ。"]
for text, r in zip(texts, clf(texts)):
    print(f"{r['label']:9}{r['score']:.2f}  {text}")
```

```python
# 全クラスの確率を得る
for r in clf("値段は高いけれど、品質には満足しています。", top_k=None):
    print(r["label"], round(r["score"], 3))
```

- 二重否定、皮肉、対比（「〜だが…」）は誤りやすい。ドメインが違うと精度が落ちるので、自分のデータで少量でも評価する。評価極性辞書と規則で判定し、効いた語を示す方法は、この章の「評価極性辞書で感情を判定し、効いた語を示す（否定と逆接の規則）」を参照。
- ここで使ったのは多言語モデル（英語・日本語・中国語など 12 言語）。日本語専用なら `koheiduck/bert-japanese-finetuned-sentiment`、英語なら `cardiffnlp/twitter-roberta-base-sentiment-latest` など。
- 喜び・悲しみ・怒りなどの感情の種類まで知りたい場合は、この章の「喜び・悲しみ・怒りなど 8 種類の感情の強さを推定する (WRIME)」を、観点（味、価格など）ごとに判定したい場合は「観点ごとにポジティブ・ネガティブを判定する（アスペクトベース感情分析）」を参照。

## 評価極性辞書で感情を判定し、効いた語を示す（否定と逆接の規則） {sentiment_lexicon}

学習済みモデルの判定は根拠が見えにくい。公開の評価極性辞書で文中の語のポジ・ネガを数え、否定と逆接の規則を加えて判定し、どの語が効いたかを示したい。

```python
!pip install -q fugashi==1.5.2 unidic-lite==1.0.8
```

```python
import re, urllib.request

# 日本語評価極性辞書 ver.1.0（東北大学 乾・岡崎研究室）。クレジットを明記すれば商用利用も可能。
# 用言編は 小林ら (2005)「意見抽出のための評価表現の収集」、名詞編は 東山ら (2008)「述語の選択選好性に着目した名詞評価極性の獲得」を引用する
BASE = "https://www.cl.ecei.tohoku.ac.jp/resources/sent_lex/"
fetch = lambda name: urllib.request.urlopen(BASE + name).read().decode("utf-8").splitlines()

lexicon = {}
# 名詞編: 語 \t 極性のタグ \t 判定の観点。タグが p（ポジ）と n（ネガ）のものだけを使う（e の中立と、?p?n などの曖昧なものは除く）
for line in fetch("pn.csv.m3.120408.trim"):
    f = line.split("\t")
    if len(f) >= 2 and f[1] in ("p", "n"):
        lexicon[f[0]] = 1 if f[1] == "p" else -1
n_noun = len(lexicon)
for line in fetch("wago.121808.pn"):             # 用言編: 「ポジ（評価）」などのタグ \t 形態素を空白で区切った表現
    tag, _, expr = line.partition("\t")
    expr = re.sub(r" (だ|です|の|な|と|に)$", "", expr).replace(" ", "")   # 「至便 です」は「至便」、「使い 難い」は「使い難い」で引く
    if expr:
        lexicon.setdefault(expr, 1 if tag.startswith("ポジ") else -1)   # 名詞編と重なる表現は名詞編の極性を優先する
print(f"名詞 {n_noun} 語 + 用言 {len(lexicon) - n_noun} 語 = {len(lexicon)} 語")
print({w: lexicon.get(w) for w in ["満足", "最悪", "美味しい", "悪い", "使い難い", "本当", "値段", "高い"]})
```

```python
from fugashi import Tagger

tagger = Tagger()
ADVERSATIVE_PARTICLES = {"が", "けど", "けれど", "けれども", "のに", "ものの"}
ADVERSATIVE_CONJ = {"しかし", "でも", "だが", "だけど", "けれど", "けれども", "ところが", "ただ"}

def lookup(toks, i):
    """位置 i から始まる最長の辞書の語（4 形態素まで）。最後の形態素は活用した形のほか基本形でも引く"""
    if toks[i].feature.pos1 in ("助詞", "助動詞", "補助記号"):
        return None
    for n in (4, 3, 2, 1):
        if i + n <= len(toks):
            head, last = "".join(t.surface for t in toks[i:i + n - 1]), toks[i + n - 1]
            for form in (last.surface, last.feature.orthBase, last.feature.lemma):
                if form and head + form in lexicon:
                    return head + form, n
    return None

def is_negation(t):   # 「ない」「ぬ」「ず」と、「良くない」「問題がない」の「ない」（形容詞「無い」）
    return (t.feature.pos1 == "助動詞" and t.feature.lemma in ("ない", "ぬ", "ず")) or (t.feature.pos1 == "形容詞" and t.feature.lemma == "無い")

def is_adversative(toks, i):
    t = toks[i]
    if t.feature.pos1 == "接続詞":
        return t.surface in ADVERSATIVE_CONJ
    if t.feature.pos2 == "接続助詞":
        return t.surface in ADVERSATIVE_PARTICLES
    # unidic-lite は「美味しいが」の「が」を格助詞と解析することがあるので、用言の直後の「が」も逆接とみなす
    return t.surface == "が" and i > 0 and toks[i - 1].feature.pos1 in ("動詞", "形容詞", "助動詞")

def analyze(text, negation=True, adversative=True):
    toks, hits, i = list(tagger(text)), [], 0
    while i < len(toks):
        found = lookup(toks, i)
        if found:
            word, n = found
            hits.append({"語": word, "極性": lexicon[word], "否定": 0, "重み": 1.0, "end": i + n - 1})
            i += n
            continue
        t = toks[i]
        if negation and hits and is_negation(t):
            # 直前の極性語との間が付属語（「は」「て」「わけが」など）だけなら反転する。「良くはない」「面白くないわけがない」
            between = toks[hits[-1]["end"] + 1:i]
            if all(b.feature.pos1 in ("助詞", "助動詞", "接尾辞") or b.feature.pos2 == "非自立可能" or b.feature.lemma in ("訳", "筈")
                   for b in between):
                hits[-1]["極性"] *= -1
                hits[-1]["否定"] += 1
        if adversative and is_adversative(toks, i):
            for h in hits:
                h["重み"] *= 0.5   # 逆接より前を半分にする（= 後ろを重くする）
        i += 1
    return sum(h["極性"] * h["重み"] for h in hits), hits

def explain(text):
    score, hits = analyze(text)
    label = "ポジ" if score > 0 else "ネガ" if score < 0 else "判定なし"
    why = "  ".join(f"{h['語']}{'（否定×%d）' % h['否定'] if h['否定'] else ''} {h['極性'] * h['重み']:+g}" for h in hits)
    print(f"{label:4} {score:+5.1f}  {text}\n{'':12}根拠: {why or '辞書の語なし'}")

for text in ["この映画は本当に素晴らしかった。もう一度観たい。", "最悪の接客で、二度と行かないと決めた。", "明日は月曜日です。",
             "期待していたほどではなかったが、悪くはない。", "面白くないわけがない。", "値段は高いけれど、品質には満足しています。",
             "料理は美味しいが、接客が悪い。", "めっちゃ嬉しい。"]:
    explain(text)
```

```python
import numpy as np
import pandas as pd

# WRIME Ver.2（宮内ら 2022 / Suzuki et al., LREC 2022, https://github.com/ids-cv/wrime）: SNS の投稿 35,000 件に、書き手本人と
# 読み手 3 人が感情極性（-2〜+2） を付けたもの。CC BY-NC-ND 4.0（非商用・改変禁止）
df = pd.read_csv("https://raw.githubusercontent.com/ids-cv/wrime/master/wrime-ver2.tsv", sep="\t")
df["readers"] = df[[f"Reader{i}_Sentiment" for i in (1, 2, 3)]].mean(axis=1)   # 読み手 3 人の平均（実数）
test = df[(df["Train/Dev/Test"] == "test") & (df["readers"] != 0)].reset_index(drop=True)   # 平均が 0（中立）の投稿は除く
y = np.where(test["readers"] > 0, "positive", "negative")
print(f"評価: {len(test)} 件（書き手 {test['UserID'].nunique()} 人）ポジの割合 {(y == 'positive').mean():.3f}")

scores, rows = {}, {}
for name, kw in [("辞書だけ", dict(negation=False, adversative=False)), ("+ 否定で反転", dict(adversative=False)), ("+ 否定 + 逆接", {})]:
    s = np.array([analyze(t, **kw)[0] for t in test["Sentence"]])
    c = s != 0   # 辞書の語がない（または打ち消し合った）文は判定しない
    scores[name] = s
    rows[name] = {"判定できた割合": c.mean(), "判定できた文の正解率": (np.where(s > 0, "positive", "negative") == y)[c].mean()}
print(pd.DataFrame(rows).T.round(3))

# 規則を足して判定（ポジ / ネガ / 判定なし）が変わった文だけで比べる。判定なしは不正解と数える
correct = lambda s: np.where(s > 0, "positive", np.where(s < 0, "negative", "")) == y
for before, after in [("辞書だけ", "+ 否定で反転"), ("+ 否定で反転", "+ 否定 + 逆接")]:
    ch = np.sign(scores[before]) != np.sign(scores[after])
    print(f"{after}: 判定が変わった {ch.sum()} 件で、正解 {correct(scores[before])[ch].sum()} 件 → {correct(scores[after])[ch].sum()} 件")
```

```python
from transformers import pipeline

# この章の「日本語の感情分析（ポジネガ判定）をする」と同じ多言語モデル (Apache 2.0)。Colab の CPU で 5〜8 分程度
clf = pipeline("text-classification", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student")
order = np.argsort(test["Sentence"].str.len().to_numpy())   # 長さの近い文をまとめてパディングを減らす
out = clf(list(test["Sentence"].iloc[order]), top_k=None, truncation=True, batch_size=32)
model_pred = np.empty(len(test), dtype=object)
posneg = lambda rs: max((r for r in rs if r["label"] != "neutral"), key=lambda r: r["score"])["label"]   # neutral を除き、ポジとネガの高いほう
model_pred[order] = [posneg(rs) for rs in out]

lex = scores["+ 否定 + 逆接"]
covered = lex != 0
lex_pred = np.where(lex > 0, "positive", "negative")
acc = lambda p, m=slice(None): (p == y)[m].mean()
print(f"モデル        : 全体 {acc(model_pred):.3f}   辞書が判定できた {covered.sum()} 件で {acc(model_pred, covered):.3f}")
print(f"辞書 + 規則   :                辞書が判定できた {covered.sum()} 件で {acc(lex_pred, covered):.3f}")
print(f"辞書 → モデル : 全体 {acc(np.where(covered, lex_pred, model_pred)):.3f}（辞書で判定できない文だけモデルを使う）")

# 辞書とモデルの正解率の差（判定できた文）の 95% 信頼区間。同じ人の投稿は似ているので、書き手を単位にリサンプリングする
rng = np.random.default_rng(0)
users = test["UserID"].to_numpy()
rows_of = {u: np.flatnonzero((users == u) & covered) for u in np.unique(users)}
diff = [acc(lex_pred, ix) - acc(model_pred, ix)
        for ix in (np.concatenate([rows_of[u] for u in rng.choice(list(rows_of), len(rows_of))]) for _ in range(1000))]
print(f"差（辞書 - モデル）= {acc(lex_pred, covered) - acc(model_pred, covered):+.3f}  95% CI {np.percentile(diff, 2.5):+.3f}〜{np.percentile(diff, 97.5):+.3f}")
```

```python
from collections import Counter

# 効いた語を評価データ全体で集計する: 語の向き（否定の反転後）が、投稿の正解と逆だった割合の高い語
agree, disagree = Counter(), Counter()
for text, gold, s in zip(test["Sentence"], y, lex):
    for h in analyze(text)[1] if s != 0 else []:
        (agree if (h["極性"] > 0) == (gold == "positive") else disagree)[h["語"]] += 1
stat = pd.DataFrame({"正解と同じ向き": agree, "逆向き": disagree}).fillna(0).astype(int)
stat["逆向きの割合"] = (stat["逆向き"] / stat.sum(axis=1)).round(2)
stat["辞書の極性"] = [lexicon[w] for w in stat.index]
print(stat[stat[["正解と同じ向き", "逆向き"]].sum(axis=1) >= 15].sort_values("逆向きの割合", ascending=False).head(8))

# 判定できなかった投稿によく出る内容語（辞書にない語の候補）
miss = Counter(t.feature.orthBase for text in test["Sentence"][~covered] for t in tagger(text)
               if t.feature.pos1 in ("名詞", "形容詞", "動詞") and t.feature.pos2 not in ("数詞", "非自立可能") and t.feature.orthBase and len(t.surface) > 1)
print("判定できなかった投稿に多い語:", [w for w, _ in miss.most_common(15)])
```

```python
# 弱点の例（自作の文）。モデルの判定（上と同じく neutral を除いたポジとネガの高いほう）と並べる
for text in ["素晴らしい対応ですね、2 時間も待たされるなんて。", "このラーメン、マジで神ってる。", "エモい曲で泣いた。",
             "バッテリーの持ちが短い。", "値段が高い。", "値段が安い。", "評価が高い。"]:
    explain(text)
    print(f"{'':12}モデル: {posneg(clf(text, top_k=None))}")

# 辞書は書き換えるだけで直せる（分野の語を足す、誤りの多い語を外す）
lexicon.update({"神ってる": 1, "エモい": 1})
explain("このラーメン、マジで神ってる。")
```

- 辞書の判定は、どの語がどちら向きに効いたかをそのまま示せる。評価データ全体で集計すると、正解と逆向きに働きやすい語が分かる。WRIME では「目茶」（「めっちゃ」は語彙素で引くとこれになり、辞書ではネガなので、「めっちゃ嬉しい。」は「嬉しい」と打ち消し合って判定なしになる）、「大丈夫」「結構」「明日」（いずれもポジ）などで、強調の副詞や、文脈で向きの決まらない語が極性語として数えられている。こうした語を辞書から外したり、分野の語を足したり（最後のセル）するのは、モデルの再学習より手軽である。学習済みモデルの根拠を予測のあとから近似して見る方法は、テキスト分類の章の「個々の予測の根拠を可視化する (LIME)」を参照。辞書では、根拠が判定の仕組みそのものである点が違う。
- WRIME Ver.2 のテスト（読み手 3 人の平均が中立でない 2,223 件）で、スコアが 0 でなく判定できた文は 69.9%、その 1,553 件の正解率は辞書 + 規則が 0.759、モデルが 0.740 だった。差 +0.019 の書き手単位の 95% 信頼区間は -0.007〜+0.057 で 0 をまたぎ、テストの書き手は 10 人しかないので、どちらが上とは言えない。判定できない文だけモデルに任せると、全体の正解率はモデルだけの 0.728 から 0.741 になった。
- 否定の反転で判定が変わった 146 件では正解が 48 件から 65 件に、逆接の規則で判定が変わった 56 件では 4 件から 31 件に増えた。逆接の規則では、判定できた割合も 68.4% から 69.9% に増えた（ポジとネガの語が打ち消し合っていた文に判定が付く）。ただし規則は直前の極性語しか見ない簡単なもので、「期待していたほどではなかった」の「期待」の反転のように偶然合うものも含む。従属節の否定や否定の作用域は扱えない。また、否定は極性を完全に反転させるとは限らず、弱めるだけのことも多い（「悪くはない」は「良い」と同じ強さではなく、弱いポジ。教科書 2-1 の脚注も参照）。ここでは簡単のため ±1 をそのまま反転させている。否定の扱いは意味解析の章の「否定・モダリティ・時制を取り出す」を参照。
- 皮肉（「素晴らしい対応ですね、2 時間も待たされるなんて。」）はポジの語だけを数えて誤る。「神ってる」「エモい」のような新しい語は辞書になく（辞書は 2000 年代の研究（小林ら 2005、東山ら 2008）で作られたもの）、「高い」「安い」「短い」のように対象によって極性が変わる語は入っていない。「値段」は名詞としてネガなので、「値段が安い。」もネガになる。モデルも皮肉は誤り、「バッテリーの持ちが短い。」「値段が高い。」もポジとした。新しい語の文にもモデルは判定を返したが、「エモい曲で泣いた。」はネガだった。
- 形態素解析は unidic-lite (UniDic) だが、辞書の用言編は IPAdic の分割で書かれているので、複数の形態素からなる表現は表層を連結して引いている。分割の違いで引けない表現が残る。
- 日本語評価極性辞書（用言編 約 5 千、名詞編 約 8 千 5 百の表現）は東北大学 乾・岡崎研究室の作成で、クレジットを明記すれば商用利用も可能（用言編は小林ら 2005、名詞編は東山ら 2008 を引用する）。配布元は研究室の旧サイトで、移転などで読めなくなったら、この辞書を JSON にして同梱したライブラリ oseti（MIT ライセンス。否定の反転はするが逆接の重み付けはなく、形態素解析に MeCab を使う）から取り出せる。WRIME は CC BY-NC-ND 4.0（非商用・改変禁止）で、ここでは評価にだけ使った。モデルは Apache 2.0。

## 二重否定・婉曲表現・皮肉を含むレビューの極性を判定する {implicit_sentiment_ja gpu}

「悪くない」「お値段なり」「素晴らしい接客ですね、1 時間も放置されるなんて」のように、表面上の評価語と書き手の意図が食い違うレビューの極性を判定したい。評価極性辞書と構文規則、学習済み感情分類モデル、および LLM の直接判定と意図・修辞解釈ステップ付き判定の 5 手法を 60 文で比べ、どの表現でどの手法が誤るかを確かめる。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
!pip install -q fugashi==1.5.2 unidic-lite==1.0.8
```

```python
import gc, re, time, urllib.request
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from fugashi import Tagger
from huggingface_hub import hf_hub_download
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# 4 種類の修辞現象 × 各 15 文 = 計 60 文（positive 30 文・negative 30 文）
DATA = [
    # 1. 直接表現 (15: positive 8, negative 7)
    ("直接表現", "positive", "料理がどれも美味しく、スタッフの対応も親切で大満足です。"),
    ("直接表現", "positive", "バッテリーの持ちが抜群に良く、毎日の通勤で重宝しています。"),
    ("直接表現", "positive", "駅からのアクセスが便利で、部屋も清潔で快適に過ごせました。"),
    ("直接表現", "positive", "操作が直感的で分かりやすく、初心者でもすぐに使いこなせます。"),
    ("直接表現", "positive", "梱包がとても丁寧で、注文の翌日に届いたので助かりました。"),
    ("直接表現", "positive", "素材の質感が上品で、着心地も軽くて素晴らしい仕上がりです。"),
    ("直接表現", "positive", "音質がクリアで迫力があり、この価格で買えるのはお得だと思います。"),
    ("直接表現", "positive", "説明が簡潔で要点を押さえており、非常に勉強になる一冊でした。"),
    ("直接表現", "negative", "接客の態度が横柄で、料理も冷めていてがっかりしました。"),
    ("直接表現", "negative", "購入して一週間で電源が入らなくなり、完全に不良品でした。"),
    ("直接表現", "negative", "部屋の壁が薄く、隣の話し声が夜中じゅう聞こえて眠れませんでした。"),
    ("直接表現", "negative", "画面の動作が重くて頻繁に固まるため、ストレスが溜まります。"),
    ("直接表現", "negative", "説明書の記述が不親切で、設定手順がまったく理解できません。"),
    ("直接表現", "negative", "値段が高い割にボリュームが少なく、正直損をした気分です。"),
    ("直接表現", "negative", "配送が予定より三日も遅れたうえ、連絡もなく不信感を覚えました。"),
    # 2. 二重否定・部分否定 (15: positive 7, negative 8)
    ("二重否定・部分否定", "positive", "派手さはないものの、味は決して悪くないと思います。"),
    ("二重否定・部分否定", "positive", "最初は戸惑いましたが、こういう素朴な雰囲気は嫌いじゃないです。"),
    ("二重否定・部分否定", "positive", "職人が手間をかけて作っているので、美味しくないわけがない。"),
    ("二重否定・部分否定", "positive", "デザインは地味ですが、機能面では文句のつけようがありません。"),
    ("二重否定・部分否定", "positive", "多少重さはあるけれど、この性能なら買わない手はないでしょう。"),
    ("二重否定・部分否定", "positive", "小さな店ですが、一度食べたらまた通わずにはいられない味です。"),
    ("二重否定・部分否定", "positive", "細部まで気配りが行き届いており、非の打ちどころがない宿でした。"),
    ("二重否定・部分否定", "negative", "値段を考えると、必ずしも満足できたとは言えません。"),
    ("二重否定・部分否定", "negative", "見た目は悪くないのですが、使いやすいとは言い難い設計です。"),
    ("二重否定・部分否定", "negative", "話題の新作ですが、誰にでもおすすめできるとは限りません。"),
    ("二重否定・部分否定", "negative", "対応自体は丁寧でしたが、結果が十分だったとは言い切れません。"),
    ("二重否定・部分否定", "negative", "景色は綺麗ですが、移動の不便さを考えると快適とは言い難いです。"),
    ("二重否定・部分否定", "negative", "使えないわけではないものの、快適さに欠けるというのが本音です。"),
    ("二重否定・部分否定", "negative", "批判するほどではないにせよ、褒められた出来ではありません。"),
    ("二重否定・部分否定", "negative", "決して不味くはないのですが、価格に見合うとはとても言えません。"),
    # 3. 婉曲表現・期待外れ (15: positive 7, negative 8)
    ("婉曲表現・期待外れ", "positive", "派手な演出はありませんが、丁寧な仕事ぶりで心地よく過ごせました。"),
    ("婉曲表現・期待外れ", "positive", "見た目は素朴そのものですが、出汁の旨味がしっかりしていて絶品です。"),
    ("婉曲表現・期待外れ", "positive", "決して安い価格ではないけれど、長く使える品質で納得しています。"),
    ("婉曲表現・期待外れ", "positive", "駅から少し歩きますが、その分だけ静かで落ち着ける良い環境です。"),
    ("婉曲表現・期待外れ", "positive", "小ぶりなサイズ感ですが、素材の良さが際立っていて気に入りました。"),
    ("婉曲表現・期待外れ", "positive", "最初は操作に迷いましたが、慣れると手放せない便利な道具になります。"),
    ("婉曲表現・期待外れ", "positive", "メニュー数は控えめながら、一皿ごとの完成度がとても高いお店です。"),
    ("婉曲表現・期待外れ", "negative", "良くも悪くもお値段なりでした。"),
    ("婉曲表現・期待外れ", "negative", "もう少し車内が静かだとよかったのですが。"),
    ("婉曲表現・期待外れ", "negative", "話題のお店なので一度行けば十分かなという印象です。"),
    ("婉曲表現・期待外れ", "negative", "悪くはないのですが、事前の期待ほどではありませんでした。"),
    ("婉曲表現・期待外れ", "negative", "内装の雰囲気だけは立派で、あとはご想像にお任せします。"),
    ("婉曲表現・期待外れ", "negative", "時間がたっぷり余っているときの暇つぶしにはちょうどいいかもしれません。"),
    ("婉曲表現・期待外れ", "negative", "特別な特徴は記憶に残らず、可もなく不可もなくといったところでした。"),
    ("婉曲表現・期待外れ", "negative", "説明が長くて丁寧ではありますが、肝心の解決策が見当たりませんでした。"),
    # 4. 皮肉・反語 (15: positive 8, negative 7)
    ("皮肉・反語", "positive", "本当に助かりました、予定より一時間も前倒しで修理していただけるなんて。"),
    ("皮肉・反語", "positive", "さすが老舗旅館ですね、細かな要望にも嫌な顔ひとつせず応じてくれました。"),
    ("皮肉・反語", "positive", "驚きの速さですね、深夜に注文した商品が翌朝八時には届いていました。"),
    ("皮肉・反語", "positive", "素晴らしい気配りです、雪の日に温かいお茶とタオルをすぐ出してくれました。"),
    ("皮肉・反語", "positive", "ここまで親身に相談に乗ってくれるとは、本当に頼りになる窓口です。"),
    ("皮肉・反語", "positive", "さすが評判通りの名店ですね、並ばずに焼きたてのパンが買えました。"),
    ("皮肉・反語", "positive", "期待以上のサポートでした、休日の問い合わせにも五分で解決策が届きましたから。"),
    ("皮肉・反語", "positive", "これほど静かで涼しいとは、真夏の避暑地として文句なしのホテルです。"),
    ("皮肉・反語", "negative", "素晴らしい接客ですね、予約したのに一時間も放置されるなんて。"),
    ("皮肉・反語", "negative", "さすがプロの仕事、見事な誤字とリンク切れのオンパレードですね。"),
    ("皮肉・反語", "negative", "最新鋭のアプリらしく、保存ボタンを押すたびに強制終了してくれます。"),
    ("皮肉・反語", "negative", "とても親切な説明書ですね、肝心の初期設定の手順が一行も書いていないとは。"),
    ("皮肉・反語", "negative", "五回も再起動させてくれるとは、実に優秀で手のかかるソフトですね。"),
    ("皮肉・反語", "negative", "さすがの高級店ですね、注文から四十分待ってもお水すら出てこないとは。"),
    ("皮肉・反語", "negative", "丁寧な梱包に感動しました、外箱の角が全部つぶれて届きましたから。"),
]
df = pd.DataFrame(DATA, columns=["category", "gold", "text"])
CATEGORIES = ["直接表現", "二重否定・部分否定", "婉曲表現・期待外れ", "皮肉・反語"]
print(pd.crosstab(df["category"], df["gold"]).loc[CATEGORIES].to_string())
```

```python
# 手法 1・2: 東北大学・日本語評価極性辞書 + 否定反転 / 構文パターン規則
BASE = "https://www.cl.ecei.tohoku.ac.jp/resources/sent_lex/"
fetch = lambda fname: urllib.request.urlopen(BASE + fname).read().decode("utf-8").splitlines()
lexicon = {}
for line in fetch("pn.csv.m3.120408.trim"):
    f = line.split("\t")
    if len(f) >= 2 and f[1] in ("p", "n"):
        lexicon[f[0]] = 1 if f[1] == "p" else -1
for line in fetch("wago.121808.pn"):
    tag, _, expr = line.partition("\t")
    expr = re.sub(r" (だ|です|の|な|と|に)$", "", expr).replace(" ", "")
    if expr:
        lexicon.setdefault(expr, 1 if tag.startswith("ポジ") else -1)

tagger = Tagger()
ADVERSATIVE_PARTICLES = {"が", "けど", "けれど", "けれども", "のに", "ものの", "ながら"}
ADVERSATIVE_CONJ = {"しかし", "でも", "だが", "だけど", "けれど", "けれども", "ところが", "ただ"}

def lookup(toks, i):
    if toks[i].feature.pos1 in ("助詞", "助動詞", "補助記号"):
        return None
    for n in (4, 3, 2, 1):
        if i + n <= len(toks):
            head, last = "".join(t.surface for t in toks[i:i + n - 1]), toks[i + n - 1]
            for form in (last.surface, last.feature.orthBase, last.feature.lemma):
                if form and head + form in lexicon:
                    return head + form, n
    return None

def is_negation(t):
    return (t.feature.pos1 == "助動詞" and t.feature.lemma in ("ない", "ぬ", "ず")) or (
        t.feature.pos1 == "形容詞" and t.feature.lemma == "無い"
    )

def is_adversative(toks, i):
    t = toks[i]
    if t.feature.pos1 == "接続詞":
        return t.surface in ADVERSATIVE_CONJ
    if t.feature.pos2 == "接続助詞":
        return t.surface in ADVERSATIVE_PARTICLES
    return t.surface == "が" and i > 0 and toks[i - 1].feature.pos1 in ("動詞", "形容詞", "助動詞")

def lexicon_score(text, adv_weight=0.5):
    toks, hits, i = list(tagger(text)), [], 0
    while i < len(toks):
        found = lookup(toks, i)
        if found:
            word, n = found
            hits.append({"極性": lexicon[word], "重み": 1.0, "end": i + n - 1})
            i += n
            continue
        if hits and is_negation(toks[i]):
            between = toks[hits[-1]["end"] + 1:i]
            if all(b.feature.pos1 in ("助詞", "助動詞", "接尾辞") or b.feature.pos2 == "非自立可能" or b.feature.lemma in ("訳", "筈")
                   for b in between):
                hits[-1]["極性"] *= -1
        if is_adversative(toks, i):
            for h in hits:
                h["重み"] *= adv_weight
        i += 1
    return sum(h["極性"] * h["重み"] for h in hits)

# 手法 2 で追加する構文・慣用表現パターン
LITOTES_POS = [
    r"悪く(は|も)?ない", r"嫌い(じゃ|では)ない", r"ないわけが?ない",
    r"買わない手はない", r"ずにはいられない",
    r"非の打ちどころがない", r"文句なし", r"手放せない",
]
PARTIAL_NEG = [
    r"とは(言い難い|言えない|言えません|限らない|限りません|言い切れない|言い切れません|とても言えない)",
    r"(ほど|わけ)(では|じゃ)(ない|ありません)",
    r"見合うとは.{0,4}言え",
]
COUNTERFACTUAL = [r"(だと|れば|たら)(もっと)?よかった"]
DISMISSIVE = [
    r"(お)?値段なり", r"一度.{0,4}(行けば|見れば)?十分",
    r"可もなく不可もなく", r"ご想像にお任せ|察してください",
]

def predict_lexicon(text):
    s = lexicon_score(text, adv_weight=0.5)
    return "positive" if s > 0 else "negative" if s < 0 else "neutral"

def predict_pattern(text):
    s = lexicon_score(text, adv_weight=0.25)
    if any(re.search(p, text) for p in PARTIAL_NEG + COUNTERFACTUAL + DISMISSIVE):
        s = min(s, 0.0) - 2.0      # 部分否定・反実仮想の後悔・見切り表現で否定側へ反転
    elif any(re.search(p, text) for p in LITOTES_POS):
        s += 2.0                   # 二重否定による控えめな肯定
    return "positive" if s > 0 else "negative" if s < 0 else "neutral"

preds = {
    "1. 評価極性辞書 + 否定反転": np.array([predict_lexicon(t) for t in df["text"]]),
    "2. 辞書 + 構文パターン規則": np.array([predict_pattern(t) for t in df["text"]]),
}
print(f"辞書語彙数: {len(lexicon)} 語 | 判定不能件数: 手法 1 = {(preds['1. 評価極性辞書 + 否定反転'] == 'neutral').sum()} 件, "
      f"手法 2 = {(preds['2. 辞書 + 構文パターン規則'] == 'neutral').sum()} 件")
```

```python
# 手法 3: 学習済み感情分類モデル（DistilBERT 多言語版, Apache 2.0）
device_idx = 0 if torch.cuda.is_available() else -1
clf = pipeline("text-classification", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student", device=device_idx)
posneg = lambda rs: max((r for r in rs if r["label"] != "neutral"), key=lambda r: r["score"])["label"]
preds["3. 学習済み感情分類モデル"] = np.array([posneg(rs) for rs in clf(df["text"].tolist(), top_k=None, truncation=True, batch_size=16)])
del clf
gc.collect(); torch.cuda.empty_cache()

# 手法 4・5: ローカル LLM (sarashina2.2-3b-instruct-v0.1, MIT License)
def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    # transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
    # 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま。大規模言語モデルの章の「オープンな LLM とチャットする（チャットテンプレート）」を参照）
    sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
    tokenizer.backend_tokenizer.model = models.Unigram(
        [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

if not torch.cuda.is_available():
    raise RuntimeError("GPU が利用できません")
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere 以降。T4 では float16 を使う
DTYPE = torch.bfloat16 if BF16 else torch.float16
LLM_NAME = "sbintuitions/sarashina2.2-3b-instruct-v0.1"
tok = load_tokenizer(LLM_NAME)
model = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=DTYPE, device_map="auto").eval()
POS_NEG_IDS = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ("positive", "negative")]

@torch.no_grad()
def next_polarity(messages_list, bs=15):
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, POS_NEG_IDS]
        out.extend(["positive" if p == 0 else "negative" for p in logits.argmax(-1).tolist()])
    return np.array(out)

@torch.no_grad()
def generate_analyses(messages_list, bs=15, max_new_tokens=96):
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return out

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
direct_msgs = [[{"role": "user", "content":
    f"次の日本語レビューの書き手の感情極性を判定し、positive または negative の 1 語のみで答えてください。\n\nレビュー: {t}"}]
    for t in df["text"]]
preds["4. LLM（直接判定）"] = next_polarity(direct_msgs)
t_direct = time.time() - t0

t1 = time.time()
step1_msgs = [[{"role": "user", "content":
    "次の日本語レビューについて、書き手の本心が肯定的 (positive) か否定的 (negative) かを分析してください。\n"
    "確認する観点: (1) 二重否定や部分否定（「悪くない」「満足とは言えない」「言い難い」）、"
    "(2) 仮定・後悔（「〜だとよかった」）、譲歩（「派手さはないが〜」）、遠回しな見切り（「お値段なり」「一度行けば十分」）、"
    "(3) 表面的な褒め言葉（「素晴らしい」「さすが」）と後ろの事実が食い違う皮肉。\n"
    f"1〜2 文で簡潔に理由を分析し、最後に「判定: positive」または「判定: negative」と書いてください。\n\nレビュー: {t}"}]
    for t in df["text"]]
analyses = generate_analyses(step1_msgs)
step2_msgs = [
    m + [{"role": "assistant", "content": a},
         {"role": "user", "content": "上記の分析を踏まえ、最終的な極性を positive または negative の 1 語のみで答えてください。"}]
    for m, a in zip(step1_msgs, analyses)
]
preds["5. LLM（意図・修辞解釈ステップ付き）"] = next_polarity(step2_msgs)
t_prag = time.time() - t1

print(f"推論時間: LLM（直接判定）{t_direct:.1f} 秒 / LLM（意図・修辞解釈ステップ付き）{t_prag:.1f} 秒 | "
      f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
del model
gc.collect(); torch.cuda.empty_cache()
```

```python
# 全体精度（95% 信頼区間）・Macro-F1・カテゴリ別正解率・統計的比較の集計
y = df["gold"].to_numpy()
cats = df["category"].to_numpy()
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(y), (2000, len(y)))

def metric_ci(fn, p):
    val = fn(y, p)
    bs = [fn(y[ix], p[ix]) for ix in boot_idx]
    return f"{val:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"

macro_f1 = lambda g, p: f1_score(g, p, labels=["positive", "negative"], average="macro", zero_division=0)

rows = []
for mname, p in preds.items():
    row = {
        "手法": mname,
        "正解率 (95% CI)": metric_ci(accuracy_score, p),
        "Macro-F1 (95% CI)": metric_ci(macro_f1, p),
        "判定不能": int((p == "neutral").sum()),
    }
    for c in CATEGORIES:
        row[c] = round(float(accuracy_score(y[cats == c], p[cats == c])), 3)
    rows.append(row)

pd.set_option("display.width", 220); pd.set_option("display.unicode.east_asian_width", True)
print("--- 5 手法の性能比較（N=60、各カテゴリ 15 文）---")
print(pd.DataFrame(rows).to_string(index=False))

print("\n--- 手法間の精度差（対応のあるブートストラップ 95% CI と McNemar 正確検定）---")
pairs_cmp = [
    ("2. 辞書 + 構文パターン規則", "1. 評価極性辞書 + 否定反転"),
    ("4. LLM（直接判定）", "3. 学習済み感情分類モデル"),
    ("5. LLM（意図・修辞解釈ステップ付き）", "4. LLM（直接判定）"),
    ("5. LLM（意図・修辞解釈ステップ付き）", "2. 辞書 + 構文パターン規則"),
]
for a_name, b_name in pairs_cmp:
    ca, cb = (preds[a_name] == y).astype(float), (preds[b_name] == y).astype(float)
    d = ca[boot_idx].mean(1) - cb[boot_idx].mean(1)
    only_a = int(((ca == 1) & (cb == 0)).sum())
    only_b = int(((ca == 0) & (cb == 1)).sum())
    pval = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if (only_a + only_b) > 0 else 1.0
    print(f"  {a_name} − {b_name}: {(ca.mean() - cb.mean()) * 100:+5.1f} ポイント "
          f"[{np.percentile(d, 2.5) * 100:+5.1f}, {np.percentile(d, 97.5) * 100:+5.1f}] | "
          f"勝敗 {only_a}:{only_b} (McNemar p={pval:.4f})")
```

```python
# 代表的な救済例と残存誤りの確認
p1 = preds["1. 評価極性辞書 + 否定反転"]
p2 = preds["2. 辞書 + 構文パターン規則"]
p3 = preds["3. 学習済み感情分類モデル"]
p4 = preds["4. LLM（直接判定）"]
p5 = preds["5. LLM（意図・修辞解釈ステップ付き）"]

print("--- 辞書・分類モデル・直接 LLM が誤り、意図解釈付き LLM で救済された代表例 ---")
rescued = [i for i in range(len(df)) if p5[i] == y[i] and (p4[i] != y[i] or (p2[i] != y[i] and p3[i] != y[i]))]
shown_cats = set()
for i in rescued:
    c = df.loc[i, "category"]
    if c in shown_cats and p4[i] == y[i]:
        continue
    shown_cats.add(c)
    print(f"[{i:02d}][{c}][正解={y[i]}] 辞書={p1[i]} / 規則={p2[i]} / BERT={p3[i]} / 直接={p4[i]} / 解釈={p5[i]}")
    print(f"  文: {df.loc[i, 'text']}")
    print(f"  解釈出力: {analyses[i].replace(chr(10), ' ')[:140]}")

print("\n--- 意図解釈付き LLM でも誤った例 ---")
for i in range(len(df)):
    if p5[i] != y[i]:
        print(f"[{i:02d}][{df.loc[i, 'category']}][正解={y[i]}] 直接={p4[i]} / 解釈={p5[i]} | {df.loc[i, 'text']}")
        print(f"  解釈出力: {analyses[i].replace(chr(10), ' ')[:140]}")
```

- 全体性能とカテゴリ別傾向（N=60、各カテゴリ 15 文、カッコ内は 2,000 回ブートストラップによる 95% 信頼区間）: `1. 評価極性辞書 + 否定反転` は正解率 0.600 [0.483, 0.717]・Macro-F1 0.571 [0.438, 0.685] で、ポジとネガの語が打ち消し合ってスコアが 0 になる判定不能が 60 文全体で 7 件生じた（直接表現 0.733、二重否定・部分否定 0.533、婉曲表現・期待外れ 0.600、皮肉・反語 0.533）。なお「皮肉・反語」の 15 文のうち positive の 8 文は、「さすが老舗旅館ですね、…」のように皮肉に見える形をとった本心の称賛（対照用の文）で、本当の皮肉は negative の 7 文だけである。カテゴリの正解率は両方を混ぜた値なので、皮肉の検出精度としては読めない（LLM の 2 手法では、誤りはすべて皮肉の 7 文の側にあり、直接判定は 7 文中 5 文、意図解釈付きは 7 文中 6 文が正解）。一方、多言語の `3. 学習済み感情分類モデル` (`lxyuan/distilbert-base-multilingual-cased-sentiments-student`) は直接表現で 0.933 と高精度なものの、二重否定・部分否定では表面の肯定語・否定語に引っ張られて 0.267（偶然の 0.5 以下）へ大きく落ち込み、全体正解率 0.633 [0.517, 0.750]・Macro-F1 0.633 [0.500, 0.748] にとどまった。
- 構文・慣用表現パターンの効果: `2. 辞書 + 構文パターン規則` は、部分否定（「とは言い難い」「とは言えない」「とは限らない」「とは言い切れません」「ほどではない」）、反実仮想の後悔（「〜だとよかった」）、見切り表現（「お値段なり」「一度行けば十分」「可もなく不可もなく」）、控えめな肯定（「悪くない」「嫌いじゃない」「ないわけがない」）を補うことで、二重否定・部分否定が 0.533 → 1.000、婉曲表現・期待外れが 0.600 → 0.867 へ向上した。全体の正解率は 0.783 [0.667, 0.883] (Macro-F1 0.808 [0.701, 0.898]) で、手法 1 との差は +18.3 ポイント [+10.0, +28.3]（McNemar 検定 勝敗 11:0, p=0.0010）だった。ただし世界知識や事実の矛盾を要する皮肉・反語は 0.533 のまま動かなかった。
- **注意: この規則は評価に使った 60 文を見ながら書いたもので、上の数値は同じ文での当てはまり（標本内の上限）にすぎない。** 規則の多くは 60 文中の特定の 1 文にしか当たらない（「買わない手はない」「見合うとは言え」「お値段なり」「ご想像にお任せ」など）。さらに手法 2 は逆接の重みも 0.5 から 0.25 に変えているので、差は規則だけの効果でもない（手法 1 の名前は「否定反転」だが、逆接の後ろを重くする規則（重み 0.5）も入っている）。未知の文への効果を測るには、規則を作る文と評価する文を分ける（現象ごとに文を別に用意する）。
- LLM の直接判定と 2 段階意図解釈: `sbintuitions/sarashina2.2-3b-instruct-v0.1` の次トークン確率による `4. LLM（直接判定）` は 1.4 秒（Colab の T4）で全体正解率 0.917 [0.833, 0.983]・Macro-F1 0.916 [0.833, 0.983] を達成し、`3. 学習済み感情分類モデル` を +28.3 ポイント [+15.0, +41.7]（勝敗 19:2, p=0.0002）上回った。さらに 1 段目で意図や修辞の解釈を書かせ、その履歴を付けて 2 段目で判定する `5. LLM（意図・修辞解釈ステップ付き）` は 26.4 秒（GPU メモリ最大 7.38 GB）で正解率 0.967 [0.917, 1.000]・Macro-F1 0.967 [0.916, 1.000] に到達し、直接判定を +5.0 ポイント [+0.0, +11.7]（勝敗 3:0, p=0.2500）、`2. 辞書 + 構文パターン規則` を +18.3 ポイント [+8.3, +28.3]（勝敗 11:0, p=0.0010）上回った。なお `4` と `5` の差は 60 文では 3 件差のため McNemar 検定では有意水準に達しない。
- **注意: 1 段目のプロンプトに挙げた例（「悪くない」「満足とは言えない」「お値段なり」「一度行けば十分」「さすが」など）は、60 文の中の表現そのものである。** 下の救済例 `[37]` `[39]` はプロンプトに名指しした表現で、手法 5 の改善が「修辞を言語化させた効果」なのか「答えのヒントを与えた効果」なのかは区別できない。手法の効果を確かめるには、プロンプトの例を評価データにない表現に替えるか、プロンプト作りに使っていない文で評価する。
- 救済例と残った失敗例: `[37]`（「良くも悪くもお値段なりでした。」）、`[39]`（「話題のお店なので一度行けば十分かなという印象です。」）、`[57]`（「五回も再起動させてくれるとは、実に優秀で手のかかるソフトですね。」）では、直接判定の LLM が表面語に引かれて positive と誤ったのに対し、意図解釈ステップを通すと negative に変わった。ただし出力を見ると、1 段目はプロンプトの「最後に判定を書く」という指示を守らず、どの例でも先頭に「判定: negative」と書いてから理由（「一度行けば十分」は否定的な評価を示唆する、など）を述べている。つまり「言語化してから判定した」のではなく、結論が先に出て理由は後付けになっている。効いているのは、解釈用のプロンプト（上の注意書きのとおり、評価文の表現を例に含む）で判定し直したことのほうだと考えられる。一方で 3B モデルでも `[42]`（「時間がたっぷり余っているときの暇つぶしにはちょうどいいかもしれません。」）と `[59]`（「丁寧な梱包に感動しました、外箱の角が全部つぶれて届きましたから。」）の 2 件は誤った。`[59]` の 1 段目は、角のつぶれを「問題点」として挙げながら、先頭では positive と判定している（出力は 140 字で切っている）。
- レビュー分析では全体の正解率だけを見ると「直接表現がほとんどのデータ」で過大評価しやすく、二重否定・婉曲・皮肉を個別に落としていることに気づけない。少なくとも 4 現象を分けてカテゴリ別正解率を測ると、学習済み小規模分類器や辞書がどの現象で破綻するかが見える。
- 計算コストを抑えつつ精度を上げる構成としては、まず `LLM（直接判定）`（次トークン確率による 1 順伝播）で処理し、表面語の極性と文脈が衝突しやすい長文・逆接文や低確信度の文だけ 2 段階の意図・修辞解釈ステップへ回すハイブリッド運用が考えられる（このレシピでは試していない。手法 2 の規則は 60 文を見て書いたものなので、第 1 段には使わない）。
- 3B クラスの小型 LLM は、`[59]` のように悪い点に気づいていながら、表面の肯定語に引かれて肯定と判定してしまうことがある。皮肉の検出精度が業務上クリティカルな場合は、より大きなモデルや API モデルによる再判定、あるいは「良い点と悪い点を別々に抜き出させてから総合判定する」プロンプトを組み合わせる。
- ここで用いた 60 文は現象ごとの挙動を確かめる小規模な診断セットであり、実運用では自社ドメイン（宿泊、EC、アプリレビューなど）で注釈した数百〜数千件の評価セットで再現性を検証する。また、東北大学の評価極性辞書（クレジット明記で商用利用可）と `sarashina2.2-3b-instruct-v0.1` (MIT License)・多言語 DistilBERT (Apache 2.0) はいずれも商用利用可能な条件で公開されている。
- 基本的な学習済みモデル・評価極性辞書の実装と WRIME での検証は、この章の「日本語の感情分析（ポジネガ判定）をする」および「評価極性辞書で感情を判定し、効いた語を示す（否定と逆接の規則）」を参照。
- 1 文の中にポジティブな観点とネガティブな観点が同居する表現の扱いは、この章の「観点ごとにポジティブ・ネガティブを判定する（アスペクトベース感情分析）」を参照。
- 従属節を含む否定の作用域やモダリティの形式的な解析は、意味解析の章の「否定・モダリティ・時制を取り出す」を参照。
- 信頼区間と McNemar 正確検定の詳細は、評価指標と統計的検定の章の「ブートストラップ法で評価値の信頼区間を求める」および「2 つのシステムの差が有意かどうかを検定する」を参照。
- `sarashina2.2` のトークナイザー Unigram 復元と次トークン確率による分類は、大規模言語モデルの章の「オープンな LLM とチャットする（チャットテンプレート）」および「選択肢の尤度を比べて LLM に分類させる」を参照。

## 喜び・悲しみ・怒りなど 8 種類の感情の強さを推定する (WRIME) {emotion_ja}

ポジティブかネガティブかだけでなく、投稿に表れた喜び・悲しみ・怒りなどの感情を、種類ごとに強さとして推定したい。書き手本人と読み手とで感じ方がどう違うかも見る。

```python
!pip install -q fugashi unidic-lite   # 後半で使う BERT の日本語トークナイザーに必要
```

```python
import numpy as np
import pandas as pd

# WRIME Ver.1（梶原ら, NAACL 2021, https://github.com/ids-cv/wrime）: SNS の投稿 43,200 件に、Plutchik の 8 感情の強度
# （0:無 1:弱 2:中 3:強）を書き手本人 1 人と読み手 3 人が付けたもの。CC BY-NC-ND 4.0（非商用・改変禁止）
url = "https://raw.githubusercontent.com/ids-cv/wrime/master/wrime-ver1.tsv"
df = pd.read_csv(url, sep="\t")
EMO = ["Joy", "Sadness", "Anticipation", "Surprise", "Anger", "Fear", "Disgust", "Trust"]
JA = ["喜び", "悲しみ", "期待", "驚き", "怒り", "恐れ", "嫌悪", "信頼"]
W = [f"Writer_{e}" for e in EMO]   # 書き手（主観）
# 読み手（客観）は 3 人の強度の平均（実数）。TSV の「Avg. Readers_*」列は平均を四捨五入した整数なので使わない
for e in EMO:
    df[f"Readers_{e}"] = df[[f"Reader{i}_{e}" for i in (1, 2, 3)]].mean(axis=1)
R = [f"Readers_{e}" for e in EMO]
train, test = df[df["Train/Dev/Test"] == "train"], df[df["Train/Dev/Test"] == "test"]
print(len(df), "件", df["Train/Dev/Test"].value_counts().to_dict())
print("書き手の人数:", df.groupby("Train/Dev/Test")["UserID"].nunique().to_dict(),
      " 学習とテストで書き手が重ならない:", set(train["UserID"]).isdisjoint(test["UserID"]))

def mean_over_readers(f):   # 読み手 3 人（または 3 組）について平均する
    return lambda e: np.mean([f(e, i) for i in (1, 2, 3)])

pd.DataFrame({
    "書き手 ≥1 の割合": [(df[f"Writer_{e}"] >= 1).mean() for e in EMO],
    "読み手 1 人 ≥1 の割合": [mean_over_readers(lambda e, i: (df[f"Reader{i}_{e}"] >= 1).mean())(e) for e in EMO],
    "書き手と読み手 1 人の相関": [mean_over_readers(lambda e, i: df[f"Writer_{e}"].corr(df[f"Reader{i}_{e}"]))(e) for e in EMO],
    "読み手どうしの相関": [mean_over_readers(lambda e, i: df[f"Reader{i}_{e}"].corr(df[f"Reader{i % 3 + 1}_{e}"]))(e) for e in EMO],
}, index=JA).round(3)
```

```python
# 書き手は強い感情 (3) を付けたのに、読み手 3 人が全員 0 を付けた投稿
# 本文の出典: WRIME Ver.1（梶原ら, NAACL 2021, https://github.com/ids-cv/wrime）、
# CC BY-NC-ND 4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/)。先頭 60 字の抜粋
for e, ja in [("Anger", "怒り"), ("Trust", "信頼")]:
    strong = df[df[f"Writer_{e}"] == 3]
    hit = strong[(strong[[f"Reader{i}_{e}" for i in (1, 2, 3)]] == 0).all(axis=1)]
    print(f"{ja}: 書き手が 3 を付けた {len(strong)} 件のうち、読み手 3 人とも 0 は {len(hit)} 件")
    for s in hit["Sentence"].sample(2, random_state=0):
        print("   ", s[:60])
```

```python
from sentence_transformers import SentenceTransformer

# 学習データ 40,000 件から 10,000 件を使う。Colab の CPU で埋め込みの計算に約 3〜5 分
sub = train.sample(10000, random_state=0)
embedder = SentenceTransformer("intfloat/multilingual-e5-small")
encode = lambda texts: embedder.encode(["query: " + t for t in texts], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
X_train, X_test = encode(sub["Sentence"].tolist()), encode(test["Sentence"].tolist())
print(X_train.shape, X_test.shape)
```

```python
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score

# 8 感情の強度をまとめて回帰する（出力 8 次元のリッジ回帰。正則化の強さは学習データ内の一個抜き交差検証で選ぶ）
alphas = [0.1, 0.3, 1, 3, 10]
ridge_w = RidgeCV(alphas=alphas).fit(X_train, sub[W])   # 書き手の強度を予測
ridge_r = RidgeCV(alphas=alphas).fit(X_train, sub[R])   # 読み手 3 人の平均強度を予測
pred_emb = {"書き手": ridge_w.predict(X_test), "読み手": ridge_r.predict(X_test)}

def evaluate(pred):
    """感情ごとに、強度との相関 r と、「強度 ≥1（その感情あり）」を当てる ROC-AUC を求める"""
    rows = []
    for who, cols in [("書き手", W), ("読み手", R)]:
        for i, ja in enumerate(JA):
            y = test[cols[i]].to_numpy()
            rows.append({"感情": ja, "立場": who, "正例数": int((y >= 1).sum()),
                         "相関 r": np.corrcoef(y, pred[who][:, i])[0, 1], "AUC": roc_auc_score(y >= 1, pred[who][:, i])})
    return pd.DataFrame(rows).pivot(index="感情", columns="立場").loc[JA]

res_emb = evaluate(pred_emb)
res_emb.round(3)
```

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# WRIME Ver.1 (NC-ND) の train で、書き手 8 + 読み手 3 人の平均 8 の計 16 個の強度を回帰するよう学習した BERT。
# モデルカードの表示は CC BY-SA 3.0
name = "patrickramos/bert-base-japanese-v2-wrime-fine-tune"
tokenizer = AutoTokenizer.from_pretrained(name)
bert = AutoModelForSequenceClassification.from_pretrained(name).eval()

def bert_predict(texts, bs=64):
    order = np.argsort([len(t) for t in texts])   # 長さの近い文をまとめてパディングを減らす
    out = np.zeros((len(texts), bert.config.num_labels), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            batch = tokenizer([texts[j] for j in idx], padding=True, truncation=True, max_length=128, return_tensors="pt")
            out[idx] = bert(**batch).logits.numpy()
    return out

# Colab の CPU で、テスト 2,000 件の予測に約 3〜5 分（モデルのダウンロード約 450MB は別）
logits = bert_predict(test["Sentence"].tolist())
pred_bert = {"書き手": logits[:, :8], "読み手": logits[:, 8:]}
res_bert = evaluate(pred_bert)
pd.concat({"埋め込み + リッジ": res_emb["相関 r"], "BERT（WRIME で学習）": res_bert["相関 r"]}, axis=1).round(3)
```

```python
# 8 感情の平均の相関と、その 95% 信頼区間。テストは 10 人の投稿なので、投稿ではなく書き手を単位に
# リサンプリングする（同じ人の投稿どうしは似ているので、投稿単位だと区間が狭く出すぎる）
rng = np.random.default_rng(0)
users = test["UserID"].to_numpy()
rows_of = {u: np.flatnonzero(users == u) for u in np.unique(users)}
boots = [np.concatenate([rows_of[u] for u in rng.choice(list(rows_of), len(rows_of))]) for _ in range(300)]

def mean_r(cols, pred, ix):
    y, p = test[cols].to_numpy()[ix], pred[ix]
    return np.mean([np.corrcoef(y[:, i], p[:, i])[0, 1] for i in range(8)])

for model_name, pred in [("埋め込み + リッジ", pred_emb), ("BERT（WRIME で学習）", pred_bert)]:
    for who, cols in [("書き手", W), ("読み手", R)]:
        b = [mean_r(cols, pred[who], ix) for ix in boots]
        print(f"{model_name:16} {who}: 平均 r = {mean_r(cols, pred[who], slice(None)):.3f}"
              f" （書き手単位のブートストラップ 95% CI {np.percentile(b, 2.5):.3f}〜{np.percentile(b, 97.5):.3f}）")
```

```python
texts = ["やっと試験に合格した!今夜はお祝いだ", "財布を落とした…最悪", "明日からの旅行が楽しみすぎて眠れない",
         "また電車が遅れてる。いい加減にしてほしい", "夜中に変な物音がして怖い"]
logits = bert_predict(texts)
for who, sl in [("書き手", slice(0, 8)), ("読み手", slice(8, 16))]:
    print(f"\nBERT の予測（{who}）")
    print(pd.DataFrame(logits[:, sl], columns=JA, index=[t[:14] for t in texts]).round(1).to_string())
```

- 多くの感情で、書き手は読み手より多くの感情を報告する（恐れだけは逆）。特に怒りと信頼は、強度 1 以上を付けた割合が書き手で 12.9% と 21.7%、読み手 1 人あたりでは 2.8% と 5.1% しかない。書き手が信頼を 3（強）と付けた 1,947 件のうち 1,220 件は、読み手 3 人とも 0 だった。本人が感じていても文面に出ていない感情は、テキストからは推定しにくい。
- 書き手と読み手 1 人の相関は、どの感情でも読み手どうしの相関より低い。差が大きいのは怒り（0.401 と 0.627）と期待（0.410 と 0.581）。信頼は読み手どうしでも 0.216 と一致しにくい。
- 8 感情の平均の相関は、どちらのモデルでも読み手のほうが書き手より高かった（埋め込み + リッジで 0.473 と 0.361、BERT で 0.665 と 0.464。書き手単位のブートストラップ信頼区間は重ならない）。文面から伝わる感情のほうが推定しやすいことに加え、読み手は 3 人の平均なので 1 人分のラベルよりノイズが少ないことも効いている。用途に応じて、どちらのラベルで学習・評価するかを決める（「読んだ人にどう伝わるか」なら読み手、「本人の状態」なら書き手）。
- ほとんど 0 ばかりの目標では、相関 r が低く出やすい。読み手の怒りはテストで強度 1 以上が 37 件しかなく、埋め込み + リッジの相関は 0.241 と書き手 (0.408) より低いが、「その感情あり」を当てる AUC は 0.840 と書き手 (0.792) より高い。出現の少ない感情は、正例数を確かめ、相関と AUC の両方を見る。
- 強度を回帰しておけば、しきい値を決めて「この感情あり / なし」のマルチラベル分類にも使える。しきい値の決め方や評価は、テキスト分類の章の「1 つの文書に複数のラベルを付ける（マルチラベル分類）」「クラスの偏ったデータを扱う（クラス重み・しきい値調整）」と同じ。回帰なので、予測が 0 未満になることもある。
- WRIME で学習済みの BERT は、16 項目すべてで埋め込み + リッジより相関が高かった。ただし BERT は学習データ 40,000 件全部でモデル全体を微調整しており、条件は対等ではない。また、このモデルの学習コードは学習中の評価にテスト分割を使っている。最良のエポックを選ぶ設定ではなく最終エポックのモデルだが、テストを見ながら設定を決めた可能性は否定できないので、BERT の数値はやや楽観的に見る。
- WRIME の学習・検証・テストは書き手で分かれている（テストの 10 人は学習に出てこない）。同じ人の投稿が学習とテストの両方に入ると、書き手の癖を覚えて評価が甘くなる。信頼区間も、投稿ではなく書き手を単位にリサンプリングして求めた。ブートストラップによる信頼区間の求め方は評価指標と統計的検定の章の「ブートストラップ法で評価値の信頼区間を求める」を参照。
- WRIME は CC BY-NC-ND 4.0（非商用・改変禁止）。BERT のモデルは CC BY-SA 3.0 と表示されているが、WRIME で微調整したものなので、商用で使う場合は WRIME の条件も含めて確認が必要。ポジネガだけでよければ、この章の「日本語の感情分析（ポジネガ判定）をする」を使う。

## 観点ごとにポジティブ・ネガティブを判定する（アスペクトベース感情分析） {absa_ja gpu}

「売上は伸びたが利益は減った」のような文で、文全体ではなく観点（アスペクト）ごとに、売上=ポジ、利益=ネガと判定したい。有価証券報告書の ABSA データセット chABSA を使う。

```python
!pip install -q fugashi unidic-lite
```

```python
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit

# chABSA（TIS 株式会社 / chakki-works、CC BY 4.0、https://github.com/chakki-works/chABSA-dataset）を第三者が Hugging Face に複製したもの。
# README の配布 URL はリンク切れのため、複製の版を固定して使う（複製が削除されると読めなくなる）
ds = load_dataset("zenless-lab/chABSA", revision="254de3bf9771bcafb40812cecd33e6cdb234bb49")
sents = pd.concat([ds["train"].to_pandas(), ds["test"].to_pandas()], ignore_index=True)
# 1 行 =（文, 観点の語, 極性）。from / to は文中の文字位置
df = pd.DataFrame([{"company": s.document_id, "sid": i, "sentence": s.sentence, "target": o["text"],
                    "start": o["from"], "end": o["to"], "label": o["polarity"]}
                   for i, s in enumerate(sents.itertuples()) for o in s.opinions])
print(len(sents), "文 /", len(df), "観点", df["label"].value_counts().to_dict())
df = df[df["label"] != "neutral"].reset_index(drop=True)   # 中立はごく少ないので除き、ポジ・ネガの 2 値にする

# 同じ会社の文が学習と評価の両方に入らないよう、会社単位で分ける
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(df, groups=df["company"]))
train, test = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
test["mixed"] = test.groupby("sid")["label"].transform("nunique") > 1   # ポジとネガの観点が同居する文か
print("学習:", len(train), " 評価:", len(test), " うち対比の文の観点:", int(test["mixed"].sum()))
ex = test[test["mixed"]].iloc[0]
print(ex["sentence"]); print(test[test["sid"] == ex["sid"]][["target", "label"]].to_string(index=False))
```

```python
from sklearn.metrics import accuracy_score, f1_score
from transformers import pipeline

def report(name, pred):
    y, p = test["label"].to_numpy(), np.asarray(pred)
    m = test["mixed"].to_numpy()
    print(f"{name:24} 正解率 {accuracy_score(y, p):.3f}  macro-F1 {f1_score(y, p, average='macro'):.3f}"
          f"  | 対比の文での正解率 {accuracy_score(y[m], p[m]):.3f}")

# (1) 文全体の感情分析（この章の「日本語の感情分析（ポジネガ判定）をする」と同じモデル）の結果を、文中のすべての観点に配る
sent_clf = pipeline("text-classification", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student")
uniq = test.drop_duplicates("sid")
out = sent_clf(list(uniq["sentence"]), top_k=None, truncation=True, batch_size=32)
sent_pred = {sid: max((r for r in rs if r["label"] != "neutral"), key=lambda r: r["score"])["label"]   # ポジとネガの高いほう
             for sid, rs in zip(uniq["sid"], out)}
report("文全体の感情分析", test["sid"].map(sent_pred))

# 文ごとに 1 つのラベルしか出せない方法の上限: 各文で多数派の極性を（正解を見て）全観点に付けた場合
majority = test.groupby("sid")["label"].agg(lambda s: s.mode()[0])
report("文単位の上限（正解の多数派）", test["sid"].map(majority))

# 観点の語と文だけを見る方法の上限: 同じ文の同じ位置の語に、カテゴリ違い（例: business#sales と business#profit）で逆の極性が付いた行がある
span = test.groupby(["sid", "start", "end"])["label"]
print("同じ語に逆の極性が付いた行:", int((span.transform("nunique") > 1).sum()))
report("語と文だけで判定する上限", span.transform(lambda s: s.mode()[0]))
```

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

# (2) 観点の語から次の読点・句点までを取り出す。日本語では「売上高は増加し、」のように、観点の後ろの述語に評価が出やすい
def window(r):
    rest = r.sentence[r.start:]
    cut = min([i for i in (rest.find("、", len(r.target)), rest.find("。", len(r.target))) if i >= 0], default=len(rest))
    return rest[:cut]

def tfidf_lr():
    return make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(1, 3), sublinear_tf=True), LogisticRegression(C=10, max_iter=1000))

whole = tfidf_lr().fit(train["sentence"], train["label"])                 # 比較用: 同じデータで学習した文全体の分類器
local = tfidf_lr().fit(train.apply(window, axis=1), train["label"])
report("TF-IDF（文全体）", whole.predict(test["sentence"]))
report("TF-IDF（観点の後ろの区間）", local.predict(test.apply(window, axis=1)))
print(test.head(3).apply(window, axis=1).tolist())
```

```python
import torch
from datasets import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

# (3) 「観点の語」と「観点に印を付けた文」を文ペアにして BERT を微調整する（T4 で 5 分程度）
name = "tohoku-nlp/bert-base-japanese-v3"   # テキスト分類の章の「BERT をファインチューニングして文書分類する (Trainer)」と同じモデル (Apache 2.0)
tok = AutoTokenizer.from_pretrained(name)

def to_dataset(d):
    marked = [r.sentence[:r.start] + "【" + r.target + "】" + r.sentence[r.end:] for r in d.itertuples()]   # 同じ語が 2 回出ても区別できる
    labels = (d["label"] == "positive").astype(int).tolist() if "label" in d else [0] * len(d)
    ds = Dataset.from_dict({"aspect": list(d["target"]), "text": marked, "label": labels})
    return ds.map(lambda b: tok(b["aspect"], b["text"], truncation="only_second", max_length=192), batched=True, remove_columns=["aspect", "text"])

set_seed(0)   # 分類ヘッドの初期化も固定する
model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2, id2label={0: "negative", 1: "positive"},
                                                           label2id={"negative": 0, "positive": 1})
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
args = TrainingArguments(output_dir="absa-bert", num_train_epochs=3, learning_rate=3e-5, warmup_steps=50, weight_decay=0.01,
                         per_device_train_batch_size=32, per_device_eval_batch_size=64, bf16=BF16, fp16=not BF16,
                         save_strategy="no", logging_steps=50, report_to="none", seed=0)
trainer = Trainer(model=model, args=args, train_dataset=to_dataset(train), data_collator=DataCollatorWithPadding(tok))
trainer.train()

def predict(d):
    return np.where(trainer.predict(to_dataset(d)).predictions.argmax(-1) == 1, "positive", "negative").tolist()

report("文ペアの微調整 (BERT)", predict(test))
print(f"GPU メモリの最大使用量: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

```python
# 新しい文で試す。観点の語を与えると、文中の位置を探して判定する
def absa(sentence, targets):
    d = pd.DataFrame([{"sentence": sentence, "target": t, "start": sentence.index(t), "end": sentence.index(t) + len(t)} for t in targets])
    return dict(zip(targets, predict(d)))

print(absa("売上高は前期を上回ったものの、原材料価格の高騰により営業利益は減少した。", ["売上高", "原材料価格", "営業利益"]))
print(absa("国内の販売は低調だったが、海外の販売は好調に推移した。", ["国内の販売", "海外の販売"]))
print("文全体の感情分析:", sent_clf("国内の販売は低調だったが、海外の販売は好調に推移した。")[0])
```

- 文全体の感情分析は 1 つの文に 1 つのラベルしか出せない。評価の 1,449 観点のうち 522 は対比の文（ポジとネガが同居）にあり、正解を見て文ごとに多数派を選んでも、対比の文の正解率は 0.625 が上限になる。
- 同じデータで学習した TF-IDF でも、文全体が入力だと対比の文は 0.569 だが、観点の後ろの区間だけにすると 0.822 に上がる。入力に「どの観点か」を含めることが重要である。
- 文ペア（観点, 観点に【】で印を付けた文）で BERT を微調整すると、全体 0.968、対比の文 0.935 になった。1 回の実行の値で、種を固定しても GPU の計算は完全には再現しない（set_seed を入れる前を含む検証の 3 回の実行では、全体で 0.967〜0.971 だった）。評価件数から見た 95% 区間はおよそ全体 ±0.009、対比の文 ±0.02 で、手法どうしの差はこれよりずっと大きい。
- 同じ文の同じ語に逆の極性が付いた行が評価に 34 ある。うち 32 行はカテゴリ違い（例: 「運輸業」の business#sales はポジ、business#profit はネガ）で、残りの 2 行は同じカテゴリ（「歯科材料」の product#amount）にポジとネガの両方が付いている。語と文だけを入力にする方法では、正解率は全体 0.988、対比の文 0.967 が上限になる。カテゴリも区別したいなら、カテゴリを入力に加える。
- 新しい決算の文 2 つ（観点 5 つ）では期待どおりに判定した（正解ラベルのない例）。学習データは有価証券報告書だけなので、分野外の文は当てにならない。検証では「料理は美味しいが接客が悪い」の「料理」の判定が、同じコードの実行ごとにポジとネガで変わった。
- 数値は検証の GPU で float16 の経路（`BF16 = False`、T4 と同じ dtype）で実行したもので、GPU メモリの最大使用量は 4.7 GB だった。(1) と (2) は CPU だけで動く。テキスト分類の章の「ラベル付きデータなしで分類する（ゼロショット分類、NLI）」で「売上高は好調だ」という仮説の含意を判定させたり、LLM に観点ごとの極性を JSON で答えさせたりする方法もある。
- chABSA は TIS の久保・中山によるデータセットで、2016 年度の有価証券報告書 230 社分の「経営成績の概要」のうち、観点の付いた 3,215 文（全 6,119 文のうち）に観点の語、カテゴリ（company#sales など）、極性を付けたもの（CC BY 4.0、https://github.com/chakki-works/chABSA-dataset）。ここでは Hugging Face 上の第三者による複製を使った（文数・観点数は論文と一致する。複製にはライセンスの記載がないので、元データの CC BY 4.0 に従う）。
- 観点の語は与えられている前提で、極性だけを判定した。文から観点の語を見つけるのは系列ラベリングの問題になる（固有表現抽出の章の「文字位置のアノテーションを BIO タグ列に変換する」「BERT をファインチューニングして日本語の固有表現抽出器を作る」）。

## 議題や施策に対する意見の立場（賛成・反対・中立）を判定する（スタンス検出） {stance_detection_ja gpu}

「反対派の主張は時代遅れだ」「理念は素晴らしいが導入すべきではない」のように、文の表面的な感情極性（ポジネガ）と議題に対する立場（賛成・反対・中立）が食い違う意見文のスタンスを判定したい。文全体の感情分析、文埋め込み（意見文のみ / 議題と結論節のペア・話題成分除去）と線形分類器、および LLM の直接判定・批判対象と譲歩構造の分解プロンプトの 5 手法を 60 文で比較する。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
!pip install -q sentence-transformers sentencepiece
```

```python
import gc, re, time
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from scipy.stats import binomtest
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import normalize
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

# 4 議題 × 各 15 文 = 計 60 文（賛成 20・反対 20・中立 20 / 一致群 30・乖離群 30）
DATA = [
    # 1. 週休3日制の導入（一致: 賛3, 反2, 中2 / 乖離: 賛2, 反3, 中3）
    ("週休3日制の導入", "一致群", "賛成", "心身の休息時間が増えて仕事への意欲が高まるため、週休3日制の導入を強く推したい。"),
    ("週休3日制の導入", "一致群", "賛成", "育児や介護と仕事を両立しやすくなり、優秀な人材の定着にもつながる素晴らしい制度だ。"),
    ("週休3日制の導入", "一致群", "賛成", "リスキリングや自己投資に充てる余裕が生まれ、結果として企業全体の生産性も向上する。"),
    ("週休3日制の導入", "乖離群", "賛成", "導入に反対する議論は、現場の深刻な疲労や人手不足を無視した時代遅れの主張だ。"),
    ("週休3日制の導入", "乖離群", "賛成", "週休3日制は怠け者を増やすという批判こそ根拠に乏しい偏見であり、早く導入に踏み切るべきだ。"),
    ("週休3日制の導入", "一致群", "反対", "業務量が減らないまま休日だけ増えれば、平日の残業が激増して現場が疲弊するばかりだ。"),
    ("週休3日制の導入", "一致群", "反対", "給与の減少やサービス水準の低下を招く恐れが大きく、導入には反対せざるを得ない。"),
    ("週休3日制の導入", "乖離群", "反対", "理念や将来性は高く評価できるものの、中小企業のコスト負担が重すぎて導入は見送るべきだ。"),
    ("週休3日制の導入", "乖離群", "反対", "働き方改革としての魅力は十分理解できるが、代替要員を確保できない現状では無理がある。"),
    ("週休3日制の導入", "乖離群", "反対", "週5日勤務で培われた顧客への丁寧な即応体制は誇るべき強みであり、安易に休みを増やすべきではない。"),
    ("週休3日制の導入", "一致群", "中立", "試験導入を行う企業が増えており、労働時間や賃金の設計について検証が進められている。"),
    ("週休3日制の導入", "一致群", "中立", "対象職種や給与体系をどのように調整するかが、制度設計上の論点として挙げられている。"),
    ("週休3日制の導入", "乖離群", "中立", "ワークライフバランス改善の恩恵は極めて大きい反面、収入減や現場混乱の不安も深刻で、一概に可否は言えない。"),
    ("週休3日制の導入", "乖離群", "中立", "魅力的な働き方として期待が高まる一方、業種ごとの負担差が激しすぎて、導入の是非は意見が割れている。"),
    ("週休3日制の導入", "乖離群", "中立", "生産性向上に成功した好例が称賛される一方で、人手不足の職場からは悲鳴も上がっており、判断が難しい。"),
    # 2. 完全キャッシュレス化の義務付け（一致: 賛2, 反3, 中3 / 乖離: 賛3, 反2, 中2）
    ("完全キャッシュレス化の義務付け", "一致群", "賛成", "レジ締めや現金管理の手間が劇的に減り、店舗の業務効率が大幅に改善するので大賛成だ。"),
    ("完全キャッシュレス化の義務付け", "一致群", "賛成", "会計の待ち時間が短くなって利用者にも快適で、防犯上のメリットも非常に大きい。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "賛成", "現金主義に固執する反対派の意見は、社会のデジタル化を遅らせる非効率な抵抗にすぎない。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "賛成", "高額な決済手数料への不満は理解できなくもないが、現金保管の無駄や盗難リスクを放置する害のほうが大きく義務化すべきだ。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "賛成", "小銭のやり取りに時間を浪費し続ける現状こそ異常であり、全面移行をためらう理由はない。"),
    ("完全キャッシュレス化の義務付け", "一致群", "反対", "通信障害や停電が起きた瞬間に決済手段が全滅する危険があり、義務付けには到底同意できない。"),
    ("完全キャッシュレス化の義務付け", "一致群", "反対", "手数料の負担が小規模店の利益を圧迫するため、強制的なキャッシュレス化は悪政だ。"),
    ("完全キャッシュレス化の義務付け", "一致群", "反対", "個人情報の追跡や過度なデータ収集に対する不信感が拭えず、現金廃止には反対する。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "反対", "キャッシュレスの利便性とスマートさは魅力的だが、高齢者やデジタル弱者が取り残されるため義務化は認められない。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "反対", "現金を手に取って家計を管理できる安心感はかけがえのない利点であり、すべてを電子決済に一本化すべきではない。"),
    ("完全キャッシュレス化の義務付け", "一致群", "中立", "決済端末の普及状況や手数料水準について、関係省庁と業界団体の間で調査が行われている。"),
    ("完全キャッシュレス化の義務付け", "一致群", "中立", "各国における現金利用の割合と電子決済の比率を比較した報告書が公表された。"),
    ("完全キャッシュレス化の義務付け", "一致群", "中立", "自治体ごとに実証実験の対象店舗や期間が異なっており、段階的な移行のあり方が議論されている。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "中立", "会計の快適さや業務効率化の成果は素晴らしいものの、災害時の脆弱性や手数料負担の問題も深刻で、結論は出せない。"),
    ("完全キャッシュレス化の義務付け", "乖離群", "中立", "先進的な仕組みとして歓迎する声が強い半面、プライバシー侵害への危機感も根強く、賛否が真っ向から対立している。"),
    # 3. 生成AIの授業での全面解禁（一致: 賛3, 反2, 中2 / 乖離: 賛2, 反3, 中3）
    ("生成AIの授業での全面解禁", "一致群", "賛成", "一人ひとりの理解度に合わせた個別最適な学びを実現できるため、授業での全面解禁を支持する。"),
    ("生成AIの授業での全面解禁", "一致群", "賛成", "情報活用能力や批判的思考力を実践的に育てられる素晴らしい機会になり、積極的に取り入れるべきだ。"),
    ("生成AIの授業での全面解禁", "一致群", "賛成", "教員の教材準備の負担も軽くなり、生徒と向き合う時間が増える点で非常に有益だ。"),
    ("生成AIの授業での全面解禁", "乖離群", "賛成", "生成AIの活用を危険視して解禁に反対する議論は、変化する社会から目を背けた的外れな批判だ。"),
    ("生成AIの授業での全面解禁", "乖離群", "賛成", "誤情報の混入という欠点は無視できないものの、使い方を教えずに放置する方がはるかに無責任なので全面解禁すべきだ。"),
    ("生成AIの授業での全面解禁", "一致群", "反対", "自分で考える前に安易な答えに頼る癖がつき、基礎学力と文章力が著しく低下するため反対だ。"),
    ("生成AIの授業での全面解禁", "一致群", "反対", "誤った解説をそのまま信じ込む危険性が高く、教育現場への全面解禁は無謀としか言えない。"),
    ("生成AIの授業での全面解禁", "乖離群", "反対", "技術の進歩や可能性自体は素晴らしいと評価するが、評価基準や不正対策が未整備な現状では全面解禁を見合わせるべきだ。"),
    ("生成AIの授業での全面解禁", "乖離群", "反対", "下調べを効率化できる点は確かに便利だが、思考力を育む教育の本質を損なう恐れがあり受け入れがたい。"),
    ("生成AIの授業での全面解禁", "乖離群", "反対", "生徒が自分の頭で悩み抜いて書く営みには代えがたい価値があり、AIの授業導入を全面的に認めるべきではない。"),
    ("生成AIの授業での全面解禁", "一致群", "中立", "教育委員会が作成したガイドライン案では、学年や教科ごとの利用条件が整理されている。"),
    ("生成AIの授業での全面解禁", "一致群", "中立", "国内外の大学や高校における試行事例を集め、効果と課題の検証が進められている。"),
    ("生成AIの授業での全面解禁", "乖離群", "中立", "学習意欲を引き出す可能性には大いに期待できる一方、思考停止や著作権侵害のリスクも極めて大きく、判断が分かれる。"),
    ("生成AIの授業での全面解禁", "乖離群", "中立", "個別指導の強力な味方になり得る魅力と、学力低下を招く深刻な懸念の両面があり、一概に賛否を決められない。"),
    ("生成AIの授業での全面解禁", "乖離群", "中立", "時代の要請として推進を迫る声がある反面、現場の疲弊や悪用を危惧する指摘も妥当で、どちらとも言い難い。"),
    # 4. 深夜の無人店舗営業の拡大（一致: 賛2, 反3, 中3 / 乖離: 賛3, 反2, 中2）
    ("深夜の無人店舗営業の拡大", "一致群", "賛成", "深夜勤務の人手を確保せずに24時間営業を維持できるため、無人店舗の拡大は極めて合理的で賛成だ。"),
    ("深夜の無人店舗営業の拡大", "一致群", "賛成", "夜遅くに働いた帰りでも気軽に日用品を買えるようになり、生活の利便性が大きく向上する。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "賛成", "無人化に反対する声は、慢性的な深夜シフトの採用難と現場の負担を直視していない空論だ。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "賛成", "初期投資の高さやシステム障害の心配はあるが、人件費高騰で閉店に追い込まれる惨状を放置するよりは拡大すべきだ。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "賛成", "防犯面の不安を煽って規制を求める主張には説得力がなく、省人化の流れを止めるべきではない。"),
    ("深夜の無人店舗営業の拡大", "一致群", "反対", "万引きや器物損壊などの治安悪化を招く恐れが強く、深夜の無人営業拡大には断固反対する。"),
    ("深夜の無人店舗営業の拡大", "一致群", "反対", "システムが止まった際に誰も対応できず、急病やトラブル時にも無力なため危険すぎる。"),
    ("深夜の無人店舗営業の拡大", "一致群", "反対", "夜間の見守り機能が失われて地域の安全性が損なわれる点で、無人化の拡大は認められない。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "反対", "最新のセンサー技術や省人化の仕組みは感心するほど優秀だが、防犯上のリスクが拭えず拡大には踏み切るべきではない。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "反対", "深夜でも店員が笑顔で迎えてくれる安心感と地域の防犯拠点としての役割は貴重であり、無人営業を増やすべきではない。"),
    ("深夜の無人店舗営業の拡大", "一致群", "中立", "都市部と郊外のそれぞれで実証実験が進んでおり、利用客数や機器の稼働状況が記録されている。"),
    ("深夜の無人店舗営業の拡大", "一致群", "中立", "決済方式や入店認証の仕組みについては、各社が異なる技術仕様を採用して運用している。"),
    ("深夜の無人店舗営業の拡大", "一致群", "中立", "深夜帯の売上構成比と警備コストのバランスについて、流通各社がデータを収集している段階だ。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "中立", "人手不足解消という画期的な利点には惹かれるものの、防犯やトラブル対応の危うさも深刻で、評価が割れている。"),
    ("深夜の無人店舗営業の拡大", "乖離群", "中立", "最新技術による快適な買い物体験は魅力的だが、治安への悪影響を恐れる住民の声ももっともで、一概には判断できない。"),
]
LABELS = ["賛成", "反対", "中立"]
df = pd.DataFrame(DATA, columns=["topic", "group", "gold", "text"])
y = df["gold"].to_numpy()
groups = df["group"].to_numpy()
print(pd.crosstab(df["group"], df["gold"])[LABELS])
print()
print(pd.crosstab(df["topic"], df["gold"])[LABELS])
```

```python
# 手法 1: 文全体の感情分析モデル（多言語 DistilBERT, Apache 2.0）をそのまま立場に写像する
device_idx = 0 if torch.cuda.is_available() else -1
sent_clf = pipeline("text-classification", model="lxyuan/distilbert-base-multilingual-cased-sentiments-student", device=device_idx)
SENT_MAP = {"positive": "賛成", "negative": "反対", "neutral": "中立"}
raw_sent = sent_clf(df["text"].tolist(), truncation=True, batch_size=16)
preds = {"1. 文全体の感情分析モデル": np.array([SENT_MAP[r["label"]] for r in raw_sent])}
print("感情分析の元ラベル分布:", pd.Series([r["label"] for r in raw_sent]).value_counts().to_dict())
del sent_clf
gc.collect(); torch.cuda.empty_cache()

# 手法 2・3: 文埋め込み (intfloat/multilingual-e5-small, MIT License) + ロジスティック回帰（5 分割層化交差検証）
embedder = SentenceTransformer("intfloat/multilingual-e5-small", device="cuda" if torch.cuda.is_available() else "cpu")
X_text = embedder.encode(["query: " + t for t in df["text"]], normalize_embeddings=True, batch_size=32)
X_topic = embedder.encode(["query: " + tp for tp in df["topic"]], normalize_embeddings=True, batch_size=32)
X_pair = embedder.encode([f"query: 議題: {r.topic} / 意見: {r.text}" for r in df.itertuples()], normalize_embeddings=True, batch_size=32)

# 手法 3 では逆接・譲歩の接続表現より後ろ（結論節）を切り出し、議題とのペア表現から話題ベクトルの射影を除く
ADV_PAT = re.compile(r"(?:ものの、|だが、|けれども、|けれど、|が、|反面、|一方、|一方で、|半面、|しかし、)")
def tail_clause(text):
    matches = list(ADV_PAT.finditer(text))
    return text[matches[-1].end():] if matches else text

X_pair_tail = embedder.encode([f"query: 議題: {r.topic} / 結論: {tail_clause(r.text)}" for r in df.itertuples()], normalize_embeddings=True, batch_size=32)
residual = lambda A, B: normalize(A - (A * B).sum(1, keepdims=True) * B)
X_pair_tail_res = residual(X_pair_tail, X_topic)
del embedder
gc.collect(); torch.cuda.empty_cache()

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
preds["2. 文埋め込み（意見文のみ）+ 分類器"] = cross_val_predict(LogisticRegression(C=10, max_iter=1000), X_text, y, cv=cv5)
preds["3. 文埋め込み（議題 + 結論節・話題除去）+ 分類器"] = cross_val_predict(LogisticRegression(C=10, max_iter=1000), X_pair_tail_res, y, cv=cv5)

# 参考比較: 議題と全文の単純連結、および未知議題への汎化（GroupKFold 4 分割）
p_pair_raw = cross_val_predict(LogisticRegression(C=10, max_iter=1000), X_pair, y, cv=cv5)
cv_loto = GroupKFold(n_splits=4)
p_loto_2 = cross_val_predict(LogisticRegression(C=10, max_iter=1000), X_text, y, cv=cv_loto, groups=df["topic"])
p_loto_3 = cross_val_predict(LogisticRegression(C=10, max_iter=1000), X_pair_tail_res, y, cv=cv_loto, groups=df["topic"])
print(f"参考（議題 + 全文の単純連結, 5 分割 CV）: 正解率 {accuracy_score(y, p_pair_raw):.3f} | 乖離群 {accuracy_score(y[groups == '乖離群'], p_pair_raw[groups == '乖離群']):.3f}")
print(f"参考（未知議題への汎化, 4 分割 GroupKFold）: 手法 2 = {accuracy_score(y, p_loto_2):.3f} / 手法 3 = {accuracy_score(y, p_loto_3):.3f}")
```

```python
# 手法 4・5: ローカル LLM (sarashina2.2-3b-instruct-v0.1, MIT License)
def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
    # transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
    # 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま。大規模言語モデルの章の「オープンな LLM とチャットする（チャットテンプレート）」を参照）
    sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
    tokenizer.backend_tokenizer.model = models.Unigram(
        [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

if not torch.cuda.is_available():
    raise RuntimeError("GPU が利用できません")
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere 以降。T4 では float16 を使う
DTYPE = torch.bfloat16 if BF16 else torch.float16
LLM_NAME = "sbintuitions/sarashina2.2-3b-instruct-v0.1"
tok = load_tokenizer(LLM_NAME)
model = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=DTYPE, device_map="auto").eval()
STANCE_IDS = [tok(w, add_special_tokens=False)["input_ids"][0] for w in LABELS]   # いずれも 1 トークン

@torch.no_grad()
def next_stance(messages_list, bs=15):
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        logits = model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1, STANCE_IDS].float()
        out.extend([LABELS[idx] for idx in logits.argmax(-1).tolist()])
    return np.array(out)

@torch.no_grad()
def generate_analyses(messages_list, bs=15, max_new_tokens=96):
    texts = [tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in messages_list]
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out.extend(tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return out

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
direct_msgs = [[{"role": "user", "content":
    f"次の議題に対する意見文の立場を判定し、「賛成」「反対」「中立」の 1 語のみで答えてください。\n\n議題: {r.topic}\n意見: {r.text}"}]
    for r in df.itertuples()]
preds["4. LLM（直接判定）"] = next_stance(direct_msgs)
t_direct = time.time() - t0

t1 = time.time()
step1_msgs = [[{"role": "user", "content":
    "次の議題に対する意見文の立場（賛成・反対・中立）を、原文に書かれていない推測を補わずに分析してください。\n"
    "確認する 3 点:\n"
    "1. 主張の有無: 単なる調査・状況報告や「判断が分かれる／一概に言えない」などの両論併記なら中立。一方への支持や拒否があれば賛成または反対。\n"
    "2. 批判・賞賛の対象: 「反対派」「批判」を否定していれば議題に賛成。「既存のやり方」を褒めて新施策を退けていれば議題に反対。\n"
    "3. 譲歩と結論: 「〜だが」「〜ものの」「〜一方」があれば、前半を譲歩として外し、後半の結論句だけで判断する。\n"
    "出力形式（この 4 行のみ）:\n"
    "対象: （誰・何への評価か）\n"
    "結論句: （文末や逆接の後ろの表現をそのまま引用）\n"
    "構造: （単純主張 / 反対派批判 / 譲歩→否定 / 客観報告 / 両論併記）\n"
    "判定: 賛成 / 反対 / 中立\n\n"
    f"議題: {r.topic}\n意見: {r.text}"}]
    for r in df.itertuples()]
analyses = generate_analyses(step1_msgs)
step2_msgs = [
    m + [{"role": "assistant", "content": a},
         {"role": "user", "content": "上記の分析を踏まえ、この議題に対する立場を「賛成」「反対」「中立」の 1 語のみで答えてください。"}]
    for m, a in zip(step1_msgs, analyses)
]
preds["5. LLM（批判対象・譲歩構造の分解）"] = next_stance(step2_msgs)
t_decomp = time.time() - t1

print(f"推論時間: LLM（直接判定）{t_direct:.1f} 秒 / LLM（分解プロンプト）{t_decomp:.1f} 秒 | "
      f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
del model
gc.collect(); torch.cuda.empty_cache()
```

```python
# 全体精度・Macro-F1 (95% CI)・クラス別 F1・一致群/乖離群別正解率・統計的比較・混同行列
rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(y), (2000, len(y)))
macro_f1 = lambda g, p: f1_score(g, p, labels=LABELS, average="macro", zero_division=0)

def metric_ci(fn, p):
    val = fn(y, p)
    bs = [fn(y[ix], p[ix]) for ix in boot_idx]
    return f"{val:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"

rows = []
for mname, p in preds.items():
    f1s = f1_score(y, p, labels=LABELS, average=None, zero_division=0)
    rows.append({
        "手法": mname,
        "正解率 (95% CI)": metric_ci(accuracy_score, p),
        "Macro-F1 (95% CI)": metric_ci(macro_f1, p),
        "賛成 F1": round(float(f1s[0]), 3),
        "反対 F1": round(float(f1s[1]), 3),
        "中立 F1": round(float(f1s[2]), 3),
        "一致群": round(float(accuracy_score(y[groups == "一致群"], p[groups == "一致群"])), 3),
        "乖離群": round(float(accuracy_score(y[groups == "乖離群"], p[groups == "乖離群"])), 3),
    })

pd.set_option("display.width", 240); pd.set_option("display.unicode.east_asian_width", True)
print("--- 5 手法の性能比較（N=60、各議題 15 文）---")
print(pd.DataFrame(rows).to_string(index=False))

print("\n--- 手法間の精度差（対応のあるブートストラップ 95% CI と McNemar 正確検定）---")
pairs_cmp = [
    ("3. 文埋め込み（議題 + 結論節・話題除去）+ 分類器", "2. 文埋め込み（意見文のみ）+ 分類器"),
    ("4. LLM（直接判定）", "3. 文埋め込み（議題 + 結論節・話題除去）+ 分類器"),
    ("5. LLM（批判対象・譲歩構造の分解）", "4. LLM（直接判定）"),
    ("5. LLM（批判対象・譲歩構造の分解）", "2. 文埋め込み（意見文のみ）+ 分類器"),
]
for a_name, b_name in pairs_cmp:
    ca, cb = (preds[a_name] == y).astype(float), (preds[b_name] == y).astype(float)
    d = ca[boot_idx].mean(1) - cb[boot_idx].mean(1)
    only_a, only_b = int(((ca == 1) & (cb == 0)).sum()), int(((ca == 0) & (cb == 1)).sum())
    pval = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if (only_a + only_b) > 0 else 1.0
    print(f"  {a_name} − {b_name}: {(ca.mean() - cb.mean()) * 100:+5.1f} ポイント "
          f"[{np.percentile(d, 2.5) * 100:+5.1f}, {np.percentile(d, 97.5) * 100:+5.1f}] | "
          f"勝敗 {only_a}:{only_b} (McNemar p={pval:.4f})")

print("\n--- 混同行列（行=正解, 列=予測: 賛成 / 反対 / 中立）---")
for mname, p in preds.items():
    cm = confusion_matrix(y, p, labels=LABELS)
    row_str = " | ".join(f"{lbl}:[{cm[k, 0]:2d},{cm[k, 1]:2d},{cm[k, 2]:2d}]" for k, lbl in enumerate(LABELS))
    print(f"  {mname:34} {row_str}")
```

```python
# 乖離群における代表救済例と残存誤りの確認
p1 = preds["1. 文全体の感情分析モデル"]
p2 = preds["2. 文埋め込み（意見文のみ）+ 分類器"]
p3 = preds["3. 文埋め込み（議題 + 結論節・話題除去）+ 分類器"]
p4 = preds["4. LLM（直接判定）"]
p5 = preds["5. LLM（批判対象・譲歩構造の分解）"]

print("--- 従来手法・直接 LLM が誤り、分解プロンプトで救済された乖離群の代表例 ---")
rescued = [i for i in range(len(df)) if groups[i] == "乖離群" and p5[i] == y[i] and (p4[i] != y[i] or (p1[i] != y[i] and p2[i] != y[i]))]
seen_labels = set()
for i in rescued:
    if y[i] in seen_labels and p4[i] == y[i]:
        continue
    seen_labels.add(y[i])
    print(f"[{i:02d}][{df.loc[i, 'topic']}][正解={y[i]}] 感情={p1[i]} / 埋込={p2[i]} / 結論={p3[i]} / 直接={p4[i]} / 分解={p5[i]}")
    print(f"  意見: {df.loc[i, 'text']}")
    print(f"  分解: {analyses[i].replace(chr(10), ' | ')}")
    if len(seen_labels) == 3 and p4[i] == y[i]:
        break

print("\n--- 分解プロンプトでも誤った例 ---")
for i in range(len(df)):
    if p5[i] != y[i]:
        print(f"[{i:02d}][{groups[i]}][{df.loc[i, 'topic']}][正解={y[i]}] 直接={p4[i]} / 分解={p5[i]} | {df.loc[i, 'text']}")
        print(f"  分解: {analyses[i].replace(chr(10), ' | ')}")
```

- 感情分析による代替の限界（`N=60`、カッコ内は 2,000 回ブートストラップによる 95% 信頼区間）: `1. 文全体の感情分析モデル` (`lxyuan/distilbert-base-multilingual-cased-sentiments-student`, Apache 2.0) は `一致群` で 0.667 だったのに対し、`乖離群` では 0.033（30 文中 1 文のみ正解）へと完全に破綻し、全体の正解率は 0.350 [0.233, 0.467]、Macro-F1 は 0.283 [0.194, 0.367] にとどまった。元の出力ラベルが `positive` 34 件・`negative` 26 件・`neutral` 0 件となり、客観報告や両論併記まで賛成・反対へ割り振ったため `中立 F1` は 0.000 になった。
- 文埋め込み + 分類器と議題・結論節の扱い: `intfloat/multilingual-e5-small` (MIT License) と 5 分割層化交差検証のロジスティック回帰による `2. 文埋め込み（意見文のみ）+ 分類器` は、全体正解率 0.633 [0.517, 0.750]・Macro-F1 0.640 [0.517, 0.751] となり、`一致群` では 0.900 に達したが、`乖離群` は 0.367 に落ち込んだ。ここで議題と意見文をそのまま連結した `"議題: ... / 意見: ..."` を 1 本の文ベクトルにすると、話題成分のまとまりが支配的になり 5 分割 CV の正解率は 0.517（`乖離群` 0.233）へ逆に低下した。一方、逆接・譲歩の接続表現より後ろの結論節を切り出し、さらに議題ベクトルの射影を直交成分として除いた `3. 文埋め込み（議題 + 結論節・話題除去）+ 分類器` では、全体正解率 0.717 [0.600, 0.833]（Macro-F1 0.716 [0.600, 0.823]、`中立 F1` 0.900、`乖離群` 0.533）まで改善した。未知議題への汎化を見る 4 分割 `GroupKFold` でも、手法 2 の 0.717 に対して手法 3 は 0.800 に達し、手法 2 を上回った（ただし 60 文での 5 分割 CV における手法 3 と手法 2 の差 +8.3 ポイント [-3.3, +20.0] は McNemar `p=0.3018` で統計的有意差には達していない）。
- LLM の直接判定と構造分解プロンプトの効果: `sbintuitions/sarashina2.2-3b-instruct-v0.1`（MIT License、GPU メモリ最大 7.70 GB）の次トークン確率による `4. LLM（直接判定）` は 1.6 秒（Colab の T4）で全体正解率 0.867 [0.767, 0.950]・Macro-F1 0.865 [0.767, 0.949] を達成し、`一致群` 1.000・`乖離群` 0.733 となった（手法 3 との差 +15.0 ポイント [+3.3, +26.7]、McNemar `p=0.0352`）。さらに批判対象・結論句・文構造を 4 行で書き出させてから判定する `5. LLM（批判対象・譲歩構造の分解）` は 25.8 秒で正解率 0.983 [0.950, 1.000]・Macro-F1 0.983 [0.945, 1.000]（`一致群` 1.000、`乖離群` 0.967、賛成 F1=0.974・反対 F1=0.976・中立 F1=1.000）へ到達し、`4. LLM（直接判定）` を +11.7 ポイント [+3.3, +20.0]（勝敗 7:0、McNemar `p=0.0156`）、`2. 文埋め込み（意見文のみ）+ 分類器` を +35.0 ポイント [+21.7, +48.3]（勝敗 22:1、McNemar `p<0.0001`）上回った。
- **注意: 1 段目のプロンプトの指示（「反対派」「批判」を否定していれば賛成、「既存のやり方」を褒めて新施策を退けていれば反対、両論併記なら中立）と構造の選択肢は、`乖離群` の 30 文を作ったときの型そのものである。** 下の救済例 `[33]`「的外れな批判だ」や `[42]`「判断が分かれる」も、プロンプト中の語がそのまま出てくる文である。手法 5 の `乖離群` 0.967 と直接判定との差は、データの作り方を知っているプロンプトによる標本内の数値で、未知の文への効果を示すものではない。手法 3 の逆接の表現の一覧も、この 60 文に合わせて選んでいる。効果を確かめるには、プロンプト作りに使っていない別の議題・別の文で評価する。
- 救済された例と残った失敗例: `[17]`（「現金主義に固執する反対派の意見は〜」）、`[33]`（「〜解禁に反対する議論は〜的外れな批判だ」）、`[47]`（「無人化に反対する声は〜空論だ」）、`[49]`（「〜省人化の流れを止めるべきではない」）のような「反対派への強い批判＝施策への賛成」の文、および `[37]`（「〜素晴らしいと評価するが、〜全面解禁を見合わせるべきだ」）や `[42]`（「〜大いに期待できる一方、〜判断が分かれる」）を分解ステップにより正しく救済した。なお `[17]` では 1 段目の生成文末が `判定: 反対` と揺れたものの、同じ履歴から `対象: ...反対派` を受けて 2 段目の次トークン確率が `賛成` を選び直している。一方、`[03]`（「導入に反対する議論は、現場の深刻な疲労や人手不足を無視した時代遅れの主張だ。」）だけは 1 段目で `構造: 反対派批判` と正しく切り分けながら 1・2 段目ともに `反対` と誤り、3B モデルでも「否定表現が反対派の主張に向いている」ことの最終反転を 1 件落とした。
- 世論調査・SNS・パブリックコメントの立場分析に市販の感情分析モデル（ポジネガ分類器）を流用してはならない。`一致群` だけを見ると一見そこそこ動くように見えても、「反対派を厳しく批判する賛成意見」や「相手への敬意を添えて反対する意見」「両論を感情的に併記した中立意見」で極性と立場が逆転するため、`乖離群` で精度が崩れる。
- 文埋め込み + 線形分類器で小規模な立場分類器を組む場合は、単純に `"議題 + 意見"` を 1 文に連結すると話題クラスタの寄与が立場信号を埋もれさせる点に注意する。逆接後の結論節を切り出し、話題ベクトルとの直交成分（話題射影の除去）を取ると、この 60 文では未知議題への転移 (GroupKFold) の正解率が上がった。ただし 60 文で数件の差で、検定はしていない。分割の取り方だけでも数ポイント動く規模なので、改善すると言い切れる根拠ではない。
- 計算コストと精度のバランスを取るには、`4. LLM（直接判定）`（次トークン 1 回分の順伝播で済み、この実行では 1.6 秒と 25.8 秒で約 16 倍速い）を既定にしつつ、逆接表現（「〜だが」「〜ものの」「〜一方」）や「反対派」「批判」「議論」などの対象転換語を含む文、あるいは確信度（最大確率）が低い文だけ `5. LLM（批判対象・譲歩構造の分解）` へ回す 2 段階ルーティングが考えられる（このレシピでは試していない）。
- 本レシピの 60 文は現象ごとの挙動を切り分ける診断ベンチマークであり、実務の監視・分析では「皮肉・反語」「暗黙の前提知識を要する賛否」「条件付き賛成（〜なら賛成だが〜）」を自社ドメインの実データで追加評価し、必要なら 1 段目の構造化出力と少数例 (few-shot) を組み合わせる。
- 学習済み感情分析モデルの基本と、二重否定・婉曲表現・皮肉を含む場合の振る舞いは、この章の「日本語の感情分析（ポジネガ判定）をする」および「二重否定・婉曲表現・皮肉を含むレビューの極性を判定する」を参照。
- 1 文中に逆接で異なる極性が同居する文で結論区間を切り出す考え方は、この章の「観点ごとにポジティブ・ネガティブを判定する（アスペクトベース感情分析）」を参照。
- 文埋め込みを使った少量データ分類と、前提・仮説ペアによるゼロショット判定は、テキスト分類の章の「文埋め込みを特徴量にして少ない学習データで分類する」および「ラベル付きデータなしで分類する（ゼロショット分類、NLI）」を参照。
- ブートストラップ信頼区間と McNemar 正確検定の手順は、評価指標と統計的検定の章の「ブートストラップ法で評価値の信頼区間を求める」および「2 つのシステムの差が有意かどうかを検定する」を参照。
- `sarashina2.2` のトークナイザー Unigram 復元と次トークン確率による分類は、大規模言語モデルの章の「オープンな LLM とチャットする（チャットテンプレート）」および「選択肢の尤度を比べて LLM に分類させる」を参照。

## 有害な表現を検出する {toxicity_detection}

投稿やコメントの中から、暴言や差別的な表現を含むものを自動的に見つけたい。

```python
!pip install -q sentence-transformers scikit-learn
```

```python
import numpy as np
import pandas as pd

url = "https://raw.githubusercontent.com/inspection-ai/japanese-toxic-dataset/main/data/subset.csv"
df = pd.read_csv(url)
# 複数の作業者の判定を集計する: 「Toxic」「Very Toxic」と判定した人の割合を有害度とする
df["toxicity"] = (df["Toxic"] + df["Very Toxic"]) / df["annotation_num"]
# 半数以上が有害とした文を有害とする。作業者 2 人の文が多いので、2 人中 1 人（同数）も有害に倒している点に注意
df["label"] = (df["toxicity"] >= 0.5).astype(int)
print(len(df), "件 / 有害:", int(df["label"].sum()), "/ そのうち同数（有害度 0.5）の文:", int((df["toxicity"] == 0.5).sum()),
      "/ 過半数 (> 0.5) なら有害:", int((df["toxicity"] > 0.5).sum()))
print("有害かどうかで判定が割れた割合:", round(((df["toxicity"] > 0) & (df["toxicity"] < 1)).mean(), 3))
print("4 区分（Hard to Say を含む）で判定が割れた割合:",
      round((df[["Not Toxic", "Hard to Say", "Toxic", "Very Toxic"]].max(axis=1) < df["annotation_num"]).mean(), 3))
print(df[["text", "toxicity"]].sample(6, random_state=1).to_string(index=False))
```

```python
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# 方法 1: 禁止語のリスト（最も単純なベースライン）
NG_WORDS = ["死ね", "殺", "バカ", "馬鹿", "クソ", "糞", "カス", "ゴミ", "キモ", "うざ", "消えろ", "アホ", "ブス", "デブ", "ガイジ"]
keyword = df["text"].apply(lambda t: float(any(w in t for w in NG_WORDS)))

# 方法 2: 文埋め込み + ロジスティック回帰（5 分割交差検証）
embedder = SentenceTransformer("intfloat/multilingual-e5-small")
X = embedder.encode(["query: " + t for t in df["text"]], normalize_embeddings=True, batch_size=64)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
proba = cross_val_predict(LogisticRegression(C=10, max_iter=1000, class_weight="balanced"), X, df["label"], cv=cv, method="predict_proba")[:, 1]

for name, score in [("禁止語リスト", keyword), ("埋め込み + 分類器", proba)]:
    print(f"{name}: ROC-AUC {roc_auc_score(df['label'], score):.3f} / 平均適合率 {average_precision_score(df['label'], score):.3f}")
print("禁止語リストに当たった件数:", int(keyword.sum()), "/ そのうち有害:", int(df["label"][keyword == 1].sum()))
```

```python
# しきい値で適合率と再現率が入れ替わる。見逃しと誤検出のどちらを避けたいかで決める
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(df["label"], proba)
for t in [0.3, 0.5, 0.7, 0.9]:
    n = int((proba >= t).sum())
    if n == 0:   # 予測が 0 件のとき、precision_recall_curve は便宜上 適合率 1・再現率 0 を返すので、そのまま表示しない
        print(f"しきい値 {t}: 有害と予測した文が 0 件（適合率は計算できない）")
        continue
    i = np.searchsorted(thresholds, t)
    print(f"しきい値 {t}: 適合率 {precision[i]:.2f} / 再現率 {recall[i]:.2f}（有害と予測 {n} 件）")

df["proba"] = proba
print("\n見逃し（有害だがスコアが低い）:"); print(df[df["label"] == 1].sort_values("proba").head(5)[["text", "toxicity", "proba"]].to_string(index=False))
print("\n誤検出（有害でないがスコアが高い）:"); print(df[df["label"] == 0].sort_values("proba").tail(5)[["text", "toxicity", "proba"]].to_string(index=False))
```

- 有害かどうかの判断は人によって割れる。0 / 1 にする前に、判定の分布を見る。このデータは 437 件中 402 件が作業者 2 人なので、「半数以上」(`>= 0.5`) と「過半数」(`> 0.5`) で有害の件数が 67 件と 29 件のように大きく変わる。ここでは半数以上を採ったので、有害の半分以上は 2 人の意見が割れた文で、見逃しの上位にもそうした文が並ぶ。割れた例を学習や評価から除くのか、有害度として連続値で扱うのかを決める。
- 「Hard to Say」（判断できない）を付けた作業者がいる文もある。有害かどうかの 2 値だけで集計すると、こうした迷いは「無害」に数えられて見えなくなる。
- データは inspection-ai/japanese-toxic-dataset の subset.csv（Apache 2.0。「日本語有害表現スキーマの提案と評価」言語処理学会第 28 回年次大会 (2022) のデータの一部）。
- 禁止語リストは説明しやすいが、遠回しな表現や文脈に依存する攻撃を見逃し、無害な用法（「バカ売れ」）を拾う。学習した分類器と組み合わせるのが普通。
- 実際のサービスでは有害な投稿は全体のごく一部なので（このデータでは 437 件中 67 件、15%）、正解率ではなく適合率・再現率・平均適合率で評価する。しきい値は、運用（自動で消すのか、人が確認するのか）に合わせて決める（テキスト分類の章の「クラスの偏ったデータを扱う（クラス重み・しきい値調整）」も参照）。
- 「しね」のようなひらがな書きや伏せ字は、表記が変わるだけで見逃されやすい。文字の正規化（ひらがな・カタカナの統一など）をしてから判定する、表記ゆれを含むデータで学習する、といった対策がある。
- 分類器は、特定の集団を指す語が出てくるだけで有害と判定しがちである（差別に反対する投稿まで有害とする）。誤検出の例を読んで、そうした偏りがないか確かめる。
- データは数百件と小さい。実際には、対象とするサービスの投稿で数千件以上の注釈データを作る。何を有害とするかの基準（ガイドライン）を先に決めることが、モデルの選択より重要。
