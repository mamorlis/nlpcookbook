# サブワードとトークナイザ

SentencePiece や Hugging Face のトークナイザを学習・利用し、モデルに入れる ID 列を作る。BPE を自分で実装して仕組みを確かめるレシピは、付録の「仕組みを理解するための実装」にある。日本語の形態素解析やサブワード分割の理論と演習については、姉妹編『[自然言語処理の教科書](https://github.com/mamorlis/nlpbook)』の第 3 章も参照。

## SentencePiece でサブワードモデルを学習する {sentencepiece_train}

自分のコーパスからサブワード分割モデルを作りたい。日本語でも事前の単語分割なしで学習できる。

```python
!pip install -q sentencepiece
```

```python
import io, re, urllib.request, zipfile

# 学習用コーパス: 青空文庫「吾輩は猫である」
url = "https://www.aozora.gr.jp/cards/000148/files/789_ruby_5639.zip"
with urllib.request.urlopen(url) as r:
    z = zipfile.ZipFile(io.BytesIO(r.read()))
text = z.read(z.namelist()[0]).decode("cp932")
text = re.split(r"-{50,}", text)[2].split("底本：")[0]          # ヘッダと奥付を除く
text = re.sub(r"《.+?》|［＃.+?］|｜", "", text)                 # ルビ・注記を除く
lines = [s for s in re.split(r"(?<=。)|\r\n", text) if s and s.strip()]
with open("corpus.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(s.strip() for s in lines))
print(len(lines), "文")
```

```python
import sentencepiece as spm

spm.SentencePieceTrainer.train(
    input="corpus.txt", model_prefix="neko", vocab_size=4000,
    model_type="unigram",        # "bpe" も選べる
    character_coverage=0.9995,   # 日本語・中国語は 0.9995、英語などは 1.0
    minloglevel=1,
)
sp = spm.SentencePieceProcessor(model_file="neko.model")
s = "吾輩は猫である。名前はまだ無い。"
print(sp.encode(s, out_type=str))
print(sp.encode(s))
print(sp.decode(sp.encode(s)))
```

- `▁` (U+2581) は空白（単語境界）を表す。NFKC 正規化後かつ語彙内の文字であれば、デコードすると単語境界の空白も含めて元の文に戻る。ただし既定の `remove_extra_whitespaces=True` では、先頭・末尾の空白は削除され、連続する空白は 1 つに詰められる。完全な可逆性が必要なら `normalization_rule_name="identity"`、`byte_fallback=True` に加えて `remove_extra_whitespaces=False` も指定する。
- 語彙サイズは、翻訳なら 8k〜32k、小さなコーパスなら 4k〜8k が目安。

## サブワード正則化: 分割をサンプリングしてデータ拡張する {subword_regularization}

同じ文を毎回違う分割でモデルに見せて、頑健性を上げたい (subword regularization / BPE-dropout)。

```python
!pip install -q sentencepiece
```

```python
import sentencepiece as spm

import io, re, urllib.request, zipfile

# 青空文庫「吾輩は猫である」でモデルを学習（前のレシピと同じ）
url = "https://www.aozora.gr.jp/cards/000148/files/789_ruby_5639.zip"
with urllib.request.urlopen(url) as r:
    z = zipfile.ZipFile(io.BytesIO(r.read()))
text = z.read(z.namelist()[0]).decode("cp932")
text = re.split(r"-{50,}", text)[2].split("底本：")[0]
text = re.sub(r"《.+?》|［＃.+?］|｜", "", text)
with open("corpus.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(s.strip() for s in re.split(r"(?<=。)|\r\n", text) if s and s.strip()))

spm.SentencePieceTrainer.train(input="corpus.txt", model_prefix="neko", vocab_size=4000, model_type="unigram", minloglevel=2)
sp = spm.SentencePieceProcessor(model_file="neko.model")
```

```python
text = "吾輩は猫である。名前はまだ無い。"
print("最尤:", sp.encode(text, out_type=str))
for _ in range(5):
    print("標本:", sp.encode(text, out_type=str, enable_sampling=True, alpha=0.2, nbest_size=-1))
```

```python
# 確率の高い順に N 個の分割候補
for pieces in sp.nbest_encode(text, nbest_size=3, out_type=str):
    print(pieces)
```

- Unigram モデル (`model_type="unigram"`) では `alpha` が小さいほど多様な（確率の低い）分割が出る（BPE-dropout の `model_type="bpe"` では `alpha` がドロップアウト率になるため逆）。`nbest_size=-1` は全候補からサンプリング。
- `nbest_encode`（N 個の分割候補）は Unigram モデルでしか使えない。`model_type="bpe"` のモデルで呼ぶと `NBestEncode is not available for the current model` になり、BPE で使えるのは `enable_sampling` だけ。
- 学習時だけサンプリングし、評価時は最尤分割を使う。

## Hugging Face tokenizers で BPE / WordPiece を学習する {tokenizers_train}

Transformers でそのまま使えるトークナイザを、自分のコーパスから高速に学習したい。

```python
import nltk
nltk.download("gutenberg", quiet=True)
from nltk.corpus import gutenberg

lines = [l for l in gutenberg.raw("austen-emma.txt").split("\n") if l.strip()]
print(len(lines), "行")
```

```python
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.normalizer = normalizers.Sequence([normalizers.NFKC(), normalizers.Lowercase()])
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
tok.decoder = decoders.ByteLevel()
# initial_alphabet に 256 バイトすべてを入れておく。入れないとコーパスに出てこないバイトが [UNK] になる
trainer = trainers.BpeTrainer(vocab_size=3000, special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
tok.train_from_iterator(lines, trainer)

enc = tok.encode("Emma Woodhouse was unquestionably handsome.")
print(enc.tokens)
print(enc.ids)
print(tok.decode(enc.ids))

# 学習データ (Emma) にない文字も、バイトに分解されるので [UNK] にならずに元に戻せる
enc = tok.encode("café 東京 😋 {x}")
print(enc.tokens)
print(tok.decode(enc.ids))
```

```python
# Transformers のトークナイザとして保存・読み込み
from transformers import AutoTokenizer, PreTrainedTokenizerFast

fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]")
fast.save_pretrained("my_tokenizer")
print(AutoTokenizer.from_pretrained("my_tokenizer")("Hello Emma!"))
```

- 出力の decode 結果が小文字で、先頭に空白が付いているのは、正規化の `Lowercase()` と `add_prefix_space=True` のため。ByteLevel でもこれらを入れると原文には戻らない。GPT-2 のように大文字と小文字を区別して原文に戻したいなら、`Lowercase()` に加えて `NFKC()` も外し（NFKC は半角カナを全角に、`①` を `1` に変える）、`add_prefix_space=False` にする。
- `initial_alphabet` を指定しないと、語彙の初期値はコーパスに出てきたバイトだけになり、Byte-level BPE なのに `é` や日本語、絵文字が [UNK] になる。指定しておけば、Byte-level では `unk_token` は事実上使われない。
- WordPiece にするなら `models.WordPiece` + `trainers.WordPieceTrainer` + `pre_tokenizers.Whitespace()` + `decoders.WordPiece()` に差し替える。
- 既存モデルと同じ方式で作り直すだけなら `old_tokenizer.train_new_from_iterator(lines, vocab_size)` が最短。

## 事前学習モデルのトークナイザを使う（日本語 BERT） {hf_tokenizer_basics}

BERT などのモデルに入力するために、テキストをトークン ID 列に変換したい。逆に ID からテキストに戻したい。

```python
!pip install -q fugashi unidic-lite
```

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("tohoku-nlp/bert-base-japanese-v3")
text = "自然言語処理のクックブックを作っています。"

print(tokenizer.tokenize(text))                 # サブワード列
enc = tokenizer(text)                           # モデル入力 (dict)
print(enc["input_ids"])
print(tokenizer.convert_ids_to_tokens(enc["input_ids"]))  # [CLS] と [SEP] が付く
print(tokenizer.decode(enc["input_ids"]))
print(tokenizer.decode(enc["input_ids"], skip_special_tokens=True))
```

```python
print("語彙サイズ:", tokenizer.vocab_size)
print("特殊トークン:", tokenizer.special_tokens_map)
print("最大長:", tokenizer.model_max_length)
```

- 東北大 BERT は MeCab で単語分割してから WordPiece をかけるので `fugashi` と `unidic-lite` が必要。
- `##` は「前のトークンに続く」印。`decode` すると日本語でもトークン間に空白が入る（この章の「日本語 BERT のデコード結果から余分な空白を消す」を参照）。

## 日本語 BERT のデコード結果から余分な空白を消す {decode_ja_spaces}

日本語 BERT の `decode()` はトークン間に空白を入れてしまう。元の文のように連結したい。

```python
!pip install -q fugashi unidic-lite
```

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("tohoku-nlp/bert-base-japanese-v3")
ids = tokenizer("東京スカイツリーは634メートルです。")["input_ids"]
print(tokenizer.decode(ids, skip_special_tokens=True))

def decode_ja(ids):
    tokens = tokenizer.convert_ids_to_tokens(ids, skip_special_tokens=True)
    return "".join(t[2:] if t.startswith("##") else t for t in tokens)

print(decode_ja(ids))
```

- 単純に `.replace(" ", "")` すると英単語間の空白も消え、`decode_ja` でも MeCab の前処理段階で空白が落ちているため英単語間の空白は戻らない。ID 列から可逆に原文へ戻したい場合は SentencePiece や ByteLevel BPE を使い、元テキストが手元にありスパンを切り出したい場合は Fast トークナイザの `offset_mapping`（この章の「トークンと元テキストの文字位置を対応付ける (offset mapping)」）を使う。ただし東北大 BERT には Fast 版がないので、XLM-R など Fast トークナイザのあるモデルに限られる。

## パディングと切り詰めをしてバッチのテンソルを作る {padding_truncation}

長さの違う複数の文を、モデルに入れられる同じ長さのテンソルにまとめたい。

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
texts = ["短い文。", "これは少し長めの文で、トークン数が多くなります。", "This is an English sentence."]

batch = tokenizer(texts, padding=True, truncation=True, max_length=12, return_tensors="pt")
print(batch["input_ids"])
print(batch["attention_mask"])  # 1 = 本物のトークン、0 = パディング
```

```python
for name, kwargs in {
    "padding=True（バッチ内最長に合わせる）": dict(padding=True),
    "padding='max_length'": dict(padding="max_length", max_length=20),
    "truncation のみ": dict(truncation=True, max_length=8),
}.items():
    print(name, [len(x) for x in tokenizer(texts, **kwargs)["input_ids"]])
```

- 学習時は `padding=True` を tokenizer ではなく `DataCollatorWithPadding` に任せると、バッチごとに最短で済んで速い（動的パディング）。
- GPT 系の decoder-only モデルでバッチ生成 (`generate`) するときは、左パディングにする: `tokenizer.padding_side = "left"`。学習時は右パディングでも問題ない。

## 文ペアを 1 つの入力にまとめる {sentence_pair}

含意関係認識や質問応答のように、2 つの文をまとめてモデルに入力したい。

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-multilingual-cased")
enc = tokenizer("猫がマットの上で寝ている。", "動物が眠っている。")
print(tokenizer.decode(enc["input_ids"]))
print(enc["token_type_ids"])  # 0 = 1 文目, 1 = 2 文目
```

```python
# バッチの場合は 1 文目のリストと 2 文目のリストを渡す。2 文目（ここでは文書側）だけを切り詰める
questions = ["日本の首都は？", "富士山の高さは？"]
contexts = ["日本の首都は東京である。" * 20, "富士山は標高 3776 メートルの山である。" * 20]
batch = tokenizer(questions, contexts, truncation="only_second", max_length=32, padding=True)
print([len(x) for x in batch["input_ids"]])
print(tokenizer.decode(batch["input_ids"][0]))
```

- RoBERTa 系には `token_type_ids` がなく、`</s></s>` で区切るだけ。`tokenizer(a, b)` と書いておけばモデルに合った形式になる。

## トークンと元テキストの文字位置を対応付ける (offset mapping) {offset_mapping}

各トークンが原文の何文字目から何文字目に対応するかを知りたい（固有表現抽出や抽出型 QA の後処理）。

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("FacebookAI/xlm-roberta-base")
text = "山田さんは東京都立大学で教えています。"
enc = tokenizer(text, return_offsets_mapping=True)

for tok, (s, e) in zip(enc.tokens(), enc["offset_mapping"]):
    print(f"{tok:10} ({s:2},{e:2}) {text[s:e]!r}")
```

```python
# 文字位置 → トークン位置（例: 「東京都立大学」= text[5:11] のトークン範囲）
start_char, end_char = text.index("東京都立大学"), text.index("東京都立大学") + 6
start_tok, end_tok = enc.char_to_token(start_char), enc.char_to_token(end_char - 1)
print(start_tok, end_tok, enc.tokens()[start_tok:end_tok + 1])
```

- `return_offsets_mapping` は高速（Rust 実装）トークナイザでのみ使える。遅いトークナイザでは、指定してもエラーにならずに無視され、`offset_mapping` が返らない。`tokenizer.is_fast` で確認できる。
- 特殊トークンのオフセットは `(0, 0)` になる。
- SentencePiece 系（XLM-R など）では、単独の `▁` トークンが後ろの文字と同じ範囲を指すことがある（出力の `▁` と `山` がどちらも `(0, 1)`）。オフセットから文字スパンやトークンごとのラベルを作るときは、同じ文字を 2 回数えないように注意する。

## 単語単位のラベルをサブワードに揃える (word_ids) {word_ids}

単語ごとに付けたラベル（品詞・固有表現タグ）を、サブワード分割後のトークン列に対応させたい。

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
words = ["Hanako", "Yamada", "works", "at", "Hokkaido", "University", "."]
labels = ["B-PER", "I-PER", "O", "O", "B-ORG", "I-ORG", "O"]

enc = tokenizer(words, is_split_into_words=True)
print(enc.tokens())
print(enc.word_ids())
```

```python
# 各単語の先頭サブワードにだけラベルを付け、残りと特殊トークンは -100（損失計算で無視される）
label2id = {l: i for i, l in enumerate(sorted(set(labels)))}
aligned, prev = [], None
for wid in enc.word_ids():
    if wid is None or wid == prev:
        aligned.append(-100)
    else:
        aligned.append(label2id[labels[wid]])
    prev = wid
for tok, lab in zip(enc.tokens(), aligned):
    print(f"{tok:12}{lab}")
```

- 予測時も同じ `word_ids()` を使って、各単語の先頭サブワードの予測だけを取り出す。

## 語彙に新しいトークン・特殊トークンを追加する {add_tokens}

`<URL>` のような特殊トークンや、ドメイン固有の用語を 1 トークンとして扱えるようにしたい。

```python
from transformers import AutoModel, AutoTokenizer

name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModel.from_pretrained(name)

text = "check <URL> and ask <USER> about covid19 vaccine"
print(tokenizer.tokenize(text))
```

```python
n1 = tokenizer.add_special_tokens({"extra_special_tokens": ["<URL>", "<USER>"]})  # 分割も小文字化もされない
n2 = tokenizer.add_tokens(["covid19"])                                                 # 通常の語として追加
print("追加数:", n1, n2, "語彙サイズ:", len(tokenizer))
print(tokenizer.tokenize(text))

model.resize_token_embeddings(len(tokenizer))  # 埋め込み行列を広げる（忘れると範囲外アクセスで落ちる）
print(model.get_input_embeddings().weight.shape)
```

- 追加したトークンの埋め込みは、既存の埋め込みの平均・共分散をもつ正規分布から初期化される（transformers 4.46 以降の既定 `mean_resizing=True`。`False` なら従来の正規乱数）。どちらにしても意味は持たないので、ファインチューニングで学習させる必要がある。
- `extra_special_tokens` は transformers v5 での名前で、v4 までは `additional_special_tokens`。v5 でも旧名は受け付けられ、内部で新しい名前に変換される。v4 ではこのコードは `Key extra_special_tokens is not a special token` で落ちるので、旧名に替える。
- `tokenizer.vocab_size` は追加前のサイズのまま。追加後のサイズは `len(tokenizer)`。

## 未知語 ([UNK]) がどれくらい出るか調べる {unk_rate}

使おうとしているモデルのトークナイザが、手元のテキストをきちんと表現できているか確認したい。

```python
!pip install -q fugashi unidic-lite
```

```python
from transformers import AutoTokenizer

texts = ["𠮷野家で牛丼を食べた😋", "髙橋さんと﨑山さんが来た。", "한국어와 日本語 and English", "ｷﾀ━━━(ﾟ∀ﾟ)━━━!!", "普通の日本語の文です。"]

for name in ["tohoku-nlp/bert-base-japanese-v3", "google-bert/bert-base-multilingual-cased", "FacebookAI/xlm-roberta-base"]:
    tok = AutoTokenizer.from_pretrained(name)
    total, unk = 0, 0
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        total += len(ids)
        unk += sum(i == tok.unk_token_id for i in ids)
    print(f"{name:36} UNK 率 {unk / total:.1%} ({unk}/{total})")
    print("   ", tok.convert_ids_to_tokens(tok(texts[0], add_special_tokens=False)["input_ids"]))
```

- WordPiece は語彙にない文字を含む単語をまるごと `[UNK]` にする。XLM-R のような SentencePiece 系は、NFKC 正規化に加え未知文字単体だけが `<unk>` になるため UNK が抑えられる（完全に UNK をなくすには `byte_fallback=True` や Byte-level BPE が必要）。
- UNK が多い場合は、NFKC 正規化や異体字の置換などの前処理を検討する。

## トークン長の分布を調べて max_length を決める {token_length_dist}

データセットのトークン長がどのくらいかを調べて、切り詰め長 (`max_length`) を根拠をもって決めたい。

```python
import numpy as np
import nltk
nltk.download("movie_reviews", quiet=True)
from nltk.corpus import movie_reviews
from transformers import AutoTokenizer

texts = [movie_reviews.raw(f) for f in movie_reviews.fileids()[::4]]  # fileids() は neg → pos の順なので、間引いて両方から取る
tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")
lengths = np.array([len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]])

print("平均", lengths.mean().round(1), "中央値", np.median(lengths), "最大", lengths.max())
for p in [50, 90, 95, 99]:
    print(f"{p} パーセンタイル: {np.percentile(lengths, p):.0f}")
for L in [128, 256, 512]:
    print(f"max_length={L}: {(lengths <= L).mean():.1%} が切り詰めなしで収まる")
```

```python
import matplotlib.pyplot as plt

plt.hist(lengths, bins=50)
plt.axvline(512, color="red", linestyle="--", label="512")
plt.xlabel("tokens"); plt.ylabel("documents"); plt.legend(); plt.show()
```

- 95 パーセンタイルあたりを `max_length` にするのが定番。ただしこの例（映画評）では 95 パーセンタイルが 1573 トークンで、モデルの上限 512 を超える（512 で収まるのは 16.2%）。このように上限を超える場合は、先頭 + 末尾を残す・分割して集約するなどの対策が必要になる。

## トークン数を数える（LLM のコンテキスト長・料金の見積もり） {count_tokens}

テキストが LLM の何トークンになるかを数えたい。日本語と英語でトークン数がどれくらい違うかも知りたい。

```python
!pip install -q tiktoken
```

```python
import tiktoken

enc = tiktoken.get_encoding("o200k_base")  # GPT-4o 系の語彙
for text in ["Natural language processing is fun.", "自然言語処理は楽しい。", "吾輩は猫である。名前はまだ無い。"]:
    ids = enc.encode(text)
    print(len(text), "文字", len(ids), "トークン", [enc.decode([i]) for i in ids])
```

```python
# オープンなモデルは Hugging Face のトークナイザで数える
from transformers import AutoTokenizer

text = "自然言語処理は楽しい。吾輩は猫である。名前はまだ無い。"
for name in ["Qwen/Qwen2.5-0.5B-Instruct", "FacebookAI/xlm-roberta-base", "google/byt5-small"]:
    tok = AutoTokenizer.from_pretrained(name)
    print(f"{name:30} {len(tok(text, add_special_tokens=False)['input_ids'])} トークン")
```

- 1 文字が複数トークンに分かれると、トークン単体では表示できず `�` になる（上の「輩」）。
- 日本語は「1 文字 ≒ 1 トークン前後」、英語は「1 単語 ≒ 1.3 トークン」が大まかな目安。モデルによって大きく違うので実測する。
- API 型のモデルは各社が公式のトークン数カウント API を提供している。厳密な見積もりにはそちらを使う。
