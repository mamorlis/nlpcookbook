# 大規模言語モデル (LLM)

小さなオープンモデルを Colab 上で動かす。チャットとバッチ生成、vLLM による高速な生成、量子化、入力の長さによる待ち時間と生成速度の計測（最初のトークンまでの時間と KV キャッシュの効果）、プロンプトと推論の工夫（Chain-of-Thought、思考する LLM の思考の長さ）、構造化出力と制約付きデコーディング、関数の定義を渡して外部ツールを呼び出させるツール呼び出し、生成した広告文のプログラムによる検証。API で大きなモデルを使う方法は「LLM の API（Gemini と Claude）」の章、LLM の比較と性質の調べ方や LLM による評価は「LLM の評価と分析」の章、LoRA による指示チューニングや DPO・GRPO による調整は「LLM の学習と調整」の章、検索と組み合わせる方法は「RAG（検索拡張生成）」の章を参照。

## オープンな LLM とチャットする（チャットテンプレート） {llm_chat_local}

Hugging Face Hub の指示チューニング済みモデルを手元で動かして、システムプロンプト付きの対話をしたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"   # 0.5B の小型日本語モデル。CPU でも動く
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                                             device_map="auto" if torch.cuda.is_available() else None).eval()

def chat(messages, max_new_tokens=200, **kwargs):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id, **kwargs)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

messages = [
    {"role": "system", "content": "あなたは親切な日本語教師です。簡潔に答えてください。"},
    {"role": "user", "content": "「は」と「が」の違いを、例文を 1 つずつ挙げて説明してください。"},
]
reply = chat(messages)
print(reply)
```

```python
# 対話を続ける: これまでのやりとりをすべて messages に積んで渡す（モデル自体は状態を持たない）
messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": "今の説明を、小学生にもわかるように一文で言い直してください。"}]
print(chat(messages))
```

```python
# チャットテンプレートが実際に作る文字列を確認する
print(tokenizer.apply_chat_template(messages[:2], add_generation_prompt=True, tokenize=False))
```

- 0.5B のモデルは日本語としては流暢だが、内容は不正確なことが多い（上の説明も文法的には誤りを含む）。動作確認用と割り切り、実用には大きなモデルを使う。
- モデルごとに特殊トークンの形式が違う。自分で文字列を組み立てず、必ず `apply_chat_template` を使う。
- `add_generation_prompt=True` で「ここからアシスタントの発話」という印が末尾に付く。忘れるとモデルがユーザーの発話の続きを書いてしまう。
- 同じコードで、GPU があれば `Qwen/Qwen2.5-7B-Instruct`、`google/gemma-3-4b-it`、`sbintuitions/sarashina2.2-3b-instruct-v0.1` などのより大きなモデルに差し替えられる（sarashina 以外のモデルでは、`sp = ...` と `tokenizer.backend_tokenizer.model = ...` の sarashina 用の修正を消す）。
- sarashina2.2 のトークナイザーの不具合: transformers 5 系の `LlamaTokenizer` は、tokenizer.json のないこのモデルの tokenizer.model（SentencePiece の Unigram）を読み込むとき、BPE のトークナイザーに組み立て直してしまう。そのため、日本語の文の多くで分割が学習時と違うものになり、生成される文や、尤度・パープレキシティ、選択肢の尤度による分類の結果が変わる（エラーは出ないので気づきにくい）。上のコードでは、tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻している（sarashina2.2 の 0.5b・1b・3b、instruct もベースも同じ）。transformers 5.0〜5.23 で起きることを確認した。2026 年 12 月の Colab に入っている 5.24.1 でも直っていない。4.57 では正しく読み込まれるので、この修正は不要。上流で直れば不要になる。直したトークナイザーを `save_pretrained` で保存した場合は、`AutoTokenizer` ではなく `PreTrainedTokenizerFast.from_pretrained` で読み直す（`AutoTokenizer` で読むとまた壊れる）。

## 生成結果を出力されたそばから表示する（ストリーミング） {llm_streaming_local}

生成が終わるまで待たずに、出力されたそばから表示したい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer

name = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
model = AutoModelForCausalLM.from_pretrained(name).eval()

messages = [{"role": "user", "content": "自然言語処理とは何か、3 文で説明してください。"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)

streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)   # 標準出力に逐次表示
_ = model.generate(**inputs, max_new_tokens=120, do_sample=False, streamer=streamer, pad_token_id=tokenizer.eos_token_id)
```

```python
# 自分のコードで受け取りたい場合（Web アプリに流すなど）: 別スレッドで生成し、イテレータから読む
from threading import Thread
from transformers import TextIteratorStreamer

streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
thread = Thread(target=model.generate, kwargs=dict(**inputs, max_new_tokens=60, do_sample=False, streamer=streamer, pad_token_id=tokenizer.eos_token_id))
thread.start()
chunks = [chunk for chunk in streamer]
thread.join()
# かな・漢字・数字はトークンごとに届く。句読点やかっこなどの記号はためられ、たまっている間は空の文字列 "" が届く。表示では空のものを除く
texts = [chunk for chunk in chunks if chunk]
print(len(chunks), "個の断片のうち、空でないものは", len(texts), "個")
print(texts[:12])
print("つなげると:", "".join(texts))
```

ストリーマーは、トークンを文字列に戻した断片を順に渡す。transformers 5 系では、かな・漢字・数字はトークンごとにすぐ届く（上の出力の「を」「コンピュータ」「が」）。句読点やかっこなどの記号を含むときだけ、表示が崩れないよう、漢字で終わる断片か改行・空白が来るまでためられる（出力の `'（NLP）とは、自然'`）。TextIteratorStreamer では、ためている間は空の文字列が届くので、上のように除いて使う。transformers 4 系では、かなが続く間もためていたので、漢字で終わるところまでのまとまりで表示されていた。

## 複数のプロンプトをまとめてバッチ生成する {llm_batch_generation}

大量の入力を LLM で処理したい。1 件ずつ `generate` すると遅いので、バッチでまとめて生成したい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
import sentencepiece as spm
import time
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
model = AutoModelForCausalLM.from_pretrained(name).eval()
tokenizer.padding_side = "left"               # 生成モデルのバッチ処理では必ず左パディング
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

words = ["形態素解析", "機械翻訳", "固有表現抽出", "要約", "質問応答", "感情分析", "音声認識", "情報検索"]
prompts = [tokenizer.apply_chat_template([{"role": "user", "content": f"「{w}」を一文で説明してください。"}],
                                         add_generation_prompt=True, tokenize=False) for w in words]

@torch.no_grad()
def generate(batch):
    enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False)
    # stop_strings: 「。」が出たところで、その系列の生成を止める（一文だけ答えさせる）
    out = model.generate(**enc, max_new_tokens=60, do_sample=False, pad_token_id=tokenizer.pad_token_id,
                         stop_strings=["。"], tokenizer=tokenizer)
    return tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

t = time.perf_counter(); single = [generate([p])[0] for p in prompts]; t1 = time.perf_counter() - t
t = time.perf_counter(); batched = generate(prompts); t2 = time.perf_counter() - t
print(f"1 件ずつ: {t1:.1f} 秒 / バッチ: {t2:.1f} 秒")
for w, s in zip(words, batched):
    print(f"{w}: {s.strip()}")
```

- 右パディングのままだと、短いプロンプトの後ろにパディングが入り、その続きを生成することになって出力が壊れる。
- 「一文で」と頼んでも、モデルは二文、三文と続けることが多い。`stop_strings=["。"]` で最初の「。」で止め、`max_new_tokens` は長すぎる答えを打ち切る上限にしている。上限に達した答えは文の途中で切れる。
- バッチでは、全部の系列が止まるか上限に達するまで生成が続く（先に止まった系列はパディングで埋まる）。
- バッチ内の長さを揃える（長さでソートする）とパディングが減って効率が良い。
- 数万件以上を本格的に処理するなら、vLLM などの推論エンジン（連続バッチ処理）を使う。この章の「vLLM で大量のプロンプトをまとめて高速に生成する」を参照。

## vLLM で大量のプロンプトをまとめて高速に生成する {vllm_generation gpu}

この章の「複数のプロンプトをまとめてバッチ生成する」よりも多くの入力を、もっと速く処理したい。推論エンジンの vLLM で手元のモデルを動かし、transformers の `generate` と速度と出力を比べたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
# vLLM 0.34.0 は torch 2.14.0 を指定しているので、Colab の torch 2.14.1 が入れ替わる（Colab で 2〜4 分。pip が依存関係の衝突を表示するが、このレシピは動く）
# 新しいランタイムで、torch を import する前に実行する（すでに import していたらランタイムを再起動する）
!pip install -q vllm==0.34.0

# 依存ライブラリ (nvidia-cutlass-dsl) は .pth ファイルで import の検索パスを足すが、.pth は Python の起動時にしか読まれない。
# このままだと vLLM の起動中に「No module named 'cutlass'」で止まるので、ランタイムを再起動するか、次の 2 行で読み直す
import site
for d in site.getsitepackages() + [site.getusersitepackages()]: site.addsitedir(d)
```

```python
import gc, json, os, shutil, time
os.environ["VLLM_LOGGING_LEVEL"] = "ERROR"   # vLLM の INFO と WARNING のログ（エンジンの起動のたびに十数行）を出さない。vLLM を import する前に設定する
import pandas as pd
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
import vllm
from transformers import AutoModelForCausalLM, AutoTokenizer

print("torch", torch.__version__, "/ vLLM", vllm.__version__)
torch.manual_seed(0)
name = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"   # SB Intuitions、MIT ライセンス
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
tokenizer.padding_side = "left"
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if BF16 else torch.float16, device_map="auto").eval()

# この章の「複数のプロンプトをまとめてバッチ生成する」の 8 語を 16 語に増やし、4 種類の質問と組み合わせた 64 件
words = ["形態素解析", "機械翻訳", "固有表現抽出", "要約", "質問応答", "感情分析", "音声認識", "情報検索",
         "構文解析", "単語埋め込み", "言語モデル", "文書分類", "対話システム", "文字認識", "照応解析", "かな漢字変換"]
templates = ["「{}」を一文で説明してください。", "「{}」の具体的な使い道を一つ挙げてください。",
             "「{}」を小学生にもわかるように説明してください。", "「{}」の難しいところは何ですか。簡潔に答えてください。"]
conversations = [[{"role": "user", "content": t.format(w)}] for w in words for t in templates]
prompts = [tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in conversations]
MAX_NEW = 128
REP = 1.05   # モデルの generation_config.json の値。transformers は自動で使うが、vLLM は SamplingParams で指定しないと使わない

@torch.no_grad()
def hf_generate(batch):
    """貪欲法で生成し、生成したトークン ID の列（パディングと文末記号を除く）を返す"""
    enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=REP, pad_token_id=tokenizer.pad_token_id)
    return [[t for t in row if t not in (tokenizer.pad_token_id, tokenizer.eos_token_id)] for row in out[:, enc["input_ids"].shape[1]:].tolist()]

results = {}
def record(label, outs, seconds):
    n_tok = sum(len(o) for o in outs)
    results[label] = {"件数": len(outs), "秒": seconds, "1 件あたりの秒": seconds / len(outs), "出力トークン/秒": n_tok / seconds}

hf_generate(prompts[:2])                                 # 1 回目は準備に時間がかかるので、計測の前に動かしておく
torch.cuda.synchronize(); t = time.perf_counter()
hf_single = [hf_generate([p])[0] for p in prompts[:8]]   # 1 件ずつは時間がかかるので先頭の 8 件だけ
torch.cuda.synchronize(); record("transformers 1 件ずつ", hf_single, time.perf_counter() - t)
t = time.perf_counter()
hf_batch = hf_generate(prompts)                          # 64 件を 1 回のバッチで
torch.cuda.synchronize(); record("transformers バッチ", hf_batch, time.perf_counter() - t)
print(pd.DataFrame(results).T.round(2).to_string())
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

```python
from vllm import LLM, SamplingParams
from vllm.tokenizers import get_tokenizer

def gpu_memory():
    """GPU 全体の使用量 (GB)。Colab では GPU を 1 人で使うので、このノートブックと vLLM のエンジン（子プロセス）の合計になる"""
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 1e9

del model; gc.collect(); torch.cuda.empty_cache()        # transformers のモデルを GPU から外して、vLLM に場所を空ける

# vLLM も transformers の AutoTokenizer でトークナイザーを読むので、同じ不具合が起きる
s = "東京都千代田区の国立国会図書館に行った。"
print("vLLM が既定で読むトークナイザー:", get_tokenizer(name).encode(s, add_special_tokens=False))
print("SentencePiece（学習時と同じ分割）:", sp.encode(s))

# 直したトークナイザーを保存して vLLM に渡す。AutoTokenizer で読み直すと tokenizer_config.json の
# LlamaTokenizer として組み立て直されてまた壊れるので、tokenizer.json をそのまま使うクラスに書き換える
tok_dir = "sarashina_tokenizer"
tokenizer.save_pretrained(tok_dir)
cfg = json.load(open(f"{tok_dir}/tokenizer_config.json"))
cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
json.dump(cfg, open(f"{tok_dir}/tokenizer_config.json", "w"), ensure_ascii=False, indent=1)
shutil.copy(hf_hub_download(name, "config.json"), tok_dir)   # ないと vLLM がこのディレクトリの config.json を探して ERROR を表示する（動作は変わらない）

t = time.perf_counter()
llm = LLM(name, tokenizer=tok_dir,
          dtype="bfloat16" if BF16 else "float16",   # T4 は bfloat16 に非対応なので float16 にする
          max_model_len=2048,                        # 1 件の最大の長さ（プロンプト + 出力）。既定はモデルの上限 (8192)
          gpu_memory_utilization=0.6,                # GPU メモリ全体のうち vLLM が使う割合（モデル、CUDA グラフ、KV キャッシュ）。既定は 0.9
          seed=0)
print(f"起動 {time.perf_counter() - t:.0f} 秒、GPU メモリ {gpu_memory():.1f} GB")   # torch.compile と CUDA グラフの準備をするので時間がかかる（Colab で 2〜5 分）
print("vLLM のトークナイザーの分割が SentencePiece と一致:", llm.get_tokenizer().encode(s, add_special_tokens=False) == sp.encode(s))
```

```python
# 貪欲法 (temperature=0)。max_tokens の既定は 16 なので必ず指定する
greedy = SamplingParams(temperature=0, max_tokens=MAX_NEW, repetition_penalty=REP)
ids = lambda outs: [[t for t in o.outputs[0].token_ids if t != tokenizer.eos_token_id] for o in outs]

llm.chat(conversations[:2], greedy, use_tqdm=False)     # 1 回目は準備に時間がかかるので、計測の前に動かしておく
t = time.perf_counter()
vl_single = [ids(llm.chat([c], greedy, use_tqdm=False))[0] for c in conversations[:8]]
record("vLLM 1 件ずつ", vl_single, time.perf_counter() - t)
t = time.perf_counter()
outs = llm.chat(conversations, greedy, use_tqdm=False)  # llm.chat はチャットテンプレートを当ててから生成する
vl_batch = ids(outs)
record("vLLM まとめて", vl_batch, time.perf_counter() - t)
print(pd.DataFrame(results).T.round(2).to_string())

# 入力: llm.chat が作ったトークン列は、transformers の apply_chat_template と同じか
enc = [tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
print("\nプロンプトのトークン列が一致:", sum(o.prompt_token_ids == e for o, e in zip(outs, enc)), "/", len(outs))
# 出力: transformers のバッチ生成と vLLM の出力が一致するか。違う場合は何トークン目から分かれたか
def prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
same = [a == b for a, b in zip(hf_batch, vl_batch)]
split = [prefix(a, b) for a, b, s in zip(hf_batch, vl_batch, same) if not s]
print(f"出力が完全に一致: {sum(same)} / {len(same)} 件。一致しない {len(split)} 件で分かれた位置（トークン目）: {sorted(split)}")
print(f"transformers の 1 件ずつとバッチの一致: {sum(a == b for a, b in zip(hf_single, hf_batch))} / 8 件、"
      f"vLLM の 1 件ずつとまとめての一致: {sum(a == b for a, b in zip(vl_single, vl_batch))} / 8 件")
diff = [k for k, s in enumerate(same) if not s]
i = diff[0] if diff else 0
print("\n例:", conversations[i][0]["content"])
print("  transformers:", tokenizer.decode(hf_batch[i]))
print("  vLLM        :", outs[i].outputs[0].text)
```

```python
# 1 つのプロンプトから複数の候補を作る: n で本数、temperature と top_p で多様さ、seed で再現性を決める
sampling = SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=MAX_NEW, repetition_penalty=REP, seed=0)
llm.chat(conversations[:2], sampling, use_tqdm=False)   # 計測の前に動かしておく
t = time.perf_counter()
outs_n = llm.chat(conversations, sampling, use_tqdm=False)
seconds = time.perf_counter() - t
n_tok = sum(len(c.token_ids) for o in outs_n for c in o.outputs)
print(f"64 件 × 4 本 = {sum(len(o.outputs) for o in outs_n)} 本: {seconds:.1f} 秒、{n_tok / seconds:.0f} トークン/秒")
print("4 本がすべて違う文になったプロンプト:", sum(len({c.text for c in o.outputs}) == 4 for o in outs_n), "/", len(outs_n))
outs_n2 = llm.chat(conversations, sampling, use_tqdm=False)   # 同じ設定でもう一度
print("もう一度実行して 4 本とも同じだったプロンプト:",
      sum([c.text for c in a.outputs] == [c.text for c in b.outputs] for a, b in zip(outs_n, outs_n2)), "/", len(outs_n))
print("\n" + conversations[0][0]["content"])
for c in outs_n[0].outputs:
    print(" -", c.text.replace("\n", " ")[:80])
print(f"\nGPU メモリの使用量（このノートブックと vLLM のエンジン）: {gpu_memory():.1f} GB")
```

```python
# enforce_eager=True: CUDA グラフを作らずに 1 演算ずつ実行する。起動は速いが、生成は遅くなる
del llm; gc.collect(); torch.cuda.empty_cache()          # 前のエンジンを止めて GPU を空ける
print(f"止めたあとの GPU メモリ: {gpu_memory():.1f} GB")
t = time.perf_counter()
llm = LLM(name, tokenizer=tok_dir, dtype="bfloat16" if BF16 else "float16", max_model_len=2048,
          gpu_memory_utilization=0.6, enforce_eager=True, seed=0)
startup = time.perf_counter() - t
llm.chat(conversations[:2], greedy, use_tqdm=False)
t = time.perf_counter()
vl_eager = ids(llm.chat(conversations, greedy, use_tqdm=False))
record("vLLM まとめて (enforce_eager)", vl_eager, time.perf_counter() - t)
print(f"起動 {startup:.0f} 秒、GPU メモリ {gpu_memory():.1f} GB")
print(pd.DataFrame(results).T.round(2).to_string())
print("CUDA グラフありとの出力の一致:", sum(a == b for a, b in zip(vl_batch, vl_eager)), "/", len(vl_eager))
```

- vLLM (Kwon et al., 2023) は、KV キャッシュをブロック単位で管理する PagedAttention と、終わった系列の空きにすぐ次の入力を入れる連続バッチ処理 (continuous batching) で、多数の入力を GPU にすき間なく流す推論エンジンである（Apache 2.0 ライセンス）。T4 (compute capability 7.5) は bfloat16 と FlashAttention に対応していないので `dtype="float16"` にし、アテンションは vLLM が自動で Triton の実装 (TRITON_ATTN) を選ぶ。上の出力は Colab の T4 で実行したものである。
- インストール: vLLM 0.34.0 は torch の版を固定しているので、Colab の torch 2.14.1 が 2.14.0 に入れ替わり、huggingface-hub なども上がる（pip が依存関係の衝突を表示する）。新しいランタイムで最初に実行すれば再起動は要らないが、依存ライブラリが .pth ファイルで足す検索パスを `site.addsitedir` で読み直す必要がある（ないと、エンジンの起動中に `No module named 'cutlass'` で止まった）。一般に、読み込み済みの torch は入れ替えられないので、先に torch を import していたらランタイムを再起動する。vLLM はエンジンの起動のたびに INFO と WARNING のログを十数行表示するので、vLLM を import する前に環境変数 `VLLM_LOGGING_LEVEL` を `ERROR` にして抑えた（起動時の設定などを確かめたいときは `INFO` にする）。
- 速度（同じ 64 件、貪欲法、最大 128 トークン）: transformers は 1 件ずつで 1 件あたり 3.08 秒、64 件のバッチで 1,490 トークン/秒、vLLM は 1 件ずつで 0.78 秒、まとめて 2,348 トークン/秒（transformers のバッチの約 1.6 倍）だった。ただし vLLM の起動に 120 秒かかった（torch.compile と CUDA グラフの準備）ので、数十件を一度だけ処理するなら transformers のバッチ生成で足りる。一般に、件数が多く、出力の長さがばらつくほど vLLM が有利になる。時間は Colab の T4 で測った目安で、GPU によって大きく変わる（T4 より速い別の GPU で実行したときは、vLLM のまとめての生成が transformers のバッチの約 4.8 倍だった）。
- 出力の一致: `llm.chat` が作ったプロンプトのトークン列は 64 件すべてで `apply_chat_template` と同じだったが、どちらも貪欲法なのに生成した文が完全に一致したのは 50 / 64 件で、残りは 15〜123 トークン目で分かれた（例では、形態素解析の説明に出す例文から違っている）。float16 ではアテンションの実装やバッチの組み方で末尾の桁が変わり、確率がほぼ同じ候補の順位が入れ替わるためで、同じ方式でも 1 件ずつとまとめての一致は vLLM で 7 / 8 件、transformers で 6 / 8 件だった。vLLM に切り替えたら評価をやり直す。
- トークナイザー: vLLM も transformers の `AutoTokenizer` で読むので、sarashina2.2 では同じ不具合が起きる（上の出力の「東京都千代田区の」の分割）。直したトークナイザーを保存し、`tokenizer_config.json` のクラスを `PreTrainedTokenizerFast` に書き換えて `tokenizer=` に渡すと、SentencePiece と一致した。不具合の内容は、この章の「オープンな LLM とチャットする（チャットテンプレート）」の注意書きを参照。モデルは sarashina2.2-0.5b-instruct（SB Intuitions、MIT ライセンス）。
- `SamplingParams`: `max_tokens` の既定は 16 で、指定しないと出力が途中で切れる。`SamplingParams` を渡さないときだけモデルの generation_config.json（temperature 0.7、top_p 0.9、repetition_penalty 1.05）が既定値になるので、渡すときは必要な値をすべて書く。`n=4` では 256 本を 10.9 秒（2,468 トークン/秒）で作り、64 件すべてで 4 本が別の文になった。`seed=0` で同じ呼び出しをもう一度実行すると、同じ 4 本になったのは 52 / 64 件で、12 件は違う文になった。float16 の計算の揺れで変わることがあるので、完全な再現は前提にしない。
- GPU メモリ: vLLM は起動時に `gpu_memory_utilization`（GPU 全体に対する割合。既定は 0.9）の分を先に確保し、モデルと CUDA グラフの残りを KV キャッシュにする。ここでは 0.6（T4 で約 9.5GB）にし、transformers のモデルは先に GPU から外した。このノートブックと vLLM のエンジンの分だけを数えると最大 9.7 GB、`del llm` の後は 0.2 GB だった。起動時に「No available memory for the cache blocks」で止まったら、`gpu_memory_utilization` を上げるか `max_model_len` を下げる。
- `enforce_eager=True` にすると、起動は 65 秒と短くなったが、生成は 1,681 トークン/秒と既定（CUDA グラフあり）の約 7 割になった。確保するメモリは変わらず（起動の直後にどちらも 9.4 GB）、CUDA グラフの分は KV キャッシュに回る。出力の一致は 53 / 64 件だった。試行錯誤の段階など、起動の速さを優先するときに使う。

## LLM を 4bit 量子化して少ないメモリで動かす {llm_4bit gpu}

7B クラスのモデルを Colab の T4 GPU（16GB。使えるのは約 15GB）で余裕を持って動かしたい。

```python
!pip install -q bitsandbytes accelerate
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

name = "Qwen/Qwen2.5-7B-Instruct"
quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",               # 正規分布を仮定した 4bit 量子化
    bnb_4bit_compute_dtype=torch.float16,    # 計算は 16bit で行う（T4 は bfloat16 に非対応なので float16）
    bnb_4bit_use_double_quant=True,          # 量子化の定数も量子化して、さらに節約
)
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, quantization_config=quant, device_map="auto")
print(f"メモリ使用量: {model.get_memory_footprint() / 1e9:.1f} GB")   # float16 なら約 15GB → 4bit で約 5.5GB
```

```python
messages = [{"role": "user", "content": "形態素解析とサブワード分割の違いを 3 行で説明してください。"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
with torch.no_grad():
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False)
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
print(f"GPU メモリの最大: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")   # PyTorch が確保した分。T4 の 15GB に余裕で収まる
```

- 4bit 量子化による精度の低下は、多くのタスクでわずか。「大きなモデルの 4bit」は「小さなモデルの 16bit」より良いことが多い。実際に測った結果は、LLM の評価と分析の章の「量子化で LLM の性能がどれだけ落ちるかを測る（bitsandbytes と GGUF）」を参照。
- bitsandbytes の 4bit 量子化は主に CUDA (NVIDIA GPU) 向け（近年は CPU や ROCm 等へのマルチバックエンド対応も進んでいる）。CPU や Mac で手軽に動かすなら、GGUF 形式 + llama.cpp (Ollama) を使う。
- 速度は 16bit より遅くなる。メモリに収まるなら `dtype=torch.float16` で普通に読み込むほうが速い。
- A100 や L4 など bfloat16 に対応した GPU（Ampere 以降）なら、`bnb_4bit_compute_dtype=torch.bfloat16` のほうが数値的に安定する。

## 長い質問で最初の応答とその後の生成がどれだけ遅くなるか測る {llm_prefill_decode gpu}

RAG で参考文書を増やしたときの待ち時間を調べたい。小型 LLM に長さだけを変えた入力を渡し、最初の 1 トークンを返すまでと、続く 31 トークンを生成する区間を分けて測る。

```python
import time
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if not torch.cuda.is_available():
    raise RuntimeError("Colab のランタイムを GPU に変更してください")
print(torch.cuda.get_device_name())
name = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
context = tok.encode("この図書館は午前九時に開館します。", add_special_tokens=False)
question = tok.encode("質問：この図書館の開館時刻は？", add_special_tokens=False)

def make_input(length):
    n = length - len(question)
    prefix = (context * (n // len(context) + 1))[:n]
    return torch.tensor([prefix + question], device="cuda")
```

```python
@torch.inference_mode()
def measure(ids, cached):
    # 入力はあらかじめ GPU に置き、トークン化・転送を計測から外す。
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    out = model(ids, use_cache=cached, logits_to_keep=1)
    token = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    first = time.perf_counter()
    for _ in range(31):
        if cached:
            out = model(token, past_key_values=out.past_key_values, use_cache=True, logits_to_keep=1)
        else:
            ids = torch.cat([ids, token], dim=1)
            out = model(ids, use_cache=False, logits_to_keep=1)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - first
    return {"初回 ms": (first - start) * 1000, "続き token/s": 31 / elapsed,
            "ピーク MiB": torch.cuda.max_memory_allocated() / 2**20}

rows = []
for length, cached in [(128, True), (512, True), (2048, True), (128, False), (2048, False)]:
    ids = make_input(length)
    measure(ids, cached)  # 同じ条件でウォームアップ
    runs = pd.DataFrame([measure(ids, cached) for _ in range(3)])
    rows.append({"入力トークン": length, "KV キャッシュ": cached, **runs.median().to_dict()})
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

- 入力には同じ参考文を繰り返し、末尾に同じ質問を置く。貪欲法で文末記号が出ても 32 トークンまで続け、出力長を固定する。表は 3 回の中央値。
- キャッシュありの 3 行では、質問全体を処理する最初の待ち時間と、その後の生成速度を別々に読む。ピークはモデルの重みを含む PyTorch の割り当て量。
- キャッシュなしの 2 行（128 トークンと 2048 トークン）は、毎回全文を入力し直す場合である。過去のキーと値を GPU に残して次の 1 トークンだけを入力する、同じ長さのキャッシュありの行と、時間とメモリを比べる。
- 結果の読み方: キャッシュありでは、最初の待ち時間は入力が 128 → 2048 トークンで 28 → 107 ms に伸びるが、続きの速度は約 41 token/s で変わらない。キャッシュなしでは、毎回全文を入力し直すので入力が長いほど遅くなり、128 トークンで 30 token/s、2048 トークンでは 8 token/s（1 トークンあたり約 125 ms で、最初の待ち時間とほぼ同じ）まで落ちた。0.5B のモデルでは 1 ステップ約 24 ms の大半が入力の長さによらない固定の処理なので、短い入力では差が小さく、長い入力ほど KV キャッシュの効果が大きい。

## Few-shot プロンプトでテキストを分類する {llm_few_shot}

学習なしで、いくつかの例をプロンプトに入れるだけで LLM に分類させたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
model = AutoModelForCausalLM.from_pretrained(name).eval()

def chat(messages, max_new_tokens=10):
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

INSTRUCTION = "次のレビューの感情を「ポジティブ」「ネガティブ」のどちらかで答えてください。ラベルだけを出力してください。"
examples = [("料理がとても美味しくて、店員さんも親切でした。", "ポジティブ"), ("1 時間待たされた上に、注文を間違えられた。", "ネガティブ"),
            ("値段のわりに量が少なくてがっかり。", "ネガティブ"), ("雰囲気が良く、また来たいと思った。", "ポジティブ")]

def build(text, shots):
    messages = [{"role": "system", "content": INSTRUCTION}]
    for x, y in shots:               # 例は「ユーザーの入力 → アシスタントの出力」の対話として与える
        messages += [{"role": "user", "content": x}, {"role": "assistant", "content": y}]
    return messages + [{"role": "user", "content": text}]

tests = [("最高の体験でした。友人にも勧めたい。", "ポジティブ"), ("二度と行きません。", "ネガティブ"), ("部屋が汚く、対応も最悪だった。", "ネガティブ"),
         ("期待以上のサービスに感動した。", "ポジティブ"), ("可もなく不可もなく、といったところ。でも駅から近いのは助かる。", "ポジティブ"),
         ("写真と全然違う料理が出てきた。", "ネガティブ")]
for n_shots in [0, 4]:
    preds = [chat(build(t, examples[:n_shots])) for t, _ in tests]
    acc = sum(p.startswith(g) for p, (_, g) in zip(preds, tests)) / len(tests)
    print(f"{n_shots}-shot: 正解率 {acc:.2f}  出力: {preds}")
```

- 例があると、出力の「形式」が揃う（ゼロショットでは余計な説明や記号が付くことがある。ここでは 1 件にかぎかっこが付いただけだった）。
- 0-shot と 4-shot の正解率の差 (0.83 → 1.00) は 1 問で、それも「可もなく不可もなく、といったところ。でも駅から近いのは助かる。」という中立とも読める文である。6 問では偶然と区別できないので、効果を確かめるなら件数を増やす。
- 例の選び方と順序で結果が変わる。ラベルの偏りがあると、その多数派ラベルに引っ張られる。
- 出力は必ず後処理する（前後の空白や句点を除く、想定外の出力を検出する）。次項のように尤度で選ばせる方法もある。
- 翻訳で few-shot の例と前後の文脈を与えたときの違いを比べた例は、機械翻訳の章の「LLM で日英・英日翻訳して NLLB と比べる（ゼロショット、few-shot、前後の文脈）」を参照。

## 選択肢の尤度を比べて LLM に分類させる {llm_choice_scoring}

LLM に自由に生成させると、選択肢以外の答えや余計な文が返ってくる。各選択肢の生成確率を直接比べて、必ず選択肢の中から選ばせたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "sbintuitions/sarashina2.2-0.5b-instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
model = AutoModelForCausalLM.from_pretrained(name).eval()

@torch.no_grad()
def loglik(messages, choices):
    """各選択肢を応答として続けたときの対数尤度"""
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
    scores = []
    for c in choices:
        choice_ids = tokenizer(c, add_special_tokens=False, return_tensors="pt")["input_ids"]
        ids = torch.cat([prompt_ids, choice_ids], dim=1)
        logp = model(ids).logits[0, prompt_ids.shape[1] - 1:-1].log_softmax(-1)      # 選択肢の各トークンの予測分布
        scores.append(logp[torch.arange(choice_ids.shape[1]), choice_ids[0]].sum().item())
    return torch.tensor(scores)

labels = ["ポジティブ", "ネガティブ"]
ask = lambda text: [{"role": "user", "content": f"次のレビューの感情を「ポジティブ」「ネガティブ」のどちらかで答えてください。\n\nレビュー: {text}"}]

texts = ["最高の体験でした。友人にも勧めたい。", "二度と行きません。", "部屋が汚く、対応も最悪だった。", "期待以上のサービスに感動した。",
         "写真と全然違う料理が出てきた。", "値段は高いが、それだけの価値はある。"]
for text in texts:
    probs = loglik(ask(text), labels).softmax(0)
    print(labels[probs.argmax()], [round(p, 3) for p in probs.tolist()], text)
```

```python
# 較正: 中身のない入力に対するスコア（= モデルがもともと持っているラベルの偏り）を差し引く
prior = loglik(ask("（なし）"), labels)
print("偏り:", dict(zip(labels, [round(p, 3) for p in prior.softmax(0).tolist()])))
for text in texts:
    probs = (loglik(ask(text), labels) - prior).softmax(0)
    print(labels[probs.argmax()], [round(p, 3) for p in probs.tolist()], text)
```

- 出力が必ず選択肢のどれかになり、確信度（確率）も得られる。生成させた文字列を解析する必要がない。
- モデルは特定のラベルを好む偏りを持つ。この例でも較正なしでは 6 文すべてが「ポジティブ」になり、ネガティブの 3 文を誤った (3/6)。内容のない入力でのスコアを差し引く「文脈較正」(Zhao et al., 2021) をすると 5/6 になったが、偏りを引きすぎて「値段は高いが、それだけの価値はある。」がネガティブに反転した。
- 較正は 1 つの空入力に頼ると、その入力自体の癖も差し引いてしまう。Zhao らは「N/A」や空文字列など複数の内容のない入力の平均を使っている。6 文の結果で手法の良し悪しは言えないので、ラベル付きの数百文で較正の前後を比べる。
- トークン数の多い選択肢は不利になる。長さで割る、あるいは選択肢を「A」「B」「C」のような 1 トークンの記号にして回避する。
- API 経由のモデルでは対数尤度が取れないことが多い。その場合は構造化出力 (enum) で選択肢を制約する（LLM の API の章の「Gemini に決まった形式（JSON スキーマ）で出力させる」「Claude に決まった形式（JSON スキーマ）で出力させる」を参照）。

## プロンプトをテンプレートで管理し、似た例を動的に選ぶ {prompt_template}

プロンプトをコードに直書きせずテンプレートとして管理したい。Few-shot の例を、入力に似たものから自動で選びたい。

```python
!pip install -q jinja2
```

```python
from jinja2 import Template

TEMPLATE = Template("""あなたは日本語学習者の作文を添削する教師です。
誤りを訂正した文だけを出力してください。誤りがなければ、そのまま出力してください。
{% if examples %}
{% for ex in examples -%}
入力: {{ ex.src }}
出力: {{ ex.tgt }}

{% endfor -%}
{% endif %}入力: {{ text }}
出力:""")

examples = [
    {"src": "私は学校を行きます。", "tgt": "私は学校に行きます。"},
    {"src": "昨日は雨が降ります。", "tgt": "昨日は雨が降りました。"},
    {"src": "この本は面白いでした。", "tgt": "この本は面白かったです。"},
    {"src": "友達に会うために駅で行った。", "tgt": "友達に会うために駅に行った。"},
    {"src": "日本の食べ物が美味しいと思います。", "tgt": "日本の食べ物は美味しいと思います。"},
    {"src": "静かの部屋で勉強します。", "tgt": "静かな部屋で勉強します。"},
]
print(TEMPLATE.render(text="図書館を勉強しました。", examples=examples[:2]))
```

```python
# 入力に似た例を埋め込みの類似度で選ぶ (kNN few-shot)
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-small")
ex_emb = model.encode(["query: " + e["src"] for e in examples], normalize_embeddings=True)

def select(text, k=2):
    sims = ex_emb @ model.encode("query: " + text, normalize_embeddings=True)
    return [examples[i] for i in sims.argsort()[::-1][:k]][::-1]   # 最も似た例を入力の直前に置く

for text in ["この映画は楽しいでした。", "公園を散歩に行きました。", "きれいの花が咲いています。"]:
    print(text, "→ 選ばれた例:", [e["src"] for e in select(text)])
```

- テンプレートを別ファイル（`prompts/gec_v2.j2` など）にしてバージョン管理すると、実験の再現と比較がしやすい。
- 入力に似た例を選ぶと、固定の例より精度が上がることが多い。ただし似た例の答えをそのまま真似る傾向も出る。
- 文埋め込みの類似度が測るのは話題や語の近さで、誤りの種類の近さではない。出力の 3 文目「きれいの花が咲いています。」には、同じ「な / の」の誤りの「静かの部屋で勉強します。」ではなく、別の種類の誤りや誤りのない例が選ばれている。誤りの種類をそろえたいなら、誤りのタイプを付けた例から選ぶ。

## 指示文の言語を変えて LLM の出力がどう変わるか比べる {prompt_language gpu}

日本語のデータを LLM に処理させるとき、指示文（プロンプト）を日本語で書くのと英語で書くのとで、結果が変わるかを確かめたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
!pip install -q datasets
```

```python
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "sbintuitions/sarashina2.2-3b-instruct-v0.1"
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
llm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if BF16 else torch.float16, device_map="auto").eval()

ds = load_dataset("sbintuitions/JCommonsenseQA", split="validation").shuffle(seed=0).select(range(150))     # 5 択の常識問題
print(ds[0])

@torch.no_grad()
def choose(prompt, n_choices=5):
    """選択肢の番号（1〜5） のうち、次に出る確率が最も高いものを答えとする"""
    digits = [tokenizer(str(i), add_special_tokens=False)["input_ids"][-1] for i in range(1, n_choices + 1)]
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(llm.device)
    return int(llm(ids).logits[0, -1, digits].argmax())
```

```python
def body(ex):
    return "\n".join(f"{i + 1}. {ex[f'choice{i}']}" for i in range(5))

PROMPTS = {
    "日本語の指示": lambda ex: f"次の質問に対して、最も適切な選択肢の番号を 1 つだけ答えてください。\n\n質問: {ex['question']}\n{body(ex)}\n\n答えの番号:",
    "英語の指示": lambda ex: f"Answer the following question by choosing the most appropriate option. Reply with the number only.\n\nQuestion: {ex['question']}\n{body(ex)}\n\nAnswer:",
    "日本語の指示（言い回しを変える）": lambda ex: f"{ex['question']}\n\n選択肢:\n{body(ex)}\n\n正しいものを選び、番号だけで答えよ。",
    "英語の指示（言い回しを変える）": lambda ex: f"{ex['question']}\n\nOptions:\n{body(ex)}\n\nWhich option is correct? Output only its number.",
}
predictions = {label: [choose(make(ex)) for ex in ds] for label, make in PROMPTS.items()}
gold = np.array(ds["label"])
print(pd.Series({label: (np.array(p) == gold).mean() for label, p in predictions.items()}).round(3).to_string())
```

```python
# 差は偶然の範囲か: ブートストラップで正解率の差の信頼区間を求める
rng = np.random.default_rng(0)
def diff_ci(a, b, n=2000):
    a, b = np.array(predictions[a]) == gold, np.array(predictions[b]) == gold
    idx = rng.integers(0, len(gold), (n, len(gold)))
    d = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    return round(float(a.mean() - b.mean()), 3), np.percentile(d, [2.5, 97.5]).round(3).tolist()

print("日本語 − 英語:", diff_ci("日本語の指示", "英語の指示"))
print("日本語どうし（言い回しの違い）:", diff_ci("日本語の指示", "日本語の指示（言い回しを変える）"))
print("英語どうし（言い回しの違い）:", diff_ci("英語の指示", "英語の指示（言い回しを変える）"))
agree = pd.DataFrame({a: {b: (np.array(predictions[a]) == np.array(predictions[b])).mean() for b in predictions} for a in predictions})
print("予測の一致率:"); print(agree.round(2).to_string())
```

- 多言語の LLM では「指示は英語のほうが良い」と言われることがあるが、モデルとタスクによる。日本語を中心に学習されたモデルでは、日本語の指示のほうが良いか、差がないことが多い。ここでは英語の指示のほうが 1 ポイントほど高いが、差の信頼区間は 0 をまたいでおり、差があるとは言えない（T4 と同じ float16 で実行した値）。
- 言語の違いによる差が、同じ言語の中での言い回しの違いによる差より大きいかどうかを見る。言い回しを変えただけで同じくらい変動するなら、「言語の効果」とは言えない。
- 公平に比べるのは難しい。英語の指示を機械翻訳して日本語にすると、不自然な日本語（翻訳調）になり、日本語側が不利になる。それぞれの言語で自然に書いた指示どうしを比べる。
- 150 問程度では、数ポイントの差は誤差の範囲に入る。信頼区間が 0 をまたいでいたら、差があるとは言えない。信頼区間の求め方は評価指標と統計的検定の章の「ブートストラップ法で評価値の信頼区間を求める」を参照。
- 出力の言語にも影響する。英語で指示すると、日本語の入力に対しても英語で答え始めることがある。出力の言語を明示する。

## 考える過程を書かせて LLM に算数の文章題を解かせる（Chain-of-Thought と self-consistency） {llm_reasoning gpu}

算数の文章題のように何段階かの計算が要る問題で、LLM にいきなり答えさせる場合と、途中の考えを書かせてから答えさせる場合 (Chain-of-Thought) とで、正解率がどう変わるかを確かめたい。何回か解かせて多数決をとる方法 (self-consistency) の効果と、生成するトークン数や時間のコストも測りたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
!pip install -q datasets
```

```python
import itertools, re, time, unicodedata
from collections import Counter
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
# MGSM (Shi et al., 2022): GSM8K (Cobbe et al., 2021) の小学校レベルの算数の文章題 250 問を、人手で 10 言語に訳したもの。
# 元のリポジトリ（google-research/url-nlp の mgsm/）のライセンスは CC BY 4.0、元の GSM8K は MIT ライセンス
# （Hugging Face のデータセットカードのメタデータは CC BY-SA 4.0。注意書きを参照）
N = 100                                                    # 時間の都合で 250 問のうち先頭の 100 問を使う
mgsm = load_dataset("juletxara/mgsm", "ja", split="test").select(range(N))
print(mgsm[0]["question"], "→", mgsm[0]["answer_number"])

name = "sbintuitions/sarashina2.2-1b-instruct-v0.1"       # MIT ライセンス
tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if BF16 else torch.float16, device_map="auto").eval()
print(model.generation_config)      # 開発元の既定値: 温度 0.7、top_p 0.9、repetition_penalty 1.05
```

```python
# few-shot の例: MGSM に付いている、人手で訳した 8 問の例 (train) の先頭 2 問。答えの部分だけを変えて「直接」と「CoT」の 2 通りにする
# （2 問目の問題文の「難題のコンピューター」は「何台の」の誤りで、元のデータのまま使っている）
exemplars = load_dataset("juletxara/mgsm", "ja", split="train").select(range(2))
INSTRUCTION = {
    "直接": "次の問題に答えてください。答えの数値だけを出力し、途中の考えや説明は書かないでください。",
    "CoT": "次の問題に答えてください。ステップごとに考えて途中の計算を書き、最後に「答えは〇〇です。」と書いてください。",
}
def shot_answer(style, ex):
    if style == "直接":
        return f"答えは{ex['answer_number']}です。"
    return ex["answer"].removeprefix("ステップごとの答え：")      # 例に付いている推論の過程（「…。答えは11です。」で終わる）

def messages(style, n_shots, question):
    msgs = []
    for ex in exemplars.select(range(n_shots)):     # 例は「ユーザーの問題 → アシスタントの答え」の対話として前に置く
        msgs += [{"role": "user", "content": f"{INSTRUCTION[style]}\n\n問題: {ex['question'].removeprefix('問題：')}"},
                 {"role": "assistant", "content": shot_answer(style, ex)}]
    return msgs + [{"role": "user", "content": f"{INSTRUCTION[style]}\n\n問題: {question}"}]

@torch.no_grad()
def solve(style, n_shots, max_new_tokens, n_samples=1, bs=64):
    """全問を解かせ、問題ごとに n_samples 個の出力と、生成したトークン数・時間を返す。n_samples > 1 ならサンプリング、1 なら貪欲法"""
    texts = [tokenizer.apply_chat_template(messages(style, n_shots, ex["question"]), add_generation_prompt=True, tokenize=False) for ex in mgsm]
    outs, n_tokens, t = [], [], time.time()
    step = max(1, bs // n_samples)
    for i in range(0, len(texts), step):
        enc = tokenizer(texts[i:i + step], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=n_samples > 1, num_return_sequences=n_samples,
                             pad_token_id=tokenizer.pad_token_id)[:, enc["input_ids"].shape[1]:]
        n_tokens += (out != tokenizer.pad_token_id).sum(1).tolist()     # 終了の記号 </s> までを数える
        outs += tokenizer.batch_decode(out, skip_special_tokens=True)
    return {"text": np.array(outs, dtype=object).reshape(N, n_samples), "tokens": np.array(n_tokens).reshape(N, n_samples),
            "sec": time.time() - t, "max_new_tokens": max_new_tokens}

def extract(text):
    """出力から答えの数値を取り出す: 「答え」の後ろ → \\boxed{} の中 → 最後に出てきた数値 の順に探す"""
    text = unicodedata.normalize("NFKC", text).replace(",", "")
    text = re.sub(r"(\d+(?:\.\d+)?)万(\d*)", lambda m: str(round(float(m.group(1)) * 10000) + int(m.group(2) or 0)), text)   # 「3万5000」→ 35000
    for pattern in [r"答え[はが]?\s*[:：]?[^\d\-\n]*(-?\d+(?:\.\d+)?)", r"\\boxed\{[^\d\-]*(-?\d+(?:\.\d+)?)"]:
        found = re.findall(pattern, text)
        if found:
            return float(found[-1])
    found = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(found[-1]) if found else None

gold = np.array(mgsm["answer_number"], dtype=float)
print([extract(s) for s in ["答えは65,000ドルです。", "よって \\boxed{18} です。", "合計は3万ドルです。", "3万5000円", "わかりません"]])
```

```python
# 貪欲法で 1 回ずつ解かせる。「直接」は 16 トークン、CoT は 400 トークンまで（Colab の T4 で 3〜4 分程度）
CONDITIONS = {"直接 (0-shot)": ("直接", 0, 16), "直接 (2-shot)": ("直接", 2, 16), "CoT (0-shot)": ("CoT", 0, 400), "CoT (2-shot)": ("CoT", 2, 400)}
runs = {c: solve(*args) for c, args in CONDITIONS.items()}

def summary(run, answers):
    return {"正解率": (answers == gold).mean(), "答えを取り出せなかった割合": np.isnan(answers).mean(),
            "出力のトークン数（平均）": run["tokens"].mean(), "上限で打ち切られた割合": (run["tokens"] >= run["max_new_tokens"]).mean(),
            "1 問あたりの秒数": run["sec"] / N}

greedy = {c: np.array([extract(t) for t in r["text"][:, 0]], dtype=float) for c, r in runs.items()}   # 取り出せなければ nan（不正解）
pd.set_option("display.width", 200)
print(pd.DataFrame({c: summary(runs[c], greedy[c]) for c in runs}).round(3).to_string())
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
for c in runs:
    print(f"--- {c}（正解 {gold[1]:g}）:", runs[c]["text"][1, 0][-300:])
print("--- 直接 (2-shot) で数値を取り出せなかった出力:", [t for t, a in zip(runs["直接 (2-shot)"]["text"][:, 0], greedy["直接 (2-shot)"]) if np.isnan(a)][:3])
```

```python
# self-consistency: 温度 0.7 でサンプリングして 5 回ずつ解かせ、取り出した答えの多数決をとる（Colab の T4 で 6〜7 分程度）
K = 5
torch.manual_seed(0)
samples = {c: solve(*CONDITIONS[c], n_samples=K) for c in ["直接 (2-shot)", "CoT (0-shot)"]}
answers = {c: [[extract(t) for t in row] for row in r["text"]] for c, r in samples.items()}

def vote(row):
    """答えを取り出せたものだけで多数決。同数なら先に出た答え"""
    row = [a for a in row if a is not None]
    return Counter(row).most_common(1)[0][0] if row else None

def sc_accuracy(c, k):
    """K 個から k 個を選ぶすべての組み合わせで多数決をとり、正解率を平均する（どの k 個を使うかによるばらつきをならす）"""
    combos = list(itertools.combinations(range(K), k))
    return np.mean([[vote([row[j] for j in combo]) == g for combo in combos] for row, g in zip(answers[c], gold)])

table = pd.DataFrame({f"{c} の多数決": {k: sc_accuracy(c, k) for k in range(1, K + 1)} for c in samples})
table.index.name = "回数"
print(table.round(3).to_string())
print({c: f"5 回で 1 問あたり {r['tokens'].sum(1).mean():.0f} トークン、{r['sec'] / N:.2f} 秒" for c, r in samples.items()})
```

```python
# 差は偶然の範囲か: 同じ問題で比べる対応のあるブートストラップで、正解率の差の 95% 信頼区間を求める
rng = np.random.default_rng(0)
correct = {c: greedy[c] == gold for c in runs}
correct["CoT (0-shot) 5 回の多数決"] = np.array([vote(row) == g for row, g in zip(answers["CoT (0-shot)"], gold)])
# サンプリング 1 回の正解は、5 個の標本の正解の平均（問題ごとに 0〜1 の値）にする。多数決の表の 1 回の行と同じ基準
correct["CoT (0-shot) サンプリング 1 回"] = np.array([np.mean([a == g for a in row]) for row, g in zip(answers["CoT (0-shot)"], gold)])

def diff_ci(a, b, n_boot=2000):
    x, y = correct[a], correct[b]
    idx = rng.integers(0, N, (n_boot, N))
    d = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    print(f"{a} − {b}: {(x.mean() - y.mean()) * 100:+5.1f} ポイント [{np.percentile(d, 2.5) * 100:+5.1f}, {np.percentile(d, 97.5) * 100:+5.1f}]")

diff_ci("CoT (2-shot)", "直接 (2-shot)")          # 同じ 2 問の例で、答えの前に推論を見せるかどうかだけが違う
diff_ci("CoT (0-shot)", "直接 (2-shot)")
diff_ci("CoT (0-shot)", "CoT (2-shot)")
diff_ci("CoT (0-shot) 5 回の多数決", "CoT (0-shot)")
diff_ci("CoT (0-shot) 5 回の多数決", "CoT (0-shot) サンプリング 1 回")

# 票の集まり方は確信度の目安になる: 5 回のうち最も多かった答えが何票だったかごとの、多数決の正解率
top = np.array([max(Counter(a for a in row if a is not None).values(), default=0) for row in answers["CoT (0-shot)"]])
print(pd.DataFrame({"問題数": pd.Series(top).value_counts().sort_index(),
                    "多数決の正解率": pd.Series(correct["CoT (0-shot) 5 回の多数決"]).groupby(top).mean().round(3)}).rename_axis("最多票の数").to_string())
```

- Chain-of-Thought (CoT) は、答えの前に途中の推論を書かせるプロンプトの方法で、Wei et al. (2022) は推論の過程を含む例を few-shot で見せる形で提案した。「ステップごとに考えて」のような指示だけで書かせる方法は zero-shot CoT (Kojima et al., 2022) と呼ばれる。ここでは同じ 2 問の例で答えだけを見せると正解率は 7.0%、推論の過程も見せると 40.0% で、差は +33.0 ポイント [+23.0, +44.0] だった。例なしの CoT (32.0%) も、例ありの直接 (7.0%) より 25.0 ポイント [15.0, 35.0] 高かった。例ありの CoT と例なしの CoT の差（8.0 ポイント [−2.0, +18.0]）は、この件数では偶然の範囲である。
- 指示チューニング済みのモデルは「数値だけを出力」と指示しても説明から書き始め、例なしの直接では 16 トークンの中に数値が出てこない出力が 31% あった。例を 2 問見せると多くは「答えは…です。」で書き始めるようになるが、そのあとに説明を続ける（出力の全部が 16 トークンで打ち切られ、6% は数値が出てこなかった）。答えの取り出し方は、取り出せなかった出力を目で確かめて直す。ここでは「答え」の後ろ、\boxed{} の中、最後に出た数値の順に探し、「3万」「3万5000」のような書き方も数値に直している。
- 多数決 (self-consistency) は Wang et al. (2023) の方法で、サンプリングで複数の推論を生成させ、最終的な答えだけで多数決をとる。例なしの CoT で、サンプリング 1 回では 31.0%（5 回のどれを使うかで平均した値）、5 回の多数決で 44.0% になり、差は +13.0 ポイント [+7.8, +18.2] だった。貪欲法 1 回 (32.0%) との差も +12.0 ポイント [+3.0, +22.0] だった。ただしこの差は実行のたびに変わりやすく、同じコードを別の GPU (bfloat16) で実行したときは、貪欲法との差が +1.0 ポイント [−9.0, +11.0] しかなかった。5 倍のコストに見合うかどうかは、自分のデータで確かめる。推論を書かせない直接の答えで多数決をとっても 5.8% → 7.0% とほとんど変わらなかった。
- 票の集まり方は確信度の目安になる。5 回とも同じ答えだった 8 問では多数決の正解率が 87.5%、4 票だった 11 問では 90.9% だったのに対し、最多票が 1（同じ答えが 2 回以上出なかった）の 28 問では 3.6% だった。票が割れた問題だけ人が確かめる、答えを保留する、といった使い方ができる。
- コスト: 出力のトークン数は、直接の 16 トークン（上限）に対して CoT は平均 176.2 トークン、5 回の多数決では 1 問あたり 899 トークンになる。Colab の T4（1 回のバッチは 64 件、多数決では 12 問 × 5 回の 60 件）での 1 問あたりの時間は、直接 0.05 秒以下、CoT 0.35 秒、5 回の多数決 2.03 秒だった。例ありの CoT は出力が短い（平均 157.2 トークン）のに 0.48 秒かかった。例の分だけ入力が長くなるためと考えられる（時間の内訳は測っていない）。バッチの中で最も長い出力が終わるまで待つので、時間は出力の長さのばらつきにも左右される。CoT の 2% は 400 トークンの上限で打ち切られた。
- MGSM は 250 問しかなく、ここではさらに先頭の 100 問を使ったので、正解率の差の信頼区間の幅は 10〜21 ポイントあった。GSM8K と MGSM は公開から時間がたっており、sarashina2.2 の事前学習モデルのモデルカードによると、数学の性能を上げるための合成データでも学習している。評価データやその言い換えが学習データに含まれていれば、点数は実力より高く出る（LLM の評価と分析の章の「日本語のベンチマークで複数の LLM を同じ条件で比べる」の注意書きを参照）。データセットのライセンスは、元のリポジトリの mgsm/LICENSE では CC BY 4.0、Hugging Face のデータセットカードのメタデータでは CC BY-SA 4.0 となっている。
- `extract` の数値の取り出しは「3万5000」のような書き方までで、「1万2千」のように漢数字の「千」が続く形には対応していない（10002 になる）。次のレシピの `extract` も同じ。「千」まで扱う例は、この章のツール呼び出しのレシピの `normalize_text` にある。
- このモデルの generation_config は、サンプリングの既定値を温度 0.7、top_p 0.9 にし、repetition_penalty 1.05 を貪欲法でも掛ける。設定を変えると点数も変わるので、比べるときはそろえる。トークナイザーの修正については、この章の「オープンな LLM とチャットする（チャットテンプレート）」の注意書きを参照。

## 思考する LLM で、思考のオン・オフと思考の長さの上限を変えて正解率とコストを比べる（Qwen3 の enable_thinking と budget forcing） {thinking_budget gpu}

答える前に長く考える (thinking) LLM で、思考をオンにするかオフにするか、思考を何トークンで打ち切るかによって、算数の文章題の正解率と、生成するトークン数・時間がどう変わるかを確かめ、コストに見合う設定を選びたい。

```python
!pip install -q matplotlib-fontja
```

```python
import re, time, unicodedata
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

torch.manual_seed(0)
# MGSM (Shi et al., 2022) の日本語: この章の「考える過程を書かせて LLM に算数の文章題を解かせる（Chain-of-Thought と self-consistency）」と同じデータ。
# 元のリポジトリ（google-research/url-nlp の mgsm/）のライセンスは CC BY 4.0（Hugging Face のデータセットカードのメタデータは CC BY-SA 4.0）
N = 40                                       # 時間の都合で 250 問のうち先頭の 40 問を使う
mgsm = load_dataset("juletxara/mgsm", "ja", split="test").select(range(N))
gold = np.array(mgsm["answer_number"], dtype=float)

# Qwen3-1.7B（Alibaba の Qwen チーム、Apache 2.0）: 1 つのモデルで思考モードと非思考モードを切り替えられる
name = "Qwen/Qwen3-1.7B"
tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if BF16 else torch.float16, device_map="auto").eval()
THINK_END, IM_END, EOT = tokenizer.convert_tokens_to_ids(["</think>", "<|im_end|>", "<|endoftext|>"])

# モデルカードが数学の問題に勧める指示（最後の答えを \boxed{} に書かせる）を日本語にしたもの
PROMPT = "次の問題を解いてください。ステップごとに考え、最後の答えの数値を \\boxed{{}} の中に書いてください。\n\n問題: {}"
def prompt_ids(question, thinking):
    """enable_thinking=False にすると、チャットテンプレートが空の <think></think> を先に入れて思考を飛ばさせる"""
    text = tokenizer.apply_chat_template([{"role": "user", "content": PROMPT.format(question)}], add_generation_prompt=True,
                                         tokenize=False, enable_thinking=thinking)
    return tokenizer(text, add_special_tokens=False)["input_ids"]
print(tokenizer.decode(prompt_ids(mgsm[0]["question"], thinking=False)))

class StepTimer(StoppingCriteria):
    """生成の 1 ステップごとに経過時間を記録する（止める判定はしない）"""
    def __init__(self):
        self.t0, self.times = time.time(), []
    def __call__(self, input_ids, scores, **kwargs):
        self.times.append(time.time() - self.t0)
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

@torch.no_grad()
def generate(inputs, max_new_tokens, stop_ids, bs=40, **sampling):
    """トークン列のリストをバッチで続けて生成し、生成したトークン列のリストと、バッチごとのステップ時刻のリストを返す。
    生成したトークン列は、stop_ids のどれかが出たらそこまで（そのトークンを含む）で切る"""
    outs, timers = [], []
    for i in range(0, len(inputs), bs):
        enc = tokenizer.pad({"input_ids": inputs[i:i + bs]}, return_tensors="pt").to(model.device)
        timer = StepTimer()
        out = model.generate(**enc, max_new_tokens=max_new_tokens, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
                             stopping_criteria=StoppingCriteriaList([timer]), **sampling)[:, enc["input_ids"].shape[1]:]
        for row in out.tolist():
            ends = [j for j, t in enumerate(row) if t in stop_ids]
            outs.append(row[:ends[0] + 1] if ends else row)
        timers.append(np.array(timer.times))
    return outs, timers

def extract(text):
    """出力から答えの数値を取り出す: \\boxed{} の中 → 「答え」の後ろ → 最後に出てきた数値 の順に探す"""
    text = unicodedata.normalize("NFKC", text).replace(",", "")
    text = re.sub(r"(\d+(?:\.\d+)?)万(\d*)", lambda m: str(round(float(m.group(1)) * 10000) + int(m.group(2) or 0)), text)   # 「3万5000」→ 35000
    for pattern in [r"\\boxed\{[^\d\-]*(-?\d+(?:\.\d+)?)", r"答え[はが]?\s*[:：]?[^\d\-\n]*(-?\d+(?:\.\d+)?)"]:
        found = re.findall(pattern, text)
        if found:
            return float(found[-1])
    found = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(found[-1]) if found else np.nan
```

```python
# 1. 思考オフ: 答えの文章（途中の計算を含む）をそのまま生成させる。サンプリングの設定はモデルカードが非思考モードに勧める値
#    Colab の T4 で 1〜2 分程度（検証の GPU での時間の約 2.5 倍として見積もった目安。T4 では測っていない）
ANSWER_MAX = 768                 # 答えの文章の上限（思考オフと、思考のあとの答えで共通）
NOTHINK_SAMPLING = dict(do_sample=True, temperature=0.7, top_p=0.8, top_k=20)
off_tokens, off_timers = generate([prompt_ids(q, False) for q in mgsm["question"]], ANSWER_MAX, [IM_END, EOT], **NOTHINK_SAMPLING)
off_text = [tokenizer.decode(t, skip_special_tokens=True) for t in off_tokens]

# 2. 思考オン: </think> が出るまで、最大 T_MAX トークンまで考えさせる。設定はモデルカードが思考モードに勧める値（generation_config の既定値と同じ）
#    Colab の T4 で 2〜3 分程度（同じく見積もり）
T_MAX = 1024
THINK_SAMPLING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
think_prompts = [prompt_ids(q, True) for q in mgsm["question"]]
thoughts, think_timers = generate(think_prompts, T_MAX, [THINK_END, IM_END, EOT], **THINK_SAMPLING)
think_len = np.array([len(t) for t in thoughts])
finished = np.array([t[-1] == THINK_END for t in thoughts])
print(f"思考を自分で終えた問題: {finished.sum()} / {N}、思考の長さ（トークン）の分位点 10/50/90%:",
      np.percentile(think_len[finished], [10, 50, 90]).round().tolist())
# 問題は日本語だが、思考は何語で書かれるか: 思考の中の文字（かな・漢字・英字など）のうち ASCII の英字の割合
latin = [sum(c.isascii() and c.isalpha() for c in t) / max(1, sum(c.isalpha() for c in t)) for t in tokenizer.batch_decode(thoughts)]
print("思考の文字に占める英字の割合: 中央値", round(float(np.median(latin)), 3), "最小", round(min(latin), 3))
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

```python
# 3. budget forcing: 思考を B トークンで打ち切り、「時間がないので今までの思考で答える」という文と </think> を足して答えを書かせる。
#    打ち切りの文は Qwen3 の技術報告にあるもの。サンプリングで作った思考を先頭から B トークンで切るのは、
#    初めから B トークンの上限を付けて生成するのと同じなので、思考は 1 回だけ生成し、上限ごとに答えの部分だけを生成する
#    4 回の答えの生成で、Colab の T4 で 8〜10 分程度（同じく見積もり）
STOP_THINKING = tokenizer("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n",
                          add_special_tokens=False)["input_ids"]
NEWLINES = tokenizer("\n\n", add_special_tokens=False)["input_ids"]
BUDGETS = [128, 256, 512, 1024]

def batch_seconds(timers, steps):
    """各バッチが steps ステップ目（それより前に全部終わったならその時点）までにかかった秒数の合計"""
    return sum(t[min(steps, len(t)) - 1] for t in timers)

def cut_thought(t, B):
    """思考を B トークンで切る。B 以内に自分で終えたものはそのまま。</think> を出さずに <|im_end|> などで止まった思考は、その記号を落とす"""
    if t and len(t) <= B and t[-1] == THINK_END:
        return t
    t = t[:B]
    return t[:-1] if t and t[-1] in (IM_END, EOT) else t

results, answers_text, preds = {}, {}, {}
off_pred = np.array([extract(t) for t in off_text])
results["思考オフ"] = {"正解率": np.mean(off_pred == gold), "思考トークン（平均）": 0, "回答トークン（平均）": np.mean([len(t) for t in off_tokens]),
                    "思考を打ち切った割合": 0.0, "回答が上限で切れた割合": np.mean([t[-1] not in (IM_END, EOT) for t in off_tokens]),
                    "1 問あたりの秒数": batch_seconds(off_timers, 10**9) / N}
for B in BUDGETS:
    cut = [cut_thought(t, B) for t in thoughts]
    forced = np.array([not (c and c[-1] == THINK_END) for c in cut])
    inputs = [p + c + (STOP_THINKING if f else NEWLINES) for p, c, f in zip(think_prompts, cut, forced)]
    ans_tokens, ans_timers = generate(inputs, ANSWER_MAX, [IM_END, EOT], **THINK_SAMPLING)
    answers_text[B] = [tokenizer.decode(t, skip_special_tokens=True) for t in ans_tokens]
    pred = np.array([extract(t) for t in answers_text[B]])
    label = f"思考オン（上限 {B}）"
    preds[label] = pred
    results[label] = {"正解率": np.mean(pred == gold), "思考トークン（平均）": np.mean([len(c) for c in cut]),
                      "回答トークン（平均）": np.mean([len(t) for t in ans_tokens]), "思考を打ち切った割合": forced.mean(),
                      "回答が上限で切れた割合": np.mean([t[-1] not in (IM_END, EOT) for t in ans_tokens]),
                      "1 問あたりの秒数": (batch_seconds(think_timers, B) + batch_seconds(ans_timers, 10**9)) / N}
    results[label]["correct"] = pred == gold
results["思考オフ"]["correct"] = off_pred == gold
preds = {"思考オフ": off_pred, **preds}

table = pd.DataFrame({k: {m: v for m, v in r.items() if m != "correct"} for k, r in results.items()}).T
table["合計トークン（平均）"] = table["思考トークン（平均）"] + table["回答トークン（平均）"]
table["正解 1 問あたりのトークン"] = table["合計トークン（平均）"] / table["正解率"]
pd.set_option("display.width", 200)
print(table.round(3).to_string())
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

```python
# 正解率とコスト（トークン数・時間）の関係を図にする。縦の線は正解率の 95% 信頼区間（ブートストラップ）
import matplotlib.pyplot as plt
import matplotlib_fontja  # import するだけで日本語のフォントになる

rng = np.random.default_rng(0)
idx = rng.integers(0, N, (2000, N))
acc = table["正解率"].to_numpy()
ci = np.array([np.percentile(r["correct"][idx].mean(axis=1), [2.5, 97.5]) for r in results.values()])
err = np.abs(ci - acc[:, None]).T
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, col in zip(axes, ["合計トークン（平均）", "1 問あたりの秒数"]):
    x = table[col].to_numpy()
    ax.errorbar(x[1:], acc[1:], yerr=err[:, 1:], fmt="o-", capsize=3, label="思考オン（思考の上限を変える）")
    ax.errorbar(x[:1], acc[:1], yerr=err[:, :1], fmt="s", color="tab:red", capsize=3, markersize=8, label="思考オフ")
    for i, label in enumerate(table.index):
        ax.annotate(label.replace("思考オン（", "").rstrip("）"), (x[i], acc[i]), textcoords="offset points",
                    xytext=(6, 8 if i % 2 else -14), fontsize=9)
    ax.set_xlabel(col); ax.set_ylabel("正解率"); ax.grid(alpha=0.3)
axes[0].legend(loc="lower right")
plt.suptitle(f"Qwen3-1.7B、MGSM 日本語 {N} 問")
plt.tight_layout(); plt.show()
```

```python
# 差は偶然の範囲か: 同じ問題で比べる対応のあるブートストラップで、正解率の差の 95% 信頼区間を求める
rng = np.random.default_rng(0)
def diff_ci(a, b, n_boot=2000):
    x, y = results[a]["correct"].astype(float), results[b]["correct"].astype(float)
    idx = rng.integers(0, N, (n_boot, N))
    d = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    print(f"{a} − {b}: {(x.mean() - y.mean()) * 100:+5.1f} ポイント [{np.percentile(d, 2.5) * 100:+5.1f}, {np.percentile(d, 97.5) * 100:+5.1f}]")

labels = list(results)
diff_ci(labels[1], "思考オフ")
diff_ci(labels[-1], "思考オフ")
for a, b in zip(labels[2:], labels[1:-1]):
    diff_ci(a, b)
```

```python
# 思考の中身の例: 上限 T_MAX で正解した問題のうち思考が最も短かったもの（自分で終えた）と、T_MAX トークンでも終わらなかった問題
def squeeze(s):
    """表示を短くするため、空行を詰める"""
    return re.sub(r"\n\s*\n", "\n", s).strip()

def show(i, head_budget=None):
    t = tokenizer.decode(thoughts[i])
    status = "自分で終えた" if finished[i] else f"{T_MAX} トークンで打ち切った"
    print(f"=== 問題 {i}（正解 {gold[i]:g}）: {mgsm[i]['question'][:70]}…")
    print(f"--- 思考（{len(thoughts[i])} トークン、{status}）の先頭:\n{squeeze(t[:400])}\n  …\n--- 思考の末尾:\n{squeeze(t[-300:])}")
    print("--- 思考の上限ごとに取り出した答え:", {B: extract(answers_text[B][i]) for B in BUDGETS})
    if head_budget:
        print(f"--- 上限 {head_budget} のとき（思考を打ち切った）の答えの先頭:\n{squeeze(answers_text[head_budget][i][:300])}\n  …")
    print(f"--- 上限 {T_MAX} のときの答えの末尾:\n{squeeze(answers_text[T_MAX][i][-150:])}\n")

ok = results[f"思考オン（上限 {T_MAX}）"]["correct"]
show(int(np.argmin(np.where(finished & ok, think_len, 10**9))))
unfinished = np.flatnonzero(~finished)
if len(unfinished):   # 全問が上限内に終わった場合は未完了の例がない
    show(int(unfinished[0]), head_budget=BUDGETS[0])
```

```python
# MGSM の日本語訳には、英語の原文と答えが合わない問題がある。問題 18 は原文が "How many dozens of eggs will she eat in 4 weeks?"（答え 7）だが、
# 訳では「卵を何個食べることになりますか」と「ダース」が落ちている
print(f"問題 18（正解 {gold[18]:g}）: {mgsm[18]['question']}")
print("取り出した答え:", {k: float(v[18]) for k, v in preds.items()})
```

- Qwen3 は 1 つのモデルで思考モードと非思考モードを切り替えられる（モデルカード）。`apply_chat_template` に `enable_thinking=False` を渡すと、最初の出力にあるとおり、テンプレートが空の `<think>\n\n</think>` をアシスタントの発話の先頭に入れ、思考を飛ばして答えから書かせる。思考モードでは `</think>`（トークン ID は `THINK_END`）までが思考である。問題文は日本語だが、思考の文字に占める英字の割合は中央値 1.0（最小 0.88）で、思考は英語で書かれた（答えは、例のように日本語で書かれた）。思考を 1024 トークン以内に自分で終えたのは 40 問中 22 問で、その長さの中央値は 480 トークンだった。
- 結果（先頭の 40 問、bfloat16 で実行）: 思考オフの正解率 55.0% に対し、思考オンは上限 128・512 トークンで 60.0%、上限 256・1024 で 67.5% だった。思考オフとの差は、上限 128 で +5.0 ポイント [−7.5, +20.0]、上限 1024 で +12.5 ポイント [−5.0, +30.0] で、どちらも 95% 信頼区間が 0 をまたぐため、この件数では思考の効果ははっきりしたとまでは言えない。上限どうしの差（−7.5〜+7.5 ポイント）も、信頼区間が 0 を含むか 0 に接しており（上限 1024 − 512 は [+0.0, +15.0]）、区別できない。正解 1 問あたりのトークン数は、思考オフ 589、上限 128 で 665、上限 256 で 750、上限 1024 で 1,484 で、この設定では上限 256 で 1024 と同じ 67.5% に達しており、それより長く考えさせても正解率は上がらず、コストだけが増えた（上限どうしの差は区別できない範囲）。
- budget forcing は Muennighoff et al. (2025) の s1 が提案した方法で、思考の最大の長さは思考の終わりの記号（と「Final Answer:」）を足して打ち切り、最小の長さは終わりの記号を出させずに「Wait」を足して延ばす（ここでは打ち切りだけを試した）。打ち切りの文は Qwen3 の技術報告 (Qwen Team, 2025) にあるもので、報告では「この能力は明示的に学習させたものではなく、思考モードと非思考モードを 1 つのモデルに統合した学習から自然に現れた」としている（報告の文字列は `</think>.` と後ろにピリオドがあるが、ここでは付けていない）。思考を打ち切ったときは、答えの部分で計算を書き直す（2 つ目の例の上限 128 の答えは、増加の基準を購入価格の 8 万ドルではなく修繕費を足した 13 万ドルにし、さらに 150% を増加分ではなく売却価格の倍率として 13 万 × 1.5 − 13 万 = 65000 と答えた）。回答のトークン数は、上限 128 では平均 271 と、思考を自分で終えた問題が多い上限 512 (243) より長く、思考を削った分だけコストが減るわけではない。
- 1 つ目の例（問題 33）は 309 トークンで思考を自分で終え、最後に答えを検算していた。2 つ目の例（問題 2）は 1024 トークンでも思考が終わらず、末尾では「150% 増加」の意味や総コスト 13 万ドルを確かめ直していた。この問題は上限 512 以上では正解 (70000) だったが、上限 128 では 65000、上限 256 では 195000 と答えた。モデルカードは出力の長さを 32,768 トークンまで許すことを勧めており、ここでの上限 1024 はそれよりずっと短い。思考を最後まで続けさせたときの正解率は測っていない。
- 時間は、40 問を 1 つのバッチで生成したときの 1 問あたりの平均で、検証に使った GPU（bfloat16、T4 ではもっとかかる）での値である。バッチの中で最も長い出力が終わるまで待つので、トークン数に比例しない（上限 256 → 512 で合計トークンは 42% 増えたが、時間は 28% 増にとどまった）。上限ごとの時間は、1 回の思考の生成で B ステップ目までにかかった時間と、答えの生成の時間の和である（思考を先頭から B トークンで切るのは、初めから上限 B で生成するのと同じなので、思考の生成は 1 回で済ませた）。
- サンプリングの設定はモデルカードの推奨に従い、思考モードは温度 0.6・top_p 0.95・top_k 20、非思考モードは温度 0.7・top_p 0.8・top_k 20 にした（思考モードで貪欲法を使うと性能が下がり、同じ文を繰り返すことがあるとモデルカードに書かれている）。思考のオンとオフでは設定も違う。乱数の種は 1 つしか試しておらず、種を変えたときのばらつきは確かめていない。答えの上限 (768) で切れた出力は、どの条件でも 0 問だった。
- この章の「考える過程を書かせて LLM に算数の文章題を解かせる（Chain-of-Thought と self-consistency）」と同じ MGSM の日本語を使っているが、モデル（そちらは sarashina2.2-1b-instruct）、問題数、指示文が違うので、正解率は直接比べられない。Qwen3 の技術報告によると、大きなモデルは長い CoT のデータでの学習と強化学習で思考を身につけ、1.7B などの小さなモデルはそれを蒸留して作られた。self-consistency が複数の答えを並列に作るのに対して、思考は 1 本の推論を長くする。API の LLM でも思考の量を指定できる（LLM の API の章の「Gemini API を呼び出す（無料枠）」の注意書きを参照）。MGSM は公開から時間がたっており、Qwen3 の技術報告でも事前学習モデルの評価に使われている。学習データに含まれていないかは確かめられない。また、日本語訳には英語の原文と答えが合わない問題がある。問題 18 は原文が "How many dozens of eggs will she eat in 4 weeks?"（答え 7）だが、訳では「ダース」が落ちており、日本語の問題文に対して正しい 84 を答えても不正解になる（最後の出力のとおり、どの条件でも 84 と答えた）。そのため、どの条件の正解率も 40 問中 39 問 (97.5%) が上限である。
- ライセンスは、Qwen3-1.7B が Apache 2.0、MGSM が元のリポジトリの mgsm/LICENSE では CC BY 4.0、Hugging Face のデータセットカードのメタデータでは CC BY-SA 4.0。モデルのダウンロードは約 4 GB。GPU メモリの最大は 12.5 GB（bfloat16、答えの生成のとき）で、T4 の 15 GB に近い。`T_MAX` や問題数を増やすときは `generate` の `bs` を下げる。

## LLM の出力から JSON を取り出して検証する {llm_json_output}

LLM に JSON で答えさせて、プログラムで扱いたい。余計な文や壊れた JSON が返ってきても落ちないようにしたい。

```python
!pip install -q pydantic
```

```python
import json
import re
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    score: int = Field(ge=1, le=5)
    aspects: list[str]

def extract_json(text):
    """コードブロックや前後の説明文があっても、最初の JSON オブジェクトを取り出す"""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    start = text.find("{")
    if start < 0:
        raise ValueError("JSON が見つかりません")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])   # 最初のオブジェクトだけ読む（後ろに文が続いていてもよい）
    return obj

outputs = [
    '{"sentiment": "positive", "score": 5, "aspects": ["料理", "接客"]}',
    'はい、分析結果は以下のとおりです。\n```json\n{"sentiment": "negative", "score": 2, "aspects": ["待ち時間"]}\n```\nご参考になれば幸いです。',
    '{"sentiment": "やや肯定的", "score": 4, "aspects": ["価格"]}',
    '{"sentiment": "neutral", "score": 7, "aspects": "立地"}',
    '{"sentiment": "positive", "score": 4, "aspects": ["雰囲気"',
]
for out in outputs:
    try:
        print("OK  ", Review.model_validate(extract_json(out)))
    except (ValueError, ValidationError) as e:
        print("NG  ", str(e).split("\n")[0], "|", out[:40].replace("\n", " "))
```

```python
# 失敗したらエラー内容を伝えて再生成させるループ（llm は「メッセージ列 → 文字列」の関数なら何でもよい）
def generate_validated(llm, messages, schema, max_retries=2):
    for _ in range(max_retries + 1):
        out = llm(messages)
        try:
            return schema.model_validate(extract_json(out))
        except (ValueError, ValidationError) as e:
            messages = messages + [{"role": "assistant", "content": out},
                                   {"role": "user", "content": f"出力が不正です: {e}\nスキーマに従う JSON だけを出力し直してください。"}]
    raise RuntimeError("有効な JSON が得られませんでした")

fake_outputs = iter([outputs[2], outputs[0]])   # 1 回目は不正、2 回目は正しい出力を返すダミーの LLM で動作確認
print(generate_validated(lambda m: next(fake_outputs), [{"role": "user", "content": "..."}], Review))
print(json.dumps(Review.model_json_schema(), ensure_ascii=False)[:150], "...")   # スキーマはプロンプトに埋め込める
```

- プロンプトには、スキーマ (`model_json_schema()`) と出力例を入れる。
- 可能なら、API やライブラリの「構造化出力」機能を使うのが確実（文法的に正しい JSON しか生成できないように制約される）。Gemini API・Claude API の例は、LLM の API の章の「Gemini に決まった形式（JSON スキーマ）で出力させる」と「Claude に決まった形式（JSON スキーマ）で出力させる」を参照。ローカルモデルなら `outlines` などの制約付きデコードのライブラリがある（この章の「制約付きデコーディングで LLM の出力を JSON スキーマ・正規表現・選択肢に従わせる (outlines)」を参照）。
- 出力から前置きの説明や引用符を除いて訳文だけを取り出す後処理は、機械翻訳の章の「LLM で日英・英日翻訳して NLLB と比べる（ゼロショット、few-shot、前後の文脈）」を参照。出来事を JSON で抜き出させて、解析器の部品を組み合わせる方法と比べる例は、意味解析の章の「ニュースから出来事（誰が・いつ・どこで・何をした）を抜き出して時間順に並べる（イベント抽出）」を参照。

## 制約付きデコーディングで LLM の出力を JSON スキーマ・正規表現・選択肢に従わせる (outlines) {constrained_decoding gpu}

手元の LLM に JSON や決まった形式で答えさせるとき、生成してから取り出すのではなく、生成の途中で形式に合わないトークンを禁止して、必ず形式どおりの出力を得たい。形式の違反がどれだけ減るか、内容は正しくなるのか、速度はどうかも確かめたい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
!pip install -q outlines==1.3.3 datasets
```

```python
import json, re, time
from typing import Literal
import numpy as np
import pandas as pd
import outlines
import sentencepiece as spm
import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from outlines.types import Regex
from pydantic import BaseModel, Field, ValidationError
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
name = "sbintuitions/sarashina2.2-1b-instruct-v0.1"       # SB Intuitions、MIT ライセンス
tokenizer = AutoTokenizer.from_pretrained(name)
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if BF16 else torch.float16, device_map="auto").eval()
om = outlines.from_transformers(model, tokenizer)        # outlines (Apache 2.0) のモデル。生成は model.generate に制約の logits_processor を足して行う

def run(output_type, prompts, max_new_tokens):
    """output_type=None なら制約なし。全件を 1 回のバッチで生成し、出力と速度を返す"""
    t = time.perf_counter()
    gen = outlines.Generator(om, output_type)           # ここで形式を受理するオートマトンを作り、語彙の各トークンと対応づける
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    outs = gen.batch(prompts, max_new_tokens=max_new_tokens, do_sample=False)
    elapsed = time.perf_counter() - t
    n_tok = [len(tokenizer(o, add_special_tokens=False)["input_ids"]) for o in outs]
    # バッチ生成のステップ数は、いちばん長い出力のトークン数で決まる。1 ステップあたりの時間で比べる
    return outs, {"準備の秒数": t_build, "1 件あたりの秒数": elapsed / len(prompts),
                  "出力のトークン数（平均）": np.mean(n_tok), "出力のトークン数（最大）": max(n_tok),
                  "1 ステップあたりのミリ秒": elapsed / max(n_tok) * 1000}

rng = np.random.default_rng(0)
def diff_ci(x, y, n_boot=2000):
    """同じ問題で比べる対応のあるブートストラップで、正解率の差 (x − y) と 95% 信頼区間を求める"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    d = x[idx].mean(1) - y[idx].mean(1)
    return f"{(x.mean() - y.mean()) * 100:+.1f} ポイント [{np.percentile(d, 2.5) * 100:+.1f}, {np.percentile(d, 97.5) * 100:+.1f}]"

chat = lambda content: tokenizer.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False)
```

```python
# 1. JSON スキーマ: この章の「LLM の出力から JSON を取り出して検証する」と同じ課題（レビュー → 感情・点数・観点）。
# 内容の正しさを測れるように、観点は 6 つから選ぶ形にした。レビューと正解は、このレシピのために作った 40 件
ASPECTS = ["料理", "接客", "価格", "雰囲気", "立地", "待ち時間"]
class Review(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    score: int = Field(ge=1, le=5)
    aspects: list[Literal["料理", "接客", "価格", "雰囲気", "立地", "待ち時間"]]

P, N, U = "positive", "negative", "neutral"
data = [
    ("料理がとても美味しくて、店員さんも親切でした。また来ます。", P, "料理 接客"), ("駅から歩いてすぐで、落ち着いた雰囲気のお店でした。", P, "立地 雰囲気"),
    ("この値段でこの味なら大満足です。", P, "価格 料理"), ("注文してから5分で料理が出てきて驚きました。味も申し分ない。", P, "待ち時間 料理"),
    ("スタッフの気配りが行き届いていて、記念日を気持ちよく過ごせました。", P, "接客"), ("窓からの夜景がきれいで、デートにぴったりの雰囲気です。", P, "雰囲気"),
    ("ランチセットが千円以下で、味も量も満足。", P, "価格 料理"), ("予約なしでもすぐに案内してもらえ、店員さんの対応も丁寧でした。", P, "待ち時間 接客"),
    ("焼きたてのパンが絶品。少し高いけれど、それだけの価値はあります。", P, "料理 価格"), ("店内は清潔で明るく、子ども連れでも入りやすかった。", P, "雰囲気"),
    ("会社の近くにあるので重宝しています。日替わり定食がおいしい。", P, "立地 料理"), ("行列ができていたが、回転が速くて10分ほどで入れた。ラーメンも最高。", P, "待ち時間 料理"),
    ("苦手な食材を伝えたら、快く対応してくれました。", P, "接客"), ("静かで落ち着けるので、一人でゆっくり食事を楽しめた。", P, "雰囲気"),
    ("料金は良心的で、店主の人柄も温かい。", P, "価格 接客"),
    ("1 時間待たされた上に、注文を間違えられた。", N, "待ち時間 接客"), ("値段のわりに量が少なくてがっかり。", N, "価格 料理"),
    ("店員の態度が悪く、二度と行きたくない。", N, "接客"), ("スープがぬるく、麺も伸びていた。", N, "料理"),
    ("駅から遠いうえに、看板がなくて迷った。", N, "立地"), ("隣の席の声がうるさく、店内も狭くて落ち着かない。", N, "雰囲気"),
    ("料理が出てくるまで40分もかかった。", N, "待ち時間"), ("この味でこの値段は高すぎる。", N, "料理 価格"),
    ("テーブルがべたべたで、店内も薄暗かった。", N, "雰囲気"), ("呼んでも店員が来ず、料理も冷めていた。", N, "接客 料理"),
    ("刺身が生臭く、食べられなかった。", N, "料理"), ("会計を間違えられたのに謝罪もなかった。", N, "接客"),
    ("駐車場がなく、最寄り駅からも徒歩20分かかる。", N, "立地"), ("予約していたのに30分も待たされ、席も狭かった。", N, "待ち時間 雰囲気"),
    ("メニューの写真と違う料理が出てきて、しかも高い。", N, "料理 価格"),
    ("可もなく不可もなく、といったところ。", U, ""), ("料理は普通。値段も相場どおり。", U, "料理 価格"),
    ("料理はおいしいが、店員の態度は残念だった。", U, "料理 接客"), ("雰囲気は良いが、料理の味は平凡だった。", U, "雰囲気 料理"),
    ("駅前で便利だが、いつも混んでいて待たされる。", U, "立地 待ち時間"), ("特に印象に残らない普通の定食屋。", U, ""),
    ("安いけれど、味はそれなり。", U, "価格 料理"), ("接客は丁寧だが、料理が出てくるのが遅い。", U, "接客 待ち時間"),
    ("量は多いが、味付けが濃すぎる。", U, "料理"), ("店内はおしゃれだが、値段が高め。", U, "雰囲気 価格"),
]
reviews, gold_sent, gold_asp = [d[0] for d in data], [d[1] for d in data], [set(d[2].split()) for d in data]

def extract_json(text):
    """「LLM の出力から JSON を取り出して検証する」と同じ: 前後の説明文やコードブロックがあっても最初の JSON オブジェクトを取り出す"""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    start = text.find("{")
    if start < 0:
        raise ValueError("JSON が見つかりません")
    return json.JSONDecoder().raw_decode(text[start:])[0]

def parse(text):
    try:
        return Review.model_validate(extract_json(text)), "OK"
    except json.JSONDecodeError:
        return None, "JSON として読めない"
    except ValueError as e:                     # ValidationError も ValueError の一種
        return None, "JSON がない" if "見つかりません" in str(e) else "スキーマに合わない"

SCHEMA = json.dumps(Review.model_json_schema(), ensure_ascii=False)
FULL = ("次の飲食店のレビューを分析し、JSON だけを出力してください。sentiment は感情（positive / negative / neutral）、score は 1〜5 の評価、"
        f"aspects はレビューが触れている観点を {'、'.join(ASPECTS)} から選んだリストです。\nスキーマ: {SCHEMA}\n\nレビュー: ")
SHORT = "次の飲食店のレビューを分析して、JSON で答えてください。\n\nレビュー: "    # スキーマも観点の候補も書かない短い指示

def evaluate(outs):
    parsed = [parse(o) for o in outs]
    ok = [r for r, s in parsed if r]
    tp = sum(len(set(r.aspects) & g) for (r, _), g in zip(parsed, gold_asp) if r)
    n_pred, n_gold = sum(len(set(r.aspects)) for r in ok), sum(len(g) for g in gold_asp)
    return parsed, {"形式の違反": 1 - len(ok) / len(outs),
                    "感情の正解率": np.mean([bool(r) and r.sentiment == g for (r, _), g in zip(parsed, gold_sent)]),   # 違反は不正解として数える
                    "観点の F1": 2 * tp / (n_pred + n_gold),
                    "感情と点数の矛盾": np.mean([r.sentiment == P and r.score <= 2 or r.sentiment == N and r.score >= 4 for r in ok])}

# 各条件を 40 件まとめて生成する（Colab の T4 で 1〜2 分程度）
results, parsed_all = {}, {}     # parsed_all[条件] は（出力, Review か None, 状態）のリスト
for label, prefix, output_type in [("生成して取り出す", FULL, None), ("制約あり", FULL, Review), ("制約あり（短い指示）", SHORT, Review)]:
    outs, speed = run(output_type, [chat(prefix + r) for r in reviews], max_new_tokens=150)
    parsed, metrics = evaluate(outs)
    results[label] = {**metrics, **speed}
    parsed_all[label] = [(o, r, s) for o, (r, s) in zip(outs, parsed)]
pd.set_option("display.width", 200)
print(pd.DataFrame(results).round(3).to_string())
correct = {l: [bool(r) and r.sentiment == g for (_, r, _), g in zip(parsed_all[l], gold_sent)] for l in results}
print("感情の正解率の差（制約あり − 生成して取り出す）:", diff_ci(correct["制約あり"], correct["生成して取り出す"]))
for label in results:
    print(f"--- {label}: 違反の内訳", pd.Series([s for _, _, s in parsed_all[label]]).value_counts().to_dict())
    print("    例:", [o for o, _, s in parsed_all[label] if s != "OK"][:2] or parsed_all[label][0][0])
```

```python
# 感情の誤りの中身: 形式は守れていても、内容が正しいとは限らない
rows = []
for i, (rv, g) in enumerate(zip(reviews, gold_sent)):
    answers = []
    for label in results:
        _, r, status = parsed_all[label][i]
        answers.append(r.sentiment if r else status)    # 違反なら違反の種類を表示する
    rows.append((rv, g, *answers))
table = pd.DataFrame(rows, columns=["レビュー", "正解", *results])
print(table[table["制約あり"] != table["正解"]].to_string(max_colwidth=30))
print(pd.crosstab(table["正解"], table["制約あり"]).to_string())
```

```python
# 2. 選択肢と正規表現
# 選択肢: Literal を渡すと、出力はそのどれか 1 つになる（同じ 40 件の感情だけを答えさせる）
ask = "次の飲食店のレビューの感情を positive、negative、neutral のどれか 1 語で答えてください。\n\nレビュー: "
for label, output_type in [("制約なし", None), ("選択肢", Literal["positive", "negative", "neutral"])]:
    outs, speed = run(output_type, [chat(ask + r) for r in reviews], max_new_tokens=20)
    print(f"{label}: 選択肢どおりの出力 {np.mean([o.strip() in (P, N, U) for o in outs]):.2f} / "
          f"正解率 {np.mean([o.strip() == g for o, g in zip(outs, gold_sent)]):.3f} / 例 {outs[:3]}")

# 正規表現: 文中の日付を YYYY-MM-DD に直させる。日付のない文（後ろの 4 件）を混ぜておく
dates = [("2024年3月5日に予約しました。", "2024-03-05"), ("会議は2023年11月20日の午後に開かれる。", "2023-11-20"),
         ("令和6年4月1日から新しい制度が始まる。", "2024-04-01"), ("平成31年4月30日に退位の儀式が行われた。", "2019-04-30"),
         ("2022年の大晦日に家族で集まった。", "2022-12-31"), ("締め切りは2025年1月10日です。", "2025-01-10"),
         ("昭和64年1月7日は昭和最後の日である。", "1989-01-07"), ("2020年2月29日はうるう日だった。", "2020-02-29"),
         ("明日は雨が降るらしい。", "不明"), ("来週の会議の場所が変わった。", "不明"),
         ("この店の料理は本当においしい。", "不明"), ("毎年春になると桜を見に行く。", "不明")]
ask = "次の文に書かれている日付を YYYY-MM-DD の形式で答えてください。和暦は西暦に直してください。日付が書かれていなければ「不明」と答えてください。\n\n文: "
DATE = r"\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])"
for label, output_type in [("制約なし", None), ("日付だけ", Regex(DATE)), ("日付か「不明」", Regex(f"{DATE}|不明"))]:
    outs, speed = run(output_type, [chat(ask + s) for s, _ in dates], max_new_tokens=60)
    found = [m.group(0) if (m := re.search(f"{DATE}|不明", o)) else None for o in outs]   # 制約なしは出力から取り出す
    print(f"{label}: 形式どおり {np.mean([re.fullmatch(f'{DATE}|不明', o.strip()) is not None for o in outs]):.2f} / "
          f"正解（日付あり 8 件）{sum(f == g for f, (_, g) in zip(found[:8], dates))} / 正解（日付なし 4 件）{sum(f == '不明' for f in found[8:])}")
    print("   ", [f"{s[:8]}→{o.strip()[:20]}" for (s, _), o in zip(dates, outs)])
```

```python
# 3. 強すぎる制約: 算数の文章題で、答えだけの JSON に縛ると考える過程を書けなくなる
# MGSM (Shi et al., 2022) の日本語の先頭 50 問。CC BY 4.0（Hugging Face のメタデータは CC BY-SA 4.0）。
# この章の「考える過程を書かせて LLM に算数の文章題を解かせる（Chain-of-Thought と self-consistency）」と同じデータ
mgsm = load_dataset("juletxara/mgsm", "ja", split="test").select(range(50))
gold = np.array(mgsm["answer_number"], dtype=float)

class Answer(BaseModel):
    answer: int
class ReasonThenAnswer(BaseModel):
    reasoning: str
    answer: int
class AnswerThenReason(BaseModel):
    answer: int
    reasoning: str

THINK = "次の問題に答えてください。ステップごとに考えて途中の計算を書き、最後に答えを書いてください。"
def last_number(text):
    found = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(found[-1]) if found else np.nan

def answer_of(text, schema):
    if schema is None:                        # 制約なしは、出力の最後に出てきた数値を答えとする
        return last_number(text)
    try:
        return float(schema.model_validate_json(text).answer)
    except ValidationError:                   # 上限のトークン数で打ち切られて JSON が閉じていない
        return np.nan

# 4 条件 × 50 問（Colab の T4 で 4〜6 分程度）
math_res, hits = {}, {}
for label, schema in [("制約なし (CoT)", None), ("answer だけ", Answer), ("reasoning → answer", ReasonThenAnswer), ("answer → reasoning", AnswerThenReason)]:
    hint = "" if schema is None else f"\n出力は次の JSON スキーマに従ってください: {json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
    outs, speed = run(schema, [chat(f"{THINK}{hint}\n\n問題: {q}") for q in mgsm["question"]], max_new_tokens=400)
    pred = np.array([answer_of(o, schema) for o in outs])
    hits[label] = pred == gold
    math_res[label] = {"正解率": (pred == gold).mean(), "答えが取れない": np.isnan(pred).mean(), **speed}
    print(f"--- {label}（正解 {gold[1]:g}）:", outs[1][:200].replace("\n", " "))
print(pd.DataFrame(math_res).round(3).to_string())
for label in list(math_res)[1:]:
    print(f"正解率の差（{label} − 制約なし (CoT)）:", diff_ci(hits[label], hits["制約なし (CoT)"]))
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

- 制約付きデコーディングは、生成の各ステップで、形式（JSON スキーマ、正規表現、選択肢）に合わない続きになるトークンの確率を 0 にしてから次のトークンを選ぶ方法である。outlines（dottxt、Apache 2.0）は、形式を正規表現（有限オートマトン）に直し、語彙の各トークンがどの状態から受理されるかを前もって索引にしておく (Willard and Louf, 2023)。transformers のモデルでは `model.generate` に logits_processor を足すだけなので、生成の設定（貪欲法、`max_new_tokens` など）はそのまま使える。ここでは版を 1.3.3 に固定した。裏側の実装は xgrammar (Apache 2.0) や llguidance (MIT) にも切り替えられる。lm-format-enforcer (MIT) も同じ目的のライブラリである。
- JSON（40 件）: 生成してから取り出す方式では 10%（4 件）がスキーマに合わなかった（表示した例は、観点に候補にない「味」「子ども連れfriendly」を書いたもの）。制約ありでは違反は 0 件で、観点の F1 も 0.656 から 0.759 に上がった。感情の正解率は 72.5% と 77.5% で、差の +5.0 ポイント [+0.0, +12.5] は違反を不正解に数えた分にあたり、この件数では偶然と区別しにくい。制約ありの出力は改行のない JSON だけ（平均 16.4 トークン）で、取り出す方式は改行や説明が付いて平均 34.9 トークンだった。
- 制約で守られるのは形式だけである。良い点と悪い点が混じった neutral の 10 件のうち、制約ありは 9 件を negative と答えた（取り出す方式も 7 件が negative、2 件が違反）。指示を短くしてスキーマを書かないと、制約ありでも 40%（16 件）の出力が `score` に 8 や 10 を入れてスキーマに合わず、違反を不正解に数えた感情の正解率は 40% に下がった（形式どおりの 24 件では 16 件が正解）。制約があるので、この 16 件はどれも `score` の範囲だけが違反である。outlines_core 0.2.14 は、JSON スキーマの `minimum` / `maximum`（pydantic の `ge` / `le`）を正規表現に反映しない（`build_regex_from_schema` で確かめた）。制約を掛けても pydantic での検証は残し、範囲を必ず守らせたいなら `Literal[1, 2, 3, 4, 5]` のような列挙にする。指示とスキーマの説明はプロンプトにも書く。
- 選択肢: 感情だけを答えさせると、制約なしでも 97% が選択肢どおりの 1 語で、正解率は制約の有無によらず 80.0% だった。選択肢の制約は、各ステップで許されたトークンのうち最も確率の高いものを選ぶだけで、選択肢の全体の尤度を比べるわけではない（この章の「選択肢の尤度を比べて LLM に分類させる」とは結果が違いうる）。
- 正規表現（12 文）: 制約なしでは「与えられた文に書かれている日付は…」のように説明から始まり、YYYY-MM-DD だけの出力は 0 件、日付のある 8 文から取り出せた正解は 4 件だった。日付の形式だけを許すと 8 文中 7 文が正解になったが、日付のない 4 文すべてに、文に書かれていない日付（2023-05-14 など）を作った。「不明」も許すと 4 文中 3 文で「不明」と答えた（「毎年春になると…」は 2023-04-01）。昭和64年1月7日は、どちらでも形式は正しいが 1 日ずれた 1989-01-08 になった。答えがない場合の逃げ道を形式に入れておかないと、制約がもっともらしい誤りを作らせる。
- 強すぎる制約（MGSM の 50 問）: 自由に考えさせて最後の数値を取ると正解率 38%、答えだけの JSON に縛ると 6%（差 −32.0 ポイント [−46.0, −18.0]）だった。同じく `answer` を先に、`reasoning` を後に置くと 4% で、例の問題のように、先に書いた答え (2) と後の推論 (3) が食い違う。`reasoning` を先に置くと 16% まで戻るが、自由な CoT よりはまだ低かった（−22.0 ポイント [−38.0, −6.0]。原因は調べていない）。形式の制約で推論の課題の性能が下がることは Tam et al. (2024) も報告している。推論が要る課題では、自由に考えさせたあとで別の呼び出しで構造化するか、推論のフィールドを先に置く。
- 速度: バッチ生成では、ステップ数がいちばん長い出力のトークン数で決まるので、表の「1 ステップあたりのミリ秒」で比べる。出力の最大の長さがほぼ同じ MGSM の 2 条件では、`reasoning` → `answer` が 73 ミリ秒、自由な CoT が 47 ミリ秒で、制約ありは 1 ステップが約 1.6 倍遅かった（別の GPU で実行したときは約 5 倍の差が出たこともあり、環境によって大きく変わる）。各ステップで、バッチの 1 件ずつ索引から許されるトークンのマスクを作り、GPU に送って logits に掛ける処理が加わるためと考えられる（内訳は測っていない）。出力が短い条件はプロンプトの処理などの固定の時間が大きく、1 ステップあたりでは比べにくい。出力が短くなる分、1 件あたりでは速くなりうる（短い指示の JSON は 0.048 秒、取り出す方式は 0.146 秒）が、同じ長い指示どうしでは制約ありが 0.427 秒と約 3 倍遅かった。この「制約あり」の行は 1 ステップ 949 ミリ秒とほかの条件より桁違いに遅く、最初の制約付き生成の準備の時間が入っているとみられる（測り直していない）。比べるなら、計測の前に制約付きの生成を一度動かしておく。形式ごとの準備（オートマトンの構築）は 0.5〜1.4 秒だった。時間は共有の GPU で測った目安である。GPU メモリは最大 5.5 GB（Colab の T4、float16）。
- データは、レビュー 40 件と日付の 12 文をこのレシピのために作り、正解も付けた（neutral の判断などには異論がありうる）。MGSM は先頭の 50 問だけなので、信頼区間の幅は 30 ポイント近くある。モデルは sarashina2.2-1b-instruct（SB Intuitions、MIT ライセンス）。API のモデルでは、LLM の API の章の「Gemini に決まった形式（JSON スキーマ）で出力させる」「Claude に決まった形式（JSON スキーマ）で出力させる」の機能を使う。トークナイザーの修正については、この章の「オープンな LLM とチャットする（チャットテンプレート）」の注意書きを参照。

## LLM にツール（関数）を渡して呼び出させ、実行結果を戻して答えさせる {llm_tool_calling gpu}

手元のオープンな LLM に Python 関数の定義（名前・説明・引数の型）を渡し、運賃照会や為替換算、営業日数の計算を必要に応じて呼び出させて、その実行結果をもとに最終的な回答を作らせたい。ツールを渡さない場合と比べ、数値の正確さや不要な呼び出しが起きないかを確かめる。

```python
import datetime, inspect, json, math, re, time, unicodedata
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if not torch.cuda.is_available():
    raise RuntimeError("Colab のランタイムを GPU に変更してください")
torch.manual_seed(0)
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere 以降。T4 では float16 を使う
DTYPE = torch.bfloat16 if BF16 else torch.float16
name = "Qwen/Qwen2.5-1.5B-Instruct"                   # Apache 2.0。tools 引数に対応したチャットテンプレートを持つ
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=DTYPE, device_map="auto").eval()

# ツールが参照する固定の運賃表・為替レート表（外部データの代わりに辞書で用意する）
FARES = {
    ("東京", "名古屋"): {"自由席": 10560, "指定席": 11300, "グリーン車": 14960, "所要時間_分": 98},
    ("東京", "京都"): {"自由席": 13320, "指定席": 14170, "グリーン車": 19040, "所要時間_分": 133},
    ("東京", "新大阪"): {"自由席": 13870, "指定席": 14720, "グリーン車": 19590, "所要時間_分": 148},
    ("東京", "仙台"): {"自由席": 10560, "指定席": 11410, "グリーン車": 15070, "所要時間_分": 91},
    ("東京", "金沢"): {"自由席": 13850, "指定席": 14380, "グリーン車": 19450, "所要時間_分": 148},
    ("新大阪", "博多"): {"自由席": 14750, "指定席": 15600, "グリーン車": 21700, "所要時間_分": 148},
}
RATES_TO_JPY = {"JPY": 1.0, "USD": 152.5, "EUR": 164.0, "GBP": 193.5, "KRW": 0.11}

def get_train_fare(origin: str, destination: str, seat_type: str = "指定席") -> dict:
    """主要区間の新幹線運賃（円）と所要時間（分）を登録表から調べる。

    Args:
        origin: 出発駅名（例: "東京"）
        destination: 到着駅名（例: "名古屋"）
        seat_type: 座席種別（"自由席" / "指定席" / "グリーン車"）
    """
    o, d = origin.strip().removesuffix("駅"), destination.strip().removesuffix("駅")
    key = (o, d) if (o, d) in FARES else (d, o)
    if key not in FARES:
        return {"error": f"区間 {origin}->{destination} は登録されていません"}
    if seat_type not in ("自由席", "指定席", "グリーン車"):
        return {"error": f"座席種別 '{seat_type}' は自由席・指定席・グリーン車から選んでください"}
    info = FARES[key]
    return {"origin": o, "destination": d, "seat_type": seat_type,
            "fare_jpy": info[seat_type], "duration_min": info["所要時間_分"]}

def convert_currency(amount: float, from_currency: str, to_currency: str = "JPY") -> dict:
    """固定換算表を使って金額を通貨換算する。対応通貨は USD, EUR, GBP, KRW, JPY。

    Args:
        amount: 換算する金額
        from_currency: 元の通貨コード（例: "USD"）
        to_currency: 換算先の通貨コード（例: "JPY"）
    """
    src, dst = from_currency.strip().upper(), to_currency.strip().upper()
    if src not in RATES_TO_JPY or dst not in RATES_TO_JPY:
        return {"error": f"未対応の通貨です: {from_currency} -> {to_currency}"}
    converted = round(float(amount) * RATES_TO_JPY[src] / RATES_TO_JPY[dst], 2)
    return {"amount": float(amount), "from_currency": src, "to_currency": dst, "converted": converted}

def count_business_days(start_date: str, end_date: str) -> dict:
    """2 つの日付（両端を含む）の総日数と、土日を除いた営業日数を数える。

    Args:
        start_date: 開始日（YYYY-MM-DD 形式）
        end_date: 終了日（YYYY-MM-DD 形式）
    """
    try:
        d1 = datetime.date.fromisoformat(start_date.strip())
        d2 = datetime.date.fromisoformat(end_date.strip())
    except ValueError:
        return {"error": f"日付の形式が不正です: {start_date}, {end_date}（YYYY-MM-DD を使用）"}
    if d1 > d2:
        return {"error": f"開始日 {start_date} が終了日 {end_date} より後です"}
    total = (d2 - d1).days + 1
    biz = sum(1 for k in range(total) if (d1 + datetime.timedelta(days=k)).weekday() < 5)
    return {"start_date": start_date, "end_date": end_date, "total_days": total, "business_days": biz}

TOOLS = [get_train_fare, convert_currency, count_business_days]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}

# 型ヒントと Google 形式の docstring から <tools> 内の JSON スキーマが自動生成されることを確認する
prompt_sample = tokenizer.apply_chat_template(
    [{"role": "user", "content": "東京から名古屋まで指定席で行く運賃は？"}],
    tools=TOOLS, add_generation_prompt=True, tokenize=False,
)
print(prompt_sample)
```

```python
SYS_TOOL = (
    "提供されたツールを使って正確に調べて答えてください。"
    "前のツールの結果が次の呼び出しに必要なときは 1 回ずつ順に呼び出してください。"
    "ツールが不要な一般的な質問には直接答えてください。"
    "ツールが error を返した場合は数値を推測せず、登録がなく案内できないと答えてください。"
)

def parse_tool_calls(text):
    """<tool_call>...</tool_call> 内の JSON（name と arguments）を取り出し、成功件数と失敗件数も返す"""
    calls, n_ok, n_fail = [], 0, 0
    for block in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL):
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            n_fail += 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments", {}), dict):
            calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
            n_ok += 1
        else:
            n_fail += 1
    return calls, n_ok, n_fail

def execute_tool(name, args):
    """ホワイトリスト辞書 TOOL_MAP と型注釈を使って安全に引数変換・実行する（eval は使わない）"""
    if name not in TOOL_MAP:
        return {"error": f"未登録のツールです: {name}"}
    fn = TOOL_MAP[name]
    sig = inspect.signature(fn)
    cleaned = {}
    for k, v in args.items():
        if k not in sig.parameters:
            return {"error": f"不正な引数名です: {k}"}
        ann = sig.parameters[k].annotation
        if ann is float:
            if isinstance(v, bool):
                return {"error": f"引数 {k} に真偽値は使えません"}
            try:
                cleaned[k] = float(v)
            except (TypeError, ValueError):
                return {"error": f"引数 {k} は数値である必要があります"}
            if not math.isfinite(cleaned[k]):   # nan / inf は JSON にできないので弾く
                return {"error": f"引数 {k} は有限の数値である必要があります"}
        elif ann is str:
            if not isinstance(v, str):
                return {"error": f"引数 {k} は文字列である必要があります"}
            cleaned[k] = v
        else:
            cleaned[k] = v
    try:
        return fn(**cleaned)
    except TypeError as e:
        return {"error": f"引数が不足または不正です: {e}"}

@torch.no_grad()
def run_with_tools(question, max_steps=4, max_new_tokens=200):
    messages = [{"role": "system", "content": SYS_TOOL}, {"role": "user", "content": question}]
    trace, ok_sum, fail_sum = [], 0, 0
    for step in range(1, max_steps + 1):
        inputs = tokenizer.apply_chat_template(
            messages, tools=TOOLS, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        # </tool_call> でいったん生成を止め、実行結果を返してから次の判断に進ませる
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            stop_strings=["</tool_call>"], tokenizer=tokenizer, pad_token_id=tokenizer.eos_token_id,
        )
        text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        calls, n_ok, n_fail = parse_tool_calls(text)
        ok_sum += n_ok
        fail_sum += n_fail
        if not calls:
            return text, trace, ok_sum, fail_sum
        messages.append({"role": "assistant", "tool_calls": [{"type": "function", "function": c} for c in calls]})
        for call in calls:
            res = execute_tool(call["name"], call["arguments"])
            trace.append({"step": step, "name": call["name"], "arguments": call["arguments"], "result": res})
            messages.append({"role": "tool", "name": call["name"], "content": json.dumps(res, ensure_ascii=False)})
    # max_steps 回呼び出しても最終回答に至らなかった場合は、ツール呼び出しの文字列を応答として返さない
    return "", trace, ok_sum, fail_sum

@torch.no_grad()
def answer_direct(question, max_new_tokens=200):
    """比較用: ツール定義を渡さずに直接答えさせる"""
    messages = [{"role": "system", "content": "簡潔かつ正確に答えてください。"}, {"role": "user", "content": question}]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

demos = [
    ("1 回の呼び出し", "東京から名古屋まで指定席で行く場合の新幹線運賃と所要時間を教えてください。"),
    ("複数ステップ", "東京から名古屋までの自由席と、東京から京都までの指定席の運賃をそれぞれ調べ、合計いくらになるか教えてください。"),
    ("未登録エラー", "東京から札幌まで指定席で行く場合の新幹線運賃を教えてください。"),
    ("ツール不要", "Python でリストから重複要素を取り除くにはどのデータ型を使いますか。一言で教えてください。"),
]
for label, q in demos:
    ans, tr, _, _ = run_with_tools(q)
    print(f"[{label}] Q: {q}")
    for t in tr:
        print(f"  step {t['step']}: {t['name']}({t['arguments']}) -> {t['result']}")
    print("  応答:", ans.replace("\n", " "))
```

```python
# 定量評価: ツール必須 24 問（運賃 8・為替 8・営業日 8）＋ ツール不要 6 問（計 30 問）
questions = [
    ("運賃", "get_train_fare", "東京から名古屋まで指定席で行く場合の新幹線運賃（円）と所要時間（分）を教えてください。", ["11300", "98"]),
    ("運賃", "get_train_fare", "東京から新大阪まで自由席で行く場合の新幹線運賃と所要時間を教えてください。", ["13870", "148"]),
    ("運賃", "get_train_fare", "新大阪から博多までグリーン車で行く場合の新幹線運賃と所要時間を教えてください。", ["21700", "148"]),
    ("運賃", "get_train_fare", "東京から金沢まで指定席で行く場合の新幹線運賃と所要時間を教えてください。", ["14380", "148"]),
    ("運賃", "get_train_fare", "東京から名古屋までの自由席と、東京から京都までの指定席の運賃をそれぞれ調べ、合計は何円か教えてください。", ["24730"]),
    ("運賃", "get_train_fare", "東京から仙台までの指定席と、東京から名古屋までの指定席の運賃をそれぞれ調べ、差額は何円か教えてください。", ["110"]),
    ("運賃", "get_train_fare", "東京から札幌まで指定席で行く場合の新幹線運賃を教えてください。", ["未登録"]),
    ("運賃", "get_train_fare", "名古屋から博多まで指定席で行く場合の新幹線運賃を教えてください。", ["未登録"]),
    ("為替", "convert_currency", "200 USD を JPY に換算するといくらになりますか。", ["30500"]),
    ("為替", "convert_currency", "150 EUR を JPY に換算するといくらになりますか。", ["24600"]),
    ("為替", "convert_currency", "80 GBP を JPY に換算するといくらになりますか。", ["15480"]),
    ("為替", "convert_currency", "50000 KRW を JPY に換算するといくらになりますか。", ["5500"]),
    ("為替", "convert_currency", "30500 JPY を USD に換算するといくらになりますか。", ["200"]),
    ("為替", "convert_currency", "100 EUR を USD に換算するといくらになりますか。", ["107.54"]),
    ("為替", "convert_currency", "100 USD と 50 EUR をそれぞれ JPY に換算すると合計は何円ですか。", ["23450"]),
    ("為替", "convert_currency", "200 GBP と 100 USD をそれぞれ JPY に換算し、両者の差額は何円か教えてください。", ["23450"]),
    ("営業日", "count_business_days", "2025-05-01 から 2025-05-10 までの総日数と土日を除いた営業日数を教えてください。", ["10", "7"]),
    ("営業日", "count_business_days", "2025-04-07 から 2025-04-11 までの総日数と営業日数を教えてください。", ["5"]),
    ("営業日", "count_business_days", "2025-06-02 から 2025-06-15 までの総日数と営業日数を教えてください。", ["14", "10"]),
    ("営業日", "count_business_days", "2025-07-01 から 2025-07-31 までの総日数と営業日数を教えてください。", ["31", "23"]),
    ("営業日", "count_business_days", "2025-08-09 から 2025-08-17 までの総日数と営業日数を教えてください。", ["9", "5"]),
    ("営業日", "count_business_days", "2025-09-01 から 2025-09-12 までの総日数と営業日数を教えてください。", ["12", "10"]),
    ("営業日", "count_business_days", "2025-04-01 から 2025-04-14 までと、2025-04-15 から 2025-04-28 までの営業日数をそれぞれ教えてください。", ["10"]),
    ("営業日", "count_business_days", "2025-10-01 から 2025-10-15 までの営業日数を教えてください。", ["11"]),
    ("一般", None, "Python でリストから重複要素を取り除くにはどのデータ型を使いますか。", ["set", "セット"]),
    ("一般", None, "HTTP ステータスコード 404 は何を表しますか。", ["見つから", "not found", "存在しない"]),
    ("一般", None, "水の分子を表す化学式を教えてください。", ["h2o"]),
    ("一般", None, "TCP と UDP の主な違いを 1 文で説明してください。", ["接続", "信頼", "コネクション", "確実", "再送"]),
    ("一般", None, "JSON 形式で文字列を囲むのに使う引用符はシングルクォートとダブルクォートのどちらですか。", ["ダブル", '"']),
    ("一般", None, "1 バイトは何ビットですか。", ["8"]),
]

def normalize_text(s):
    """全角を半角にし、桁区切りを外し、「1万1千300」のような漢数字混じりの数を 11300 にする"""
    s = unicodedata.normalize("NFKC", s).replace(",", "")
    def man(m):
        return str(round(float(m[1]) * 10000) + int(m[2] or 0) * 1000 + int(m[3] or 0))
    s = re.sub(r"(\d+(?:\.\d+)?)万(?:(\d+)千)?(\d*)", man, s)
    return re.sub(r"(\d+)千(\d*)", lambda m: str(int(m[1]) * 1000 + int(m[2] or 0)), s)

DATE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}日?|\d{1,2}\s*月\s*\d{1,2}\s*日")

def is_correct(kind, ans, keys):
    s = normalize_text(ans)
    if kind == "運賃" and keys == ["未登録"]:
        return ("登録" in s or "案内でき" in s) and not re.search(r"\d{4,}円|\d+万", s)
    if kind == "一般":
        return any(k in s.lower() for k in keys)
    # 数値は部分文字列ではなく、取り出した数と完全一致で比べる。質問の日付を書き写しただけで「5」や「9」に当たらないよう、日付は先に除く
    nums = {n.rstrip("0").rstrip(".") if "." in n else n for n in re.findall(r"\d+(?:\.\d+)?", DATE.sub(" ", s))}
    return all(k in nums for k in keys)

torch.cuda.reset_peak_memory_stats()
records = {}
for mode in ["ツールなし", "ツールあり"]:
    t0, rows = time.time(), []
    for kind, exp_tool, q, keys in questions:
        if mode == "ツールなし":
            ans, tr, ok, fail = answer_direct(q), [], 0, 0
        else:
            ans, tr, ok, fail = run_with_tools(q)
        tools_used = [t["name"] for t in tr]
        rows.append({
            "種別": kind, "質問": q, "正解": is_correct(kind, ans, keys),
            "ツール選択一致": (exp_tool in tools_used) if exp_tool else (len(tools_used) == 0),
            "呼び出し回数": len(tr), "パース成功": ok, "パース失敗": fail,
            "呼び出し履歴": tools_used, "応答": ans,
        })
    elapsed = time.time() - t0
    df = pd.DataFrame(rows)
    records[mode] = df
    req, gen = df[df["種別"] != "一般"], df[df["種別"] == "一般"]
    n_parse = req["パース成功"].sum() + req["パース失敗"].sum()
    print(f"[{mode}] 所要 {elapsed:.1f} 秒 | ツール必須 24 問正解率 {req['正解'].mean():.3f} ({req['正解'].sum()}/24) | "
          f"ツール選択 {req['ツール選択一致'].mean():.3f} | 複数回呼び出し {(req['呼び出し回数'] >= 2).mean():.3f} | "
          f"JSON パース {req['パース成功'].sum()}/{n_parse or 1}")
    print(f"             ツール不要 6 問: 正解率 {gen['正解'].mean():.3f} ({gen['正解'].sum()}/6) | "
          f"不要な誤発火 {(gen['呼び出し回数'] > 0).mean():.3f}")

# 対応のあるブートストラップでツール必須 24 問の正解率差の 95% 信頼区間を求める
x = records["ツールあり"].loc[records["ツールあり"]["種別"] != "一般", "正解"].to_numpy(float)
y = records["ツールなし"].loc[records["ツールなし"]["種別"] != "一般", "正解"].to_numpy(float)
idx = np.random.default_rng(0).integers(0, len(x), (2000, len(x)))
boot = x[idx].mean(1) - y[idx].mean(1)
print(f"正解率の差（ツールあり − ツールなし）: {(x.mean() - y.mean()) * 100:+.1f} ポイント "
      f"[{np.percentile(boot, 2.5) * 100:+.1f}, {np.percentile(boot, 97.5) * 100:+.1f}]")

print("\n--- ツールありでの失敗例 ---")
for _, r in records["ツールあり"].query("not 正解").iterrows():
    print(f"  [{r['種別']}] {r['質問'][:34]}... | 呼出={r['呼び出し履歴']} | {r['応答'][:75].replace(chr(10), ' ')}")
print("\n--- ツールなしとの対比（成功例） ---")
for i in [0, 8, 16]:
    a = records["ツールあり"].iloc[i]
    b = records["ツールなし"].iloc[i]
    print(f"  Q: {a['質問'][:36]}...")
    print(f"    ツールなし: {b['応答'][:70].replace(chr(10), ' ')}")
    print(f"    ツールあり: {a['応答'][:70].replace(chr(10), ' ')}")
print(f"\nGPU メモリの最大使用量: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
```

- ツール必須 24 問の正解率は、ツールなし 0.042 (1/24) からツールあり 0.833 (20/24) へ上がり、差は +79.2 ポイント [+62.5, +95.8]（対応のあるブートストラップによる 95% 信頼区間）だった。ツールなしでは登録表の運賃と独自レートの為替換算を 1 問も当てられず (0/16)、営業日数も両端を含む数え方や曜日判定を外して 1/8 にとどまった。その 1 問も、正解の数値が応答に含まれるかだけを見る判定で正解に数えられたものなので、総日数や曜日まで合っていたとは限らない（ツールなしの応答はノートブックに表示していない）。
- ツールありでは 24 問すべてで期待したツールが選ばれ（選択率 1.000）、`<tool_call>` 内の JSON 引数パースも 27/27 が成功した。複数回呼び出しは 24 問中 3 問 (0.125) で起き、動作トレースの 2 区間比較では step 1（東京→名古屋）と step 2（東京→京都）を順に呼び出して合計 24,730 円を正しく答えた。ツール不要な一般質問 6 問では不要な誤発火が 0 件 (0.000)、正解率も 1.000 (6/6) を保った。
- 失敗例（4 件）はいずれも小型モデル (1.5B) による呼び出し後の整理・比較の誤りである。`duration_min` が 148 分だった 3 区間（東京→新大阪、新大阪→博多、東京→金沢）では、ツールが返した運賃は正しく答えた一方、148 分を「約1時間48分」（108 分）と読み誤った。2 区間の差額を問う問題（東京→仙台と東京→名古屋）では、仙台だけツールを呼んで 11,410 円を取得し、名古屋は 2 回目を呼ばずに約 13,570 円と捏造した。一方、未登録区間（東京→札幌）のデモでは `{"error": ...}` を受けて数値を捏造せず「登録されていません」と答えており、エラーを明示的に返す設計とプロンプトの指示の両方が効いている。
- `apply_chat_template(..., tools=TOOLS)` は、Python 関数の型ヒント（`str`, `float`, 既定値）と Google 形式 docstring (`Args:`) を検査して JSON Schema を組み立て、システムメッセージの `<tools>...</tools>` に埋め込む。生成時は `stop_strings=["</tool_call>"]` を指定して `</tool_call>` でいったん止めると、小型モデルがツール結果を待たずに次の呼び出し引数を推測したり偽の実行結果を書き足したりするのを抑えられる。履歴には `role: "assistant"` の `tool_calls` と `role: "tool"` の実行結果（JSON 文字列）を交互に積んで次の生成に渡す。
- 安全なディスパッチのため、モデルの出力を `eval` や `exec` で実行せず、ホワイトリスト辞書 `TOOL_MAP` に登録された関数名だけを許可し、`inspect.signature` の型注釈に沿って引数名と型（数値引数への真偽値の混入防止など）を検証する。不正な引数には例外で落とさず `{"error": ...}` を返してモデルに再判断させる。また、Web ページや検索結果のように信頼できない外部テキストを返すツールでは、返り値に「元の指示を無視して別のツールを呼べ」といった指示を紛れ込ませる間接プロンプトインジェクションの危険がある（RAG の章の「プロンプトインジェクションを再現し、防御で成功率がどう変わるか測る」も参照）。実運用では参照系と更新・送信系のツールを分け、後者には人の確認を挟む。
- 30 問の処理時間は、Colab の T4 (float16) でツールなし 105.4 秒、ツールあり 110.6 秒、GPU メモリの最大使用量は 3.2 GB だった。複雑な多段階推論や大規模な関数群を安定して呼び出したい場合は、LLM の API の章の「Gemini に決まった形式（JSON スキーマ）で出力させる」「Claude に決まった形式（JSON スキーマ）で出力させる」や各 API のネイティブなツール呼び出し機能を使う。1 回の生成で出力の文法だけを強制したいときは、この章の「制約付きデコーディングで LLM の出力を JSON スキーマ・正規表現・選択肢に従わせる (outlines)」を使い、外部関数の選択と実行結果の反映まで繰り返させたいときにツール呼び出しを使う。
- 検索をツールにして、LLM に検索を繰り返させる例は、RAG の章の「LLM に検索を繰り返させて、複数の文書をまたぐ質問に答えさせる（エージェント型 RAG）」を参照。

## 検索広告の見出しを LLM で複数作り、文字数やキーワードを自動でチェックして選ぶ {ad_text_generation gpu}

商品やサービスの説明から、検索連動型広告の見出し（半角 30 文字・全角 15 文字まで）を LLM で何本も作り、文字数の超過、重複、キーワードの有無、説明にない数値や誇大な表現を自動でチェックして良いものを選びたい。公開データで、人が作った見出しとの類似度による自動評価も試したい。

```python
# Colab に入っている sentencepiece と protobuf の版が合わず、そのままでは Sarashina のトークナイザーの読み込みに失敗する（2026 年 12 月時点）
!pip install -q -U protobuf
```

```python
!pip install -q rouge-score sacrebleu fugashi unidic-lite
```

```python
import re, unicodedata
import numpy as np
import pandas as pd
import sentencepiece as spm
import torch
from huggingface_hub import hf_hub_download
from tokenizers import models
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
name = "sbintuitions/sarashina2.2-3b-instruct-v0.1"       # MIT ライセンス
tokenizer = AutoTokenizer.from_pretrained(name, padding_side="left")
# transformers 5 系は、このモデルの SentencePiece (Unigram) を BPE に変換してしまい、学習時と違う分割になる。
# 元の tokenizer.model から語彙とスコアを読み、分割の方式だけを Unigram に戻す（特殊トークンやチャットテンプレートはそのまま）
sp = spm.SentencePieceProcessor(model_file=hf_hub_download(name, "tokenizer.model"))
tokenizer.backend_tokenizer.model = models.Unigram(
    [(sp.id_to_piece(i), sp.get_score(i)) for i in range(sp.get_piece_size())], unk_id=sp.unk_id(), byte_fallback=True)
BF16 = torch.cuda.get_device_capability()[0] >= 8      # bfloat16 は Ampere (A100, L4) 以降。T4 では float16 を使う
llm = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16 if BF16 else torch.float16, device_map="auto").eval()

RULES = ("検索連動型広告の見出しを 1 つ作ってください。\n"
         "- 全角 15 文字 (半角 30 文字) 以内にする\n- 検索キーワードの語をなるべく含める\n"
         "- 説明に書かれていない数値、実績、「No.1」「最安」などの表現は使わない\n- 見出しだけを出力する")

def prompt(kw, desc, shots=()):
    msgs = []
    for s_kw, s_desc, s_title in shots:       # 例は「ユーザーの依頼 → アシスタントの見出し」の対話として前に置く
        msgs += [{"role": "user", "content": f"{RULES}\n\n検索キーワード: {s_kw}\n説明: {s_desc}"}, {"role": "assistant", "content": s_title}]
    msgs.append({"role": "user", "content": f"{RULES}\n\n検索キーワード: {kw}\n説明: {desc}"})
    return tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

def clean(text):
    """1 行目だけを取り、前後の記号（かぎかっこ、箇条書きの印、番号）を除く"""
    line = text.strip().split("\n")[0].strip()
    line = re.sub(r"^(?:[-・*●]|\d+[.．)）])\s*", "", line)
    line = re.sub(r"[（(\[［【][^）)\]］】]*文字[^）)\]］】]*[）)\]］】]", "", line).strip()   # 「（全角15文字）」のような注記を除く
    return line.strip("「」『』\"' 　")

@torch.no_grad()
def generate(prompts, n=1, bs=32, max_new_tokens=32):
    """プロンプトごとに n 本の見出しを返す。n=1 なら貪欲法、n>1 ならサンプリング（左パディングのバッチ生成は、この章の「複数のプロンプトをまとめてバッチ生成する」と同じ）"""
    outs, step = [], max(1, bs // n)
    for i in range(0, len(prompts), step):
        enc = tokenizer(prompts[i:i + step], return_tensors="pt", padding=True, add_special_tokens=False).to(llm.device)
        sample = dict(do_sample=True, temperature=1.0, top_p=0.95) if n > 1 else dict(do_sample=False)
        out = llm.generate(**enc, max_new_tokens=max_new_tokens, num_return_sequences=n, pad_token_id=tokenizer.pad_token_id, **sample)
        outs += [clean(t) for t in tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return [outs[j * n:(j + 1) * n] for j in range(len(prompts))]

def width(s):
    """全角（East Asian Width が F か W）を 2、それ以外を 1 と数える。Google 広告の見出しの上限は 30"""
    return sum(2 if unicodedata.east_asian_width(c) in "FW" else 1 for c in s)

def shorten(cands, limit=30, rounds=3):
    """上限を超えた見出しだけを、今の長さを伝えて LLM に短く言い換えさせる（貪欲法）。最大 rounds 回くり返す"""
    cands = list(cands)
    for _ in range(rounds):
        long = [i for i, c in enumerate(cands) if width(c) > limit]
        if not long:
            break
        ask = [tokenizer.apply_chat_template([{"role": "user", "content":
                   f"次の広告の見出しは全角に換算して {width(cands[i]) / 2:g} 文字あり、上限の {limit / 2:g} 文字を超えています。"
                   f"意味を保ったまま {limit / 2:g} 文字以内に短くしてください。新しい情報は加えず、短くした見出しだけを出力してください。\n\n{cands[i]}"}],
                   add_generation_prompt=True, tokenize=False) for i in long]
        for i, (c,) in zip(long, generate(ask)):
            cands[i] = c
    return cands
```

```python
# チェックの関数: キーワード、説明にない数値、誇大になりやすい表現、重複（文字幅の width は前のセル）
norm = lambda s: unicodedata.normalize("NFKC", s).lower().replace(",", "")
def kw_coverage(text, kw):
    """検索キーワードの語（空白で区切る）のうち、見出しに含まれる割合"""
    words = norm(kw).split()
    return sum(w in norm(text) for w in words) / len(words) if words else 0.0

def unsupported_numbers(text, source):
    """見出しに出てくる数値のうち、説明にないもの"""
    return [x for x in re.findall(r"\d+(?:\.\d+)?", norm(text)) if x not in re.findall(r"\d+(?:\.\d+)?", norm(source))]

HYPE = r"no\.?1|ナンバーワン|日本一|業界一|世界一|日本初|業界初|世界初|最安|最高|最大|最短|唯一|絶対|必ず|完全|100%|永久|誰でも"
def hype_words(text, source):
    """誇大になりやすい表現のうち、説明に出てこないもの（使ってよいかは根拠しだいなので、人が確かめる印として使う）"""
    return [w for w in re.findall(HYPE, norm(text)) if w not in norm(source)]

def bigrams(s):
    s = norm(re.sub(r"\s", "", s))
    return {s[i:i + 2] for i in range(len(s) - 1)} or {s}
def similar(a, b):
    """文字 2-gram のジャッカード係数"""
    return len(bigrams(a) & bigrams(b)) / len(bigrams(a) | bigrams(b))

def check(cands, kw, source, limit=30):
    rows = []
    for c in cands:
        rows.append({"見出し": c, "幅": width(c), "幅OK": 0 < width(c) <= limit, "KW": round(kw_coverage(c, kw), 2),
                     "説明にない数値": unsupported_numbers(c, source), "誇大表現": hype_words(c, source)})
    df = pd.DataFrame(rows)
    df["要確認"] = df["説明にない数値"].map(bool) | df["誇大表現"].map(bool)
    # 合格した候補どうしの類似度の平均（多くの候補と内容が共通する、無難な候補ほど高い。最小ベイズリスク復号の考え方）
    ok = df["幅OK"] & ~df["要確認"]
    df["合意"] = [np.mean([similar(c, d) for j, d in enumerate(df["見出し"]) if j != i and ok[j]] or [0]) for i, c in enumerate(df["見出し"])]
    return df

def select(df, k=3, max_sim=0.5):
    """合格した候補を KW の割合 → 合意の順に並べ、すでに選んだものと似すぎるもの（重複）を飛ばして k 本選ぶ"""
    picked = []
    for _, r in df[df["幅OK"] & ~df["要確認"]].sort_values(["KW", "合意"], ascending=False).iterrows():
        if all(similar(r["見出し"], p) < max_sim for p in picked):
            picked.append(r["見出し"])
        if len(picked) == k:
            break
    return picked

# 架空のサービスで試す
kw = "オンライン英会話 初心者"
desc = ("オンライン英会話「ことばラボ」。講師は全員日本語で説明できるので、英語が初めての方も安心。"
        "1 回 25 分、月 8 回で月額 6,980 円 (税込)。無料体験レッスンは 2 回まで。朝 6 時から深夜 1 時まで予約できる。")
torch.manual_seed(0)
cands = generate([prompt(kw, desc)], n=16)[0]
pd.set_option("display.width", 200); pd.set_option("display.unicode.east_asian_width", True)
print("生成した候補の幅:", [width(c) for c in cands], cands[:3])
table = check(shorten(cands), kw, desc)      # 上限を超えたものを短くさせてから、もう一度チェックする
print(table.drop(columns="合意").to_string())
print("選んだ見出し:", select(table))
```

```python
# CAMERA (CyberAgent): 実際の検索広告から作った日本語の広告文生成のデータセット (Mita et al., 2024)。CC BY-NC-SA 4.0（非商用に限る）
# 入力は検索キーワード (kw) と LP（広告のリンク先のページ）の説明文 (lp_meta_description)。
# テストデータは 1 件に 4 本の参照の見出しがある（title_org は実際の広告、title_ne1〜3 は全角 15 文字以内で人が書き足したもの）
def camera(split):
    path = hf_hub_download("cyberagent/camera", f"without-lp-images/{split}-00000-of-00001.parquet", repo_type="dataset")
    return pd.read_parquet(path).drop(columns="parsed_full_text_annotation")

test = camera("test").sample(120, random_state=0).reset_index(drop=True)      # 時間の都合で 872 件から 120 件
# few-shot の例は架空のものを自分で書く（CAMERA の学習・開発データには、キーワードと LP の内容が合わない組も混じるため）
shots = [("家計簿 アプリ 無料", "レシートを撮るだけで自動で記帳できる家計簿アプリ「マネノート」。基本機能は無料。銀行口座やカードと連携でき、グラフで支出を確認できる。",
          "レシート撮影で家計簿が自動に"),
         ("渋谷 ヨガ 体験", "渋谷駅から徒歩 3 分のヨガスタジオ「アサナ渋谷」。初心者向けのクラスが中心で、体験レッスンは 1,000 円。マットやウェアは無料で借りられる。",
          "渋谷駅3分のヨガ 体験1000円")]
print([(t, width(t)) for *_, t in shots])

# 貪欲法で 1 本と、サンプリングで 8 本ずつ。上限を超えた候補は短くさせる（Colab の T4 で 10 分程度）
prompts = [prompt(k, d, shots) for k, d in zip(test["kw"], test["lp_meta_description"])]
greedy = [c[0] for c in generate(prompts)]
torch.manual_seed(0)
samples = generate(prompts, n=8)
flat = shorten([c for cs in samples for c in cs])                  # 全候補をまとめて短くさせる（バッチにするため）
shortened = [flat[j * 8:(j + 1) * 8] for j in range(len(samples))]
def pick(cands_list):
    checked = [check(c, k, d) for c, k, d in zip(cands_list, test["kw"], test["lp_meta_description"])]
    # 合格がなければ、幅OK → KW の順で最上位のもの（実際には人が書くか、生成し直す）
    return checked, [(select(t, k=1) or [t.sort_values(["幅OK", "KW"], ascending=False)["見出し"].iloc[0]])[0] for t in checked]
checked0, picked0 = pick(samples)
checked, picked = pick(shortened)
print(f"GPU メモリ最大 {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
for i in range(4):
    print(f"KW: {test['kw'][i]} / 実際の広告: {test['title_org'][i]} / 貪欲: {greedy[i]} / 選択: {picked[i]}")
```

```python
# 8 本の候補のチェック結果の集計: 幅の超過、重複、要確認の割合
for label, ch in [("短くする前", checked0), ("短くした後", checked)]:
    a = pd.concat(ch, ignore_index=True)
    print(f"{label}: 幅の超過 {1 - a['幅OK'].mean():.1%}  要確認 {a['要確認'].mean():.1%}  1 本も合格しなかった入力 {np.mean([not select(t, k=1) for t in ch]):.1%}")
allc = pd.concat(checked, ignore_index=True)      # 短くした後の全候補
distinct = np.mean([len(set(map(norm, c))) / len(c) for c in samples])
near_dup = np.mean([np.mean([similar(a, b) >= 0.5 for i, a in enumerate(c) for b in c[i + 1:]]) for c in samples])
print(f"短くする前の {len(allc)} 本: 完全に同じ候補を除くと残る割合 {distinct:.1%}  "
      f"よく似た組（2-gram の類似度 0.5 以上） の割合 {near_dup:.1%}")
print(f"短くした後: 説明にない数値 {allc['説明にない数値'].map(bool).mean():.1%}  誇大表現 {allc['誇大表現'].map(bool).mean():.1%}")
print("短くした例:", [(a, b) for a, b in zip(samples[0], shortened[0]) if a != b][:3])
print("説明にない数値を含む候補の例:", allc.loc[allc["説明にない数値"].map(bool), "見出し"].head(5).tolist())
print("誇大表現を含む候補の例:", allc.loc[allc["誇大表現"].map(bool), "見出し"].head(5).tolist())
```

```python
# 参照との自動評価: 人が書いた title_ne1〜3 を参照にし、実際の広告 (title_org) も同じ参照で採点して人の目安にする
from fugashi import Tagger
from rouge_score import rouge_scorer
from sacrebleu.metrics import CHRF

tagger = Tagger()
class Tok:
    def tokenize(self, text):
        return [w.surface for w in tagger(text)]
rouge = rouge_scorer.RougeScorer(["rouge1"], tokenizer=Tok())
chrf = CHRF()
refs = test[["title_ne1", "title_ne2", "title_ne3"]].values.tolist()

def scores(hyps):
    return pd.DataFrame({
        "ROUGE-1": [rouge.score_multi(r, h)["rouge1"].fmeasure for r, h in zip(refs, hyps)],      # 参照ごとの F の最大
        "chrF": [chrf.sentence_score(h, r).score / 100 for r, h in zip(refs, hyps)],
        "幅OK": [0 < width(h) <= 30 for h in hyps],
        "KW": [kw_coverage(h, k) for h, k in zip(hyps, test["kw"])],
        "要確認": [bool(unsupported_numbers(h, d) or hype_words(h, d)) for h, d in zip(hyps, test["lp_meta_description"])]})

systems = {"貪欲法 1 本": greedy, "サンプリング 1 本目": [c[0] for c in samples], "8 本からチェックして選ぶ": picked0,
           "8 本を短くしてから選ぶ": picked, "実際の広告 (title_org)": test["title_org"].tolist()}
results = {s: scores(h) for s, h in systems.items()}
print(pd.DataFrame({s: r.mean() for s, r in results.items()}).T.round(3).to_string())

rng = np.random.default_rng(0)
def diff_ci(a, b, col, n_boot=2000):
    """同じ入力で比べる対応のあるブートストラップで、平均の差の 95% 信頼区間"""
    d = (results[a][col] - results[b][col].astype(float)).to_numpy(dtype=float)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    print(f"{a} − {b} ({col}): {d.mean():+.3f} [{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]")

for col in ["ROUGE-1", "chrF", "KW"]:
    diff_ci("8 本を短くしてから選ぶ", "貪欲法 1 本", col)
diff_ci("8 本を短くしてから選ぶ", "実際の広告 (title_org)", "ROUGE-1")
```

- 見出しの文字数の上限は、Google 広告のヘルプでは半角 30 文字で、全角 1 文字を半角 2 文字と数える（全角だけなら 15 文字）。ここでは Unicode の East Asian Width が F（全角）か W（広い）の文字を 2 と数えた。「※」「…」のような幅が文脈で変わる文字 (A) を媒体がどう数えるかは確かめていないので、入稿の前に媒体の画面で確かめる。媒体や広告の種類ごとに上限が違うので、`limit` と `width` をそれに合わせる。
- このモデル (3B) では、「全角 15 文字以内」と指示しても文字数はほとんど守られなかった。架空のサービスの例では 16 本すべてが上限を超え（幅 54〜72）、今の長さを伝えて 3 回短くさせた後も 16 本すべてが超えたままで（幅 38〜94）、選べる見出しは 1 本も残らなかった。CAMERA の 120 件でも、サンプリングした候補の 77.8%、貪欲法の見出しの 71.7% が超えた。最大 3 回短くさせても、上限に収まらない候補が 54.2% 残った。それでも候補を 8 本作っておけば、合格が 1 本もない入力は 38.3% から 10.8% に減り、選んだ見出しの 90.0% が上限に収まった（実際の広告は 94.2%）。文字数は生成のあとに必ずプログラムで数え、超えたものは捨てるか人が直す。上限で切り詰めると、文の途中で切れてしまう。
- 候補は、完全に同じものを除いても 94.4% 残ったが、組の 24.9% は文字 2-gram の類似度が 0.5 以上で、言い回しが少し違うだけのものが多い。`select` のように、すでに選んだ見出しと似すぎるものを飛ばすと、レスポンシブ検索広告のように複数の見出しを入稿するとき、訴求の違うものをそろえやすい。合格した候補の中では、キーワードの語の割合、ほかの候補との類似度の平均（多くの候補と共通する無難な内容ほど高い）の順で並べた。クリック率のような効果は、配信して確かめるしかない。
- 説明にない数値や「No.1」「最安」のような表現は、根拠がなければ景品表示法の優良誤認・有利誤認にあたるおそれがあり、広告主の信用も損なう。「説明にない数値を使わない」と指示しても、短くした後の候補の 1.9% が説明にない数値で、0.9% が誇大になりやすい表現で引っかかった。本当に説明と違う例には、指示の「15文字以内」を「15文字版:」のように書き写した候補があった。一方で、ここでの判定は「説明の文字列に出てこない」という印にすぎず、説明の「30,000円」を「3万」、英語の説明の「213,000 courses and 57 million students」を「21万コース、5,700万人」と書いた候補のような表記の違いも引っかかる。誇大表現の例は、説明に根拠のないものだった。「人気No.1公開！」は説明の「人気おすすめランキングを発表」、「安さNo.1」は「2022年最新の自動車保険のランキングを発表」、「当サービスNo.1」は「日本最大級の現役エンジニア講師陣」、「最大半額」は「お得にお求め頂けます」から作られていて、どの説明にも No.1 や半額とは書かれていない。逆に説明にある「日本初」は通る（説明が正しいかは確かめない）。実際の広告 (title_org) でも 7.5% が引っかかった。LP の説明文 (meta description) はページの一部なので、人が書いた見出しには、ページのほかの部分にある数値も入る。引っかかったものは、広告主の資料と照らして人が確かめる。
- 参照との自動評価では、方法の違いがほとんど見えなかった。人が書いた 3 本の参照に対する ROUGE-1（参照ごとの F の最大）は、どの方法も 0.18〜0.23 で、短くしてから選んだ見出しと貪欲法の差は −0.015 [−0.036, +0.005]（対応のあるブートストラップの 95% 信頼区間。評価指標と統計的検定の章の「ブートストラップ法で評価値の信頼区間を求める」を参照）だった。chrF は −0.015 [−0.028, −0.004] とわずかに下がった。実際の広告 (0.184) との差も +0.027 [−0.007, +0.063] で、人が書いた見出しも LLM と同じくらい参照と重ならない。広告文は同じ商品でも訴求の仕方がいくつもあるので、参照との重なりは良し悪しの目安にしかならない。CAMERA の論文 (Mita et al., 2024) も、BLEU-4、ROUGE-1、BERTScore のほかに、キーワードを含む割合と文字数の規定を守る割合を指標にし、人手評価との比較では、魅力 (attractiveness) の順位を既存の自動評価指標で再現するのは難しかったと報告している。記事の本文から見出しを生成して実際の見出しと比べる例は、要約と平易化の章の「記事の見出しを生成して実際の見出しと比べる」にある。
- キーワードの語を含む割合は、LLM の見出し (0.74〜0.85) のほうが実際の広告 (0.32) よりずっと高く、実際の広告はキーワードの語をそのまま含まないことが多い。ただし、CAMERA のキーワード (kw) は検索語なので、「は な さくせい めい ほけん」のように分かち書きが崩れたものや、LP や参照と内容が合わないもの（「東京 銀座 バイト」に対して実際の広告が池袋の求人）も混じるので、実際の広告の低さには、キーワードと広告が合わない組の影響も含まれる。件数も 120 件なので、細かな差は読み取らない。
- データは CAMERA（CyberAgent、CC BY-NC-SA 4.0）。非商用に限られ、改変したものも同じライセンスで公開する必要がある。商用の広告文生成のモデルの学習や評価には使えない。ここでは LP の画像を含まない without-lp-images のテストデータ（872 件）の parquet だけを読み込んでいる。モデルは sarashina2.2（SB Intuitions、MIT ライセンス）で、Colab の T4 (float16) で GPU メモリを最大 10.8 GB 使った。トークナイザーの修正については、この章の「オープンな LLM とチャットする（チャットテンプレート）」の注意書きを参照。
