<h1 align="center"><img width=150 src="https://github.com/s-nagaev/chibi/raw/main/docs/logo.png" alt="Chibi ロゴ"></h1>

<p align="center">
  <strong>あなたのデジタルコンパニオン。ツールではなく、パートナー。</strong><br/>
  <span>複数のAIプロバイダー、ツール、サブエージェントをオーケストレーションし、実務を遂行する、セルフホスト可能な非同期Telegramボットです。</span>
</p>

<p align="center">
  <a href="https://github.com/s-nagaev/chibi/actions/workflows/build.yml"><img src="https://github.com/s-nagaev/chibi/actions/workflows/build.yml/badge.svg" alt="Build"></a>
  <a href="https://www.codefactor.io/repository/github/s-nagaev/chibi"><img src="https://www.codefactor.io/repository/github/s-nagaev/chibi/badge" alt="CodeFactor"></a>
  <a href="https://hub.docker.com/r/pysergio/chibi"><img src="https://img.shields.io/docker/pulls/pysergio/chibi" alt="Docker Pulls"></a>
  <a href="https://pypi.org/project/chibi-bot/"><img src="https://static.pepy.tech/personalized-badge/chibi-bot?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=BLUE&left_text=pip+installs" alt="PyPI ダウンロード"></a>  
  <a href="https://hub.docker.com/r/pysergio/chibi/tags"><img src="https://img.shields.io/badge/arch-arm64%20%7C%20amd64-informational" alt="アーキテクチャ"></a>
  <a href="https://github.com/s-nagaev/chibi/blob/main/LICENSE"><img src="https://img.shields.io/github/license/s-nagaev/chibi" alt="ライセンス"></a>
  <a href="https://chibi.bot"><img src="https://img.shields.io/badge/docs-chibi.bot-blue" alt="ドキュメント"></a>
</p>

<p align="center">
  <strong>🌍 Read this in other languages:</strong><br/>
  <a href="../README.md">English</a> •
  <a href="README.es.md">Español</a> •
  <a href="README.pt-BR.md">Português (Brasil)</a> •
  <a href="README.uk.md">Українська</a> •
  <a href="README.id.md">Bahasa Indonesia</a> •
  <a href="README.tr.md">Türkçe</a> •
  <a href="README.ru.md">Русский</a> •
  <strong>日本語</strong> •
  <a href="README.zh-TW.md">繁體中文</a> •
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

Chibi は、「AIツール」だけでは足りないと気づいた瞬間のために作られています。必要なのは、モデルを連携させ、バックグラウンドで作業を進め、あなたのシステムと統合できる **パートナー** です。プロンプトの調整に追われる必要はありません。

**Chibi** は、複数のAIプロバイダーとツールをオーケストレーションし、成果（コード変更、調査結果の集約、メディア生成、運用タスクなど）を届ける、非同期・セルフホスト可能な **Telegramベースのデジタルコンパニオン** です。

---

## Chibi を選ぶ理由

- **インターフェースは1つ（Telegram）。** モバイル/デスクトップ/ウェブで、いつでもどこでも。
- **プロバイダー非依存。** タスクごとに最適なモデルを選べます（ベンダーロックインなし）。
- **自律的な実行。** サブエージェントが並列に動作し、長いタスクは非同期で進行します。
- **ツール連携。** ファイルシステム + ターミナル + MCP連携（GitHub、ブラウザ、DB など）。
- **セルフホスト。** データもキーもルールも、あなたの管理下に。

---

## 対応AIプロバイダー（およびエンドポイント）

Chibi は、単一の会話の中で複数プロバイダーを扱えます。キーは1つでも複数でも構いません。タスクに応じてルーティングできます。

### LLMプロバイダー

ファーストパーティのモデルプロバイダー：

- **Alibaba Cloud**（Qwen）
- **Anthropic**（Claude）
- **DeepSeek**
- **Google**（Gemini）
- **MiniMax**
- **Mistral AI**
- **Moonshot AI**（Kimi）
- **OpenAI**（GPT 系）
- **StepFun**（Step 系）
- **Xiaomi**（MiMoモデル）
- **xAI**（Grok）
- **ZhipuAI**（GLMモデル）

モデルリセラー・推論アグリゲーター：

- **Baseten**
- **Cheaper Inference**
- **Cloudflare Workers AI**
- **DeepInfra**
- **Entrim**
- **Featherless**
- **Fireworks AI**
- **GreenPT**
- **Lyceum**
- **Melious**
- **Nebius**
- **Novita AI**
- **OpenRouter**
- **Parasail**
- **SambaNova**
- **SiliconFlow**
- **Together AI**

### OpenAI互換エンドポイント（セルフホスト / ローカル）

- **Ollama**
- **vLLM**
- **LM Studio**
- **任意の** OpenAI互換API

組み込みの `CustomOpenAI` インスタンスに加え、環境変数で名前付きインスタンスを追加定義できます。各 `OPENAICOMPATIBLE_<NAME>_API_KEY` は `<NAME>` という名前のプロバイダーを登録し、チャット、音声認識、音声合成を提供します（エンドポイントは `OPENAICOMPATIBLE_<NAME>_URL`）。`ANTHROPICCOMPATIBLE_<NAME>_API_KEY` も同じ方式でチャットプロバイダーを登録します（エンドポイントは `ANTHROPICCOMPATIBLE_<NAME>_URL`）。インスタンス数に上限はありません。

### マルチモーダルプロバイダー（任意）

- **画像:** Google（Nano Banana）、OpenAI（GPT Image）、Alibaba（Qwen Image, Wan）、xAI（Grok Imagine）、ZhipuAI（GLM Image, CogView）、MiniMax（Image-01）、および画像生成モデルへのアクセスを提供するあらゆるリセラー／アグリゲーター
- **動画:** Alibaba（Wan）、ZhipuAI（CogVideoX）、MiniMax（Hailuo）。ユーザーごとの月間上限は環境変数 `VIDEO_GENERATIONS_LIMIT` で設定できます
- **音楽:** Suno、ElevenLabs Music
- **音声（TTS/STT）:** ElevenLabs、OpenAI（GPT-4o Transcribe / TTS）、Gemini（Transcribe）、Together AI（Whisper, Kokoro）、Xiaomi（MiMo TTS）、StepFun（Step-Audio）、カスタムOpenAI互換エンドポイント（セルフホスト）

> 利用可能なモデルは、設定したプロバイダーキーと有効化した機能により異なります。

---

## 🚀 クイックスタート (pip)

pip 経由で Chibi をインストールし、コマンドラインアプリケーションとして実行します：

```bash
# パッケージのインストール
pip install chibi-bot

# エージェントの設定（API キーの追加、設定の更新など）
chibi config

# ボットの起動
chibi start
```

ボットはバックグラウンドサービスとして実行されます。CLI コマンドを使用して管理します。

### CLIコマンド

| コマンド | 説明 |
|---------|-------------|
| `chibi start` | ボットをバックグラウンドサービスとして起動 |
| `chibi stop` | 実行中のボットを停止 |
| `chibi restart` | ボットを再起動 |
| `chibi config` | 設定の生成または編集 |
| `chibi logs` | ボットのログを表示 |

---

## ローカルクライアントフロントエンド

Chibi は、バージョン管理されたローカル JSONL プロトコルを介してローカルクライアントにサービスを提供できます：

```bash
chibi stdio --tui
chibi stdio --vscode
chibi stdio --pycharm
chibi stdio --neovim
```

このコマンドはクライアントフロントエンドから起動されることを想定しており、対話的に使用するものではありません。Chibi は `v1` プロトコルを所有し、同じバージョンをネゴシエートする互換クライアントをサポートします。stdio プロセスはプロトコルフレームのみを stdout に書き出し、診断情報は stderr に書き出します。既存の Chibi のコマンド、ツール、権限、モデレーションの挙動が引き続き基準となり、クライアントが独自のツールポリシー層

クライアントは `models` リクエストで選択可能なモデルを列挙でき、`request` フレームの省略可能な `model` フィールドでリクエストごとにモデルを固定できます。モデル選択はプロンプト実行前にスレッドへ適用され、回答はターンの実行中にストリーミングされます。を追加することはありません。

`media` ケーパビリティを宣言するクライアントは、組み込みツールが生成したメディアを `attachment` フレームとして受け取ります。生成された画像は保存されたファイルのパスをツール結果（`images`）に保持するため、エージェントは同じスレッド内で `analyze_image` を使って確認したり、`generate_image` に参照として渡し直したりできます。ファイルシステムアクセスが無効な場合でも動作します。

---

## 🚀 クイックスタート（Docker）

`docker-compose.yml` を作成します:

```yaml
version: '3.8'

services:
  chibi:
    image: pysergio/chibi:latest
    restart: unless-stopped
    environment:
      TELEGRAM_BOT_TOKEN: ${TELEGRAM_BOT_TOKEN}  # 必須
      OPENAI_API_KEY: ${OPENAI_API_KEY}          # または他のプロバイダー
      # 必要に応じてAPIキーを追加
    volumes:
      - chibi_data:/app/data

volumes:
  chibi_data: {}
```

1) [@BotFather](https://t.me/BotFather) からボットトークンを取得します

2) `.env` にシークレットを設定します

3) 実行:

```bash
docker-compose up -d
```

次はこちら:
- **インストールガイド:** https://chibi.bot/installation
- **設定リファレンス:** https://chibi.bot/configuration

---

## 🔑 APIキーの取得

各プロバイダーには独自のAPIキーが必要です。直接リンクは以下の通りです：

**ファーストパーティのモデルプロバイダー：**
- **Alibaba** (Qwen, Wan): [modelstudio.console.alibabacloud.com](https://modelstudio.console.alibabacloud.com?tab=playground#/api-key)
- **Anthropic** (Claude): [console.anthropic.com](https://console.anthropic.com/)
- **DeepSeek**: [platform.deepseek.com](https://platform.deepseek.com/)
- **Google** (Gemini, Nano Banana, Voice): [aistudio.google.com/apikey](https://aistudio.google.com/app/apikey)
- **MiniMax** (Voice, MiniMax-M2.x): [minimax.io](https://www.minimax.io)
- **Mistral AI**: [console.mistral.ai](https://console.mistral.ai/)
- **Moonshot** (Kimi): [platform.moonshot.cn](https://platform.moonshot.cn/)
- **OpenAI** (GPT, DALL·E): [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- **StepFun** (Step): [platform.stepfun.ai/interface-key](https://platform.stepfun.ai/interface-key)
- **xAI** (Grok): [console.x.ai](https://console.x.ai/)
- **ZhipuAI** (GLM, CogView): [z.ai/manage-apikey/apikey-list](https://z.ai/manage-apikey/apikey-list)

**モデルリセラー・推論アグリゲーター：**
- **Baseten**: [baseten.co](https://baseten.co/)
- **Cheaper Inference**: [cheaperinference.com](https://cheaperinference.com/)
- **Cloudflare Workers AI**: [dash.cloudflare.com/profile/api-tokens](https://dash.cloudflare.com/profile/api-tokens)
- **DeepInfra**: [deepinfra.com](https://deepinfra.com/)
- **Entrim**: [entrim.ai](https://entrim.ai/)
- **Featherless**: [featherless.ai](https://featherless.ai/)
- **Fireworks AI**: [fireworks.ai](https://fireworks.ai/)
- **GreenPT**: [greenpt.com](https://greenpt.com/)
- **Lyceum**: [lyceum.technology](https://lyceum.technology/)
- **Melious**: [melious.ai](https://melious.ai/)
- **Nebius**: [nebius.com](https://nebius.com/)
- **Novita AI**: [novita.ai](https://novita.ai/)
- **OpenRouter**: [openrouter.ai/settings/keys](https://openrouter.ai/settings/keys)
- **Parasail**: [parasail.io](https://parasail.io/)
- **SambaNova**: [sambanova.ai](https://sambanova.ai/)
- **SiliconFlow**: [siliconflow.com](https://siliconflow.com/)
- **Together AI**: [together.ai](https://together.ai/)

**クリエイティブツール：**
- **ElevenLabs** (Voice): [elevenlabs.io](https://elevenlabs.io/)
- **Suno** (Music, unofficial): [sunoapi.org](https://sunoapi.org/)

> 📖 **セットアップ手順を含む完全ガイド：** [chibi.bot/guides/get-api-keys](https://chibi.bot/guides/get-api-keys)

---

## 最初の5分で試せること

デプロイ後、Telegram に以下を貼り付けて試してください。

1) **計画 + 実行**
> 目標を明確にするために質問を3つしてください。その後、計画を提案し、ステップ1を実行してください。

2) **並列作業（サブエージェント）**
> サブエージェントを3つ起動してください。1つは選択肢の調査、1つは推奨案のドラフト、1つはリスクの列挙を担当。最終的に1つの意思決定としてまとめてください。

3) **エージェントモード（ツール）**
> プロジェクトファイルを確認し、このリポジトリが何をするものか要約してください。その後、改善案を5つ提案し、チェックリストを作成してください。

4) **バックグラウンドタスク**
> バックグラウンドタスクを開始してください: X に関する情報源を集め、30分後に要約を提出。進捗も随時共有してください。

---

## Chibi の違い

### 🎭 マルチプロバイダー・オーケストレーション
Chibi は、スレッドの途中でプロバイダーを切り替えてもコンテキストを維持できます。あるいは、ステップごとに最適なモデルを選択し、**コスト**・**性能**・**速度** のバランスを取れます。

### 🤖 自律エージェント機能
- **再帰的な委任:** サブエージェントを起動し、そのサブエージェントがさらにサブエージェントを起動できます
- **バックグラウンド処理:** 長時間タスクを非同期で実行します
- **ファイルシステムアクセス:** ファイルの読み書き/検索/整理
- **ターミナル実行:** LLM によるセキュリティモデレーション付きでコマンドを実行
- **永続メモリ:** 会話履歴は再起動後も保持され、コンテキスト管理/要約に対応
- **スキル:** 組み込みスキルはパッケージに同梱されており、インストール後すぐに使えます。カスタムスキルは `skills_dir` に `.md` ファイルを置くだけで追加できます（同名ファイルは組み込みを上書きします）。エージェントは必要に応じてシステムプロンプトに読み込めます（`load_skill`）

### 🔌 MCP（Model Context Protocol）による拡張
Chibi を外部ツールやサービスに接続できます（または自作も可能です）。

- GitHub（PR、Issue、コードレビュー）
- ブラウザ自動化
- Docker / クラウドサービス
- データベース
- クリエイティブツール（Blender、Figma）

MCP 経由で公開できるツールであれば、Chibi は使い方を学習して活用できます。

### 🎨 リッチなコンテンツ生成
- **画像:** Nano Banana、Qwen、Wan、GPT Image、Grok Imagine、GLM Image
- **動画:** Wan（Alibaba）、CogVideoX（ZhipuAI）、Hailuo（MiniMax）
- **音楽:** Suno（カスタムモード: スタイル/歌詞/ボーカル指定を含む）
- **音声:** 文字起こし + テキスト読み上げ（ElevenLabs、OpenAI）

---

## ユースケース

**開発者**
```
あなた: 「テストを実行して、壊れているところを直しておいて。フロントエンドは私がやる。」
Chibi: *サブエージェントを起動し、テストを実行、失敗を分析し、修正案を提示*
```

**研究者**
```
あなた: 「量子コンピューティングの最新動向を調べて。明日までに要約が必要。」
Chibi: *複数の調査エージェントを起動し、情報源を集約してレポートを作成*
```

**クリエイター**
```
あなた: 「サイバーパンクな都市景観を生成して、それに合うシンセウェーブ曲も作って。」
Chibi: *画像を生成し、音楽を作成し、両方を提供*
```

**チーム**
```
あなた: 「このPRをレビューして、ドキュメントもそれに合わせて更新して。」
Chibi: *変更を分析し、改善提案を行い、MCP 経由でドキュメントを更新*
```

---

## プライバシー、制御、安全性

- **セルフホスト:** データはあなたのインフラ内に留まります
- **パブリックモード (Public Mode):** ユーザーが自分のAPIキーを持ち込めます（共有のマスターキーは不要）
- **アクセス制御:** ユーザー/グループ/モデルのホワイトリスト
- **ストレージの選択肢:** ローカルボリューム、Redis
- **ツールの安全性:** エージェントツールは設定可能です。ターミナル実行はモデレートされ、制限できます

---

### `MAX_HISTORY_TOKENS` — コンテキスト要約のしきい値（デフォルト値の破壊的変更）

`MAX_HISTORY_TOKENS` は、コンテキストを扱いやすい規模に保つために Chibi が会話を自動要約するしきい値です。**セマンティクスが変更されました**：会話の `content` + `role` のみを計測していた従来のヒューリスティックに代わり、**プロバイダーが報告する実際のプロンプトトークン数**（送信リクエスト全体：システムプロンプト + 有効化されたスキル + ツールスキーマ + ツール呼び出しの引数 + メッセージごとの構造的オーバーヘッド + 会話内容）と比較するようになりました。同一の会話において、実際の数値は従来の推定値より**約 4.8 倍大きく**なります（計測された内訳は `fix_context_size/context_size_accounting_analysis.md` を参照してください）。

- **デフォルト値の引き上げ:** `100000` → `200000`。しきい値は、一般的にサポートされる最大のコンテキストウィンドウ（200k トークン、例：Anthropic の Claude 系モデル）に合わせられました。要約は 200k ウィンドウのまさに末端で起動するため、大きなウィンドウを持つモデルは、最小ウィンドウ向けに調整されたしきい値によって約 50% に制限される代わりに、全容量を使用できます。これは意図的なトレードオフです：128k ウィンドウのモデルに対しては、デフォルト値はもはやウィンドウより小さくならず、そうしたモデルはプロアクティブなしきい値ではなく、`REACTIVE_CONTEXT_RECOVERY` の 1 回限りのリアクティブな要約リトライとプロバイダーのフェイルオーバーによって保護されます。小さいウィンドウ（128k 以下）のモデルのみを使用する運用では、明示的に低い値を設定してください。（以前の経緯：元の `64000` は履歴のみの推定値で、キリル文字を約 2 倍過小評価し、ターンごとの固定オーバーヘッド（システムプロンプト 約 3.7k、ツールスキーマ 約 6.8k、有効化されたスキル 約 5.9k、`user_info` 約 0.75〜3k）を除外していたため、メトリックがプロバイダー報告の実際のプロンプトサイズになった際にまず `100000` へ基準変更されました。）
- **移行:** `.env` で `MAX_HISTORY_TOKENS` を明示的に設定していた場合は、**約 200k のスケール**に合わせて再調整してください（例: `100000` → `200000`）。ただし、小さいウィンドウのモデルを意図的にターゲットにしている運用では、最小モデルのコンテキストウィンドウに収まる値を維持してください。設定したことがない場合は、新しいデフォルト値が自動的に適用されます。
- コールドスタート時のフォールバック（プロセス再起動後の最初のターンで、プロバイダーのデータがまだキャッシュされていない場合）は引き続き従来のヒューリスティックを使用するため、要約機能は動作し続けます。

### `REACTIVE_CONTEXT_RECOVERY` — コンテキストオーバーフロー後のワンショットリトライ

`REACTIVE_CONTEXT_RECOVERY`（デフォルト: `true`）は、先回りして動作する `MAX_HISTORY_TOKENS` のしきい値を補完する、リアクティブなセーフティネットです。プロバイダーが型付きの `context_length_exceeded` エラーでリクエストを拒否すると、Chibi は会話履歴を自動的に要約し、そのターンを**ちょうど 1 回だけ**リトライします。リトライが成功した場合、ユーザーは通常の回答を受け取ります（コンテキストが圧縮された旨の短い注記付き）。リトライが再びオーバーフローするか、何らかの理由で復旧に失敗した場合、そのターンは既存の謝罪パスにフォールバックします。要約 + リトライのループが元のターンごとに 2 回以上実行されることはありません。リアクティブな復旧を無効にして従来の挙動（ログ + 謝罪、リトライなし）を維持するには、`false` を設定してください。

### `CONTEXT_FORCED_COMPACTION_ENABLED` — 回答後の自動コンパクション

`CONTEXT_FORCED_COMPACTION_ENABLED`（デフォルト: `true`）は、回答後の強制コンパクションチェックを有効にします。配信された回答ごとに、スレッドのコンテキストがバックグラウンドで再測定され、コンテキストガードによって**次の**リクエストがトリミングされる地点（モデルのコンテキストウィンドウからサマライザー出力の予約分を引いた大きさ。ウィンドウを解決できない場合は `MAX_HISTORY_TOKENS`）に達すると、会話は無条件にコンパクト化されます。保存された履歴はシードに置き換えられ、その要約メッセージは `[SYSTEM] Context was forcibly compacted` マーカーで始まり、詳細な要約、「現在進行中の作業」セクション、「バックグラウンドタスク」セクションが続きます。このチェックは fire-and-forget であり、配信された回答を遅延させたり、壊したり、変更したりすることは決してなく、サブエージェントのスレッドでは決して実行されません。失敗した後、スレッドは配信された 3 ターンまたは 30 分のいずれか早い方までバックオフします。`false` に設定すると自動チェックを無効化できます。エージェント自身のコンパクションツール（`summarize_history`、`clear_tool_call_history`）、トリムガード、および `REACTIVE_CONTEXT_RECOVERY` はそのまま残ります。すべてのコンパクションレイヤーのライフサイクルの全体は [docs/context-compaction.md](docs/context-compaction.md) に記載されています。

### 作業ディレクトリはスレッド単位（`WORKING_DIR`）

エージェントの作業ディレクトリ（ターミナルコマンドに使用され、現在の CWD としてモデルに報告される）は**スレッド単位**であり、選択された LLM モデルがスレッドごとに紐づけられるのと同様の仕組みです。

- **デフォルト:** `WORKING_DIR` 設定（デフォルト `~/chibi`）に由来し、旧来のユーザーレベルの値を経由します。新規デプロイでは設定を直接継承します。
- **スレッドごとの上書き:** 任意のスレッド/会話は、エージェントの `set_working_dir` ツールを使って作業ディレクトリを**個別に**上書きできます（LLM 主導のみ — スラッシュコマンドはありません。`FILESYSTEM_ACCESS` が有効な場合に利用可能）。これにより、異なるスレッドの 2 つのエージェントが互いに干渉することなく、同時に別々のプロジェクトで作業できます。
- **解決順序:** スレッドの上書き → 旧来のユーザーレベルのディレクトリ → `WORKING_DIR` 設定。
- **パスの正規化:** 設定した値は保存時に絶対パスへ展開されます（`~/x` は `/abs/x` になります）。変更されていないデフォルト値は元の形式を保ちます。
- スレッド内で起動された**サブエージェント**は、そのスレッドの作業ディレクトリを共有します。同一の有効パスがシステムプロンプトとツール呼び出しに注入されます。
- 上書きは**スレッドのクローン後も維持されます**：`/new_thread_with_current_context` は、メッセージとモデルの設定とともに作業ディレクトリも引き継ぎます。

---

## ドキュメント

- **まずはこちら:** https://chibi.bot
- Introduction & philosophy: https://chibi.bot/introduction
- Installation: https://chibi.bot/installation
- Configuration: https://chibi.bot/configuration
- Agent mode: https://chibi.bot/agent-mode
- MCP guide: https://chibi.bot/guides/mcp
- Support / troubleshooting: https://chibi.bot/support

---

## システム要件

- **最小:** Raspberry Pi 4 / AWS EC2 t4g.nano（2 vCPU、512MB RAM）
- **アーキテクチャ:** `linux/amd64`、`linux/arm64`
- **依存関係:** Docker（および任意で Docker Compose）

---

## コントリビュート

- Issues: https://github.com/s-nagaev/chibi/issues
- PRs: https://github.com/s-nagaev/chibi/pulls
- Discussions: https://github.com/s-nagaev/chibi/discussions

投稿前に [CONTRIBUTING.md](CONTRIBUTING.md) をお読みください。

---

## ライセンス

MIT — 詳細は [LICENSE](LICENSE) を参照してください。

---

<p align="center">
  <strong>デジタルコンパニオンに会う準備はできましたか？</strong><br/>
  <a href="https://chibi.bot/start"><strong>はじめる →</strong></a>
</p>
