<h1 align="center"><img width=150 src="https://github.com/s-nagaev/chibi/raw/main/docs/logo.png" alt="Logo Chibi"></h1>

<p align="center">
  <strong>Teman digital Anda. Bukan alat. Mitra.</strong><br/>
  <span>Bot Telegram self-hosted dan asinkron yang mengorkestrasi banyak penyedia AI, tools, dan sub-agent untuk menyelesaikan pekerjaan nyata.</span>
</p>

<p align="center">
  <a href="https://github.com/s-nagaev/chibi/actions/workflows/build.yml"><img src="https://github.com/s-nagaev/chibi/actions/workflows/build.yml/badge.svg" alt="Build"></a>
  <a href="https://www.codefactor.io/repository/github/s-nagaev/chibi"><img src="https://www.codefactor.io/repository/github/s-nagaev/chibi/badge" alt="CodeFactor"></a>
  <a href="https://hub.docker.com/r/pysergio/chibi"><img src="https://img.shields.io/docker/pulls/pysergio/chibi" alt="Docker Pulls"></a>
  <a href="https://pypi.org/project/chibi-bot/"><img src="https://static.pepy.tech/personalized-badge/chibi-bot?period=total&units=INTERNATIONAL_SYSTEM&left_color=GRAY&right_color=BLUE&left_text=pip+installs" alt="Unduhan PyPI"></a>  
  <a href="https://hub.docker.com/r/pysergio/chibi/tags"><img src="https://img.shields.io/badge/arch-arm64%20%7C%20amd64-informational" alt="Arsitektur"></a>
  <a href="https://github.com/s-nagaev/chibi/blob/main/LICENSE"><img src="https://img.shields.io/github/license/s-nagaev/chibi" alt="Lisensi"></a>
  <a href="https://chibi.bot"><img src="https://img.shields.io/badge/docs-chibi.bot-blue" alt="Dokumentasi"></a>
</p>

<p align="center">
  <strong>🌍 Read this in other languages:</strong><br/>
  <a href="../README.md">English</a> •
  <a href="README.es.md">Español</a> •
  <a href="README.pt-BR.md">Português (Brasil)</a> •
  <a href="README.uk.md">Українська</a> •
  <strong>Bahasa Indonesia</strong> •
  <a href="README.tr.md">Türkçe</a> •
  <a href="README.ru.md">Русский</a> •
  <a href="README.ja.md">日本語</a> •
  <a href="README.zh-TW.md">繁體中文</a> •
  <a href="README.zh-CN.md">简体中文</a>
</p>

---

Chibi dibuat untuk momen ketika Anda sadar bahwa Anda butuh lebih dari sekadar “alat AI”. Anda butuh **mitra** yang bisa mengoordinasikan model, menjalankan pekerjaan di background, dan terintegrasi dengan sistem Anda—tanpa Anda harus terus mengawasi prompt.

**Chibi** adalah **teman digital berbasis Telegram** yang asinkron dan self-hosted, yang mengorkestrasi banyak penyedia AI dan tools untuk menghasilkan outcome: perubahan kode, sintesis riset, pembuatan media, dan tugas operasional.

---

## Mengapa Chibi

- **Satu antarmuka (Telegram).** Mobile/desktop/web, selalu bersama Anda.
- **Agnostik penyedia.** Gunakan model terbaik untuk tiap tugas—tanpa vendor lock-in.
- **Eksekusi otonom.** Sub-agent bekerja paralel; tugas panjang berjalan asinkron.
- **Terhubung ke tools.** Filesystem + terminal + integrasi MCP (GitHub, browser, DB, dll.).
- **Self-hosted.** Data Anda, kunci Anda, aturan Anda.

---

## Penyedia AI yang didukung (dan endpoint)

Chibi mendukung banyak penyedia dalam satu percakapan. Tambahkan satu API key atau banyak—Chibi bisa melakukan routing per tugas.

### Penyedia LLM

**Penyedia model pihak pertama:**
- **Alibaba Cloud** (Qwen)
- **Anthropic** (Claude)
- **DeepSeek**
- **Google** (Gemini)
- **MiniMax**
- **Mistral AI**
- **Moonshot AI**
- **OpenAI** (model GPT)
- **StepFun** (model Step)
- **Xiaomi** (model MiMo)
- **xAI** (Grok)
- **ZhipuAI** (model GLM)

**Penjual kembali model dan agregator inferensi:**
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

### Endpoint kompatibel OpenAI (self-host / lokal)

- **Ollama**
- **vLLM**
- **LM Studio**
- **API kompatibel OpenAI apa pun**

Selain instance bawaan `CustomOpenAI`, Anda dapat mendefinisikan instance bernama tambahan melalui variabel lingkungan. Setiap `OPENAICOMPATIBLE_<NAME>_API_KEY` mendaftarkan penyedia bernama `<NAME>` yang melayani chat, speech-to-text, dan text-to-speech, dengan endpoint dari `OPENAICOMPATIBLE_<NAME>_URL`; `ANTHROPICCOMPATIBLE_<NAME>_API_KEY` mendaftarkan penyedia chat dengan cara yang sama (endpoint melalui `ANTHROPICCOMPATIBLE_<NAME>_URL`). Jumlah instance tidak dibatasi.

### Penyedia multimodal (opsional)

- **Gambar:** Google (Nano Banana), OpenAI (GPT Image), Alibaba (Qwen Image, Wan), xAI (Grok Imagine), ZhipuAI (GLM Image, CogView), MiniMax (Image-01), dan penjual kembali-agregator apa pun yang menyediakan akses ke model pembuatan gambar
- **Video:** Alibaba (Wan), ZhipuAI (CogVideoX), MiniMax (Hailuo); batas bulanan per pengguna dapat dikonfigurasi melalui variabel lingkungan `VIDEO_GENERATIONS_LIMIT`
- **Musik:** Suno, ElevenLabs Music
- **Suara (TTS/STT):** ElevenLabs, OpenAI (GPT-4o Transcribe / TTS), Gemini (Transcribe), Together AI (Whisper, Kokoro), Xiaomi (MiMo TTS), StepFun (Step-Audio), Custom OpenAI-compatible (self-hosted)

> Ketersediaan model yang tepat bergantung pada API key yang Anda konfigurasi dan fitur yang diaktifkan.

---

## 🚀 Quick Start (pip)

Instal Chibi melalui pip dan jalankan sebagai aplikasi baris perintah:

```bash
# Menginstal paket
pip install chibi-bot

# Mengatur agen (tambahkan kunci API, perbarui pengaturan, dll.)
chibi config

# Memulai bot
chibi start
```

Bot akan berjalan sebagai layanan background. Gunakan perintah CLI untuk mengelolanya.

### Perintah CLI

| Perintah        | Deskripsi                                |
|-----------------|------------------------------------------|
| `chibi start`   | Memulai bot sebagai layanan background   |
| `chibi stop`    | Menghentikan bot yang berjalan           |
| `chibi restart` | Memulai ulang bot                        |
| `chibi config`  | Membuat atau menyunting konfigurasi      |
| `chibi logs`    | Menampilkan log bot                      |

---

## Klien lokal

Chibi dapat melayani klien lokal melalui protokol JSONL lokal berversi:

```bash
chibi stdio --tui
chibi stdio --vscode
chibi stdio --pycharm
chibi stdio --neovim
```

Perintah ini ditujukan untuk dijalankan oleh frontend klien, bukan digunakan secara interaktif. Chibi memiliki protokol `v1` dan mendukung klien kompatibel yang menegosiasikan versi sama. Proses stdio hanya menulis frame protokol ke stdout dan diagnostik ke stderr. Perilaku Chibi yang ada untuk perintah, tool, izin, dan moderasi tetap berwenang; klien tidak menambahkan lapisan kebijakan tool

Klien dapat mendaftar model yang dapat dipilih melalui permintaan `models` dan menetapkan model per permintaan dengan field opsional `model` pada frame `request`; pemilihan model diterapkan pada thread sebelum prompt dijalankan, dan jawaban dikirim secara streaming selagi giliran masih berjalan.

Klien yang mendeklarasikan kemampuan `media` menerima media yang dihasilkan oleh tool bawaan sebagai frame `attachment`. Gambar yang dihasilkan menyimpan path file tersimpannya di hasil tool (`images`), sehingga agen dapat memeriksanya dengan `analyze_image` atau meneruskannya kembali ke `generate_image` sebagai referensi di thread yang sama, bahkan saat akses filesystem nonaktif.

---
## 🚀 Quick start (Docker)

Buat `docker-compose.yml`:

```yaml
version: '3.8'

services:
  chibi:
    image: pysergio/chibi:latest
    restart: unless-stopped
    environment:
      TELEGRAM_BOT_TOKEN: ${TELEGRAM_BOT_TOKEN}  # Wajib
      OPENAI_API_KEY: ${OPENAI_API_KEY}          # Atau penyedia lain
      # Tambahkan API key lain sesuai kebutuhan
    volumes:
      - chibi_data:/app/data

volumes:
  chibi_data: {}
```

1) Dapatkan token bot dari [@BotFather](https://t.me/BotFather)

2) Simpan secret ke `.env`

3) Jalankan:

```bash
docker-compose up -d
```

Selanjutnya:
- **Panduan instalasi:** https://chibi.bot/installation
- **Referensi konfigurasi:** https://chibi.bot/configuration

---

## 🔑 Mendapatkan Kunci API

Setiap penyedia memerlukan kunci API sendiri. Berikut adalah tautan langsung:

**Penyedia model pihak pertama:**
- **OpenAI** (GPT, DALL·E): [platform.openai.com/api-keys](https://platform.openai.com/api-keys)
- **StepFun** (Step): [platform.stepfun.ai/interface-key](https://platform.stepfun.ai/interface-key)
- **Anthropic** (Claude): [console.anthropic.com](https://console.anthropic.com/)
- **Google** (Gemini, Nano Banana): [aistudio.google.com/apikey](https://aistudio.google.com/app/apikey)
- **DeepSeek**: [platform.deepseek.com](https://platform.deepseek.com/)
- **xAI** (Grok): [console.x.ai](https://console.x.ai/)
- **Alibaba** (Qwen, Wan): [modelstudio.console.alibabacloud.com](https://modelstudio.console.alibabacloud.com?tab=playground#/api-key)
- **Mistral AI**: [console.mistral.ai](https://console.mistral.ai/)
- **Moonshot** (Kimi): [platform.moonshot.cn](https://platform.moonshot.cn/)
- **MiniMax** (Voice, MiniMax-M2.x): [minimax.io](https://www.minimax.io)
- **ZhipuAI** (GLM, CogView): [z.ai/manage-apikey/apikey-list](https://z.ai/manage-apikey/apikey-list)

**Penjual kembali model dan agregator inferensi:**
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

**Alat Kreatif:**
- **ElevenLabs** (Voice): [elevenlabs.io](https://elevenlabs.io/)
- **Suno** (Music, unofficial): [sunoapi.org](https://sunoapi.org/)

> 📖 **Panduan lengkap dengan instruksi pengaturan:** [chibi.bot/guides/get-api-keys](https://chibi.bot/guides/get-api-keys)

---

## Coba ini dalam 5 menit pertama

Tempelkan ini di Telegram setelah deploy.

1) **Perencanaan + eksekusi**
> Ajukan 3 pertanyaan untuk memperjelas tujuan saya, lalu usulkan rencana dan jalankan langkah 1.

2) **Kerja paralel (sub-agent)**
> Buat 3 sub-agent: satu untuk riset opsi, satu untuk menyusun rekomendasi, satu untuk mencantumkan risiko. Kembalikan satu keputusan.

3) **Mode agen (tools)**
> Periksa file proyek dan ringkas apa yang dilakukan repo ini. Lalu usulkan 5 perbaikan dan buat checklist.

4) **Tugas background**
> Mulai tugas background: kumpulkan sumber tentang X dan berikan sintesis dalam 30 menit. Beri saya update.

---

## Apa yang membuat Chibi berbeda

### 🎭 Orkestrasi multi-penyedia
Chibi dapat menjaga konteks sambil berpindah penyedia di tengah thread, atau memilih model terbaik per langkah—menyeimbangkan **biaya**, **kapabilitas**, dan **kecepatan**.

### 🤖 Kemampuan agen otonom
- **Delegasi rekursif:** sub-agent dapat membuat sub-agent mereka sendiri
- **Pemrosesan background:** tugas jangka panjang berjalan asinkron
- **Akses filesystem:** baca/tulis/cari/rapikan file
- **Eksekusi terminal:** menjalankan perintah dengan keamanan yang dimoderasi LLM
- **Memori persisten:** riwayat percakapan tetap ada setelah restart dengan manajemen konteks/ringkasan
- **Skills:** skill bawaan disertakan dalam paket dan langsung bisa digunakan setelah instalasi; tambahkan file `.md` Anda sendiri di `skills_dir` untuk skill kustom (file dengan nama sama menimpa skill bawaan) — agen dapat memuatnya ke system prompt sesuai kebutuhan (`load_skill`)

### 🔌 Dapat diperluas via MCP (Model Context Protocol)
Hubungkan Chibi ke tools dan layanan eksternal (atau buat sendiri):

- GitHub (PR, issue, code review)
- Otomasi browser
- Docker / layanan cloud
- Database
- Tools kreatif (Blender, Figma)

Jika sebuah tool bisa diekspos via MCP, Chibi bisa belajar menggunakannya.

### 🎨 Generasi konten kaya
- **Gambar:** Nano Banana, Qwen, Wan, GPT Image, Grok Imagine, GLM Image
- **Video:** Wan (Alibaba), CogVideoX (ZhipuAI), Hailuo (MiniMax)
- **Musik:** Suno (termasuk custom mode: style/lyrics/vocal)
- **Suara:** transkripsi + text-to-speech (ElevenLabs, OpenAI)

---

## Use cases

**Developer**
```
Anda: “Jalankan test dan perbaiki yang rusak. Saya akan mengerjakan frontend.”
Chibi: *membuat sub-agent, menjalankan test, menganalisis kegagalan, mengusulkan perbaikan*
```

**Peneliti**
```
Anda: “Riset perkembangan terbaru di komputasi kuantum. Saya butuh sintesis besok.”
Chibi: *membuat beberapa agen riset, menggabungkan sumber, mengirim laporan*
```

**Kreator**
```
Anda: “Buat cityscape cyberpunk dan komposisikan track synthwave yang cocok.”
Chibi: *menghasilkan gambar, membuat musik, mengirim keduanya*
```

**Tim**
```
Anda: “Review PR ini dan perbarui dokumentasi sesuai perubahan.”
Chibi: *menganalisis perubahan, menyarankan perbaikan, memperbarui docs via MCP*
```

---

## Privasi, kontrol, dan keamanan

- **Self-hosted:** data Anda tetap di infrastruktur Anda
- **Mode publik:** pengguna bisa memakai API key mereka sendiri (tanpa master key bersama)
- **Kontrol akses:** whitelist user/grup/model
- **Opsi penyimpanan:** volume lokal atau Redis
- **Keamanan tools:** tools agen dapat dikonfigurasi; eksekusi terminal dimoderasi dan bisa dibatasi

---

### `MAX_HISTORY_TOKENS` — ambang peringkasan konteks (perubahan default yang bersifat breaking)

`MAX_HISTORY_TOKENS` adalah ambang saat Chibi otomatis meringkas percakapan agar konteks tetap terkendali. **Semantiknya berubah**: kini nilainya dibandingkan dengan **jumlah token prompt nyata yang dilaporkan provider** (seluruh permintaan keluar: system prompt + Skills aktif + skema tool + argumen pemanggilan tool + overhead struktural per pesan + isi percakapan), bukan heuristik lama yang hanya mengukur `content` + `role` percakapan. Angka nyata sekitar **4,8x lebih besar** dari estimasi lama untuk percakapan yang sama (lihat `fix_context_size/context_size_accounting_analysis.md` untuk rincian pengukuran).

- **Default dinaikkan:** `100000` → `200000`. Ambang kini selaras dengan jendela konteks terbesar yang umum didukung (200k token, mis. model kelas Claude dari Anthropic): peringkasan berjalan tepat di tepi jendela 200k, sehingga model berjendela besar memakai kapasitas penuhnya alih-alih dibatasi ~50% oleh ambang yang diukur untuk jendela terkecil. Ini kompromi yang disengaja: untuk model berjendela 128k default tidak lagi berada di bawah jendela, dan model tersebut dilindungi oleh coba-ulang peringkasan satu kali reaktif `REACTIVE_CONTEXT_RECOVERY` serta failover provider, bukan oleh ambang proaktif saja. Operator yang hanya memakai model berjendela kecil (128k atau kurang) sebaiknya menetapkan nilai eksplisit yang lebih rendah. (Riwayat sebelumnya: nilai awal `64000` adalah estimasi riwayat saja yang menghitung karakter Kiril ~2x lebih rendah dan mengecualikan overhead tetap per giliran (system prompt ~3,7k, skema tool ~6,8k, Skills aktif ~5,9k, `user_info` ~0,75–3k), sehingga pertama kali dikalibrasi ulang ke `100000` ketika metriknya menjadi ukuran prompt nyata yang dilaporkan provider.)
- **Migrasi:** bila Anda menetapkan `MAX_HISTORY_TOKENS` secara eksplisit di `.env`, setel ulang ke skala **~200k** (misalnya `100000` → `200000`) kecuali deployment Anda memang menargetkan model berjendela kecil, dalam hal itu pertahankan nilai yang muat di jendela konteks model terkecil Anda. Bila belum pernah diatur, default baru berlaku otomatis.
- Fallback cold-start (giliran pertama setelah proses dimulai ulang, ketika belum ada data provider dalam cache) tetap menggunakan heuristik lama agar peringkasan tetap berfungsi.

### `REACTIVE_CONTEXT_RECOVERY` — satu kali coba ulang setelah konteks overflow

`REACTIVE_CONTEXT_RECOVERY` (default: `true`) adalah jaring pengaman reaktif yang melengkapi ambang proaktif `MAX_HISTORY_TOKENS`. Saat provider menolak permintaan dengan error bertipe `context_length_exceeded`, Chibi otomatis meringkas riwayat dan mencoba ulang giliran tersebut **tepat satu kali**. Jika berhasil, Anda menerima jawaban normal (dengan catatan singkat bahwa konteks dikompresi). Jika kembali overflow atau pemulihan gagal karena alasan apa pun, giliran tersebut mengikuti jalur permintaan maaf yang sudah ada — siklus ringkas+coba ulang tidak akan berjalan lebih dari sekali untuk tiap giliran asli. Setel ke `false` untuk menonaktifkannya dan mempertahankan perilaku lama (log + permintaan maaf, tanpa coba ulang).

### `CONTEXT_FORCED_COMPACTION_ENABLED` — kompaksi otomatis setelah jawaban

`CONTEXT_FORCED_COMPACTION_ENABLED` (bawaan: `true`) mengaktifkan pemeriksaan kompaksi paksa pasca-jawaban: setelah setiap jawaban dikirimkan, konteks thread diukur ulang di latar belakang dan, begitu mencapai titik di mana permintaan **berikutnya** akan dipangkas oleh context guard (jendela konteks model dikurangi reservasi keluaran peringkas; `MAX_HISTORY_TOKENS` jika jendela tidak dapat diidentifikasi), percakapan dikompaksi tanpa syarat — riwayat yang tersimpan digantikan oleh seed yang pesan ringkasannya diawali penanda `[SYSTEM] Context was forcibly compacted`, diikuti ringkasan terperinci, bagian "Pekerjaan yang sedang berjalan", dan bagian "Tugas latar belakang". Pemeriksaan ini bersifat fire-and-forget: tidak pernah menunda, merusak, atau mengubah jawaban yang dikirimkan, dan tidak pernah dijalankan untuk thread sub-agen. Setelah upaya yang gagal, thread mundur selama tiga giliran yang dikirimkan atau tiga puluh menit, mana yang lebih dulu. Atur ke `false` untuk menonaktifkan pemeriksaan otomatis; alat kompaksi milik agen itu sendiri (`summarize_history`, `clear_tool_call_history`), guard pemangkasan, dan `REACTIVE_CONTEXT_RECOVERY` tetap berlaku. Siklus hidup lengkap semua lapisan kompaksi dijelaskan di [docs/context-compaction.md](docs/context-compaction.md).

### Direktori kerja memiliki cakupan per thread (`WORKING_DIR`)

Direktori kerja agen — digunakan untuk perintah terminal dan dilaporkan ke model sebagai CWD saat ini — memiliki cakupan **per thread**, seperti model LLM yang dipilih juga terikat per thread.

- **Default:** berasal dari pengaturan `WORKING_DIR` (default `~/chibi`) melalui nilai lama tingkat pengguna; deployment baru mewarisi pengaturan ini langsung.
- **Override per thread:** thread/percakapan apa pun dapat mengubah direktori kerjanya **secara terisolasi** dengan tool agen `set_working_dir` (hanya digerakkan LLM; tidak ada slash command, tersedia saat `FILESYSTEM_ACCESS` aktif). Ini memungkinkan dua agen di thread berbeda bekerja di proyek berbeda bersamaan tanpa saling mengganggu.
- **Urutan resolusi:** override thread → direktori lama tingkat pengguna → pengaturan `WORKING_DIR`.
- **Normalisasi path:** nilai yang Anda set diperluas menjadi path absolut saat disimpan (`~/x` menjadi `/abs/x`); default yang belum diubah mempertahankan bentuk mentahnya.
- **Sub-agent** yang dibuat dalam thread berbagi direktori kerja thread tersebut — path efektif yang sama dimasukkan ke system prompt dan tool call mereka.
- Override **tetap ada saat cloning thread**: `/new_thread_with_current_context` membawa direktori kerja bersama pesan dan preferensi model.

---

## Dokumentasi

- **Mulai di sini:** https://chibi.bot
- Pengantar & filosofi: https://chibi.bot/introduction
- Instalasi: https://chibi.bot/installation
- Konfigurasi: https://chibi.bot/configuration
- Mode agen: https://chibi.bot/agent-mode
- Panduan MCP: https://chibi.bot/guides/mcp
- Dukungan / troubleshooting: https://chibi.bot/support

---

## Kebutuhan sistem

- **Minimum:** Raspberry Pi 4 / AWS EC2 t4g.nano (2 vCPU, 512MB RAM)
- **Arsitektur:** `linux/amd64`, `linux/arm64`
- **Dependensi:** Docker (dan opsional Docker Compose)

---

## Berkontribusi

- Issues: https://github.com/s-nagaev/chibi/issues
- PR: https://github.com/s-nagaev/chibi/pulls
- Diskusi: https://github.com/s-nagaev/chibi/discussions

Silakan baca [CONTRIBUTING.md](CONTRIBUTING.md) sebelum mengirim.

---

## Lisensi

MIT — lihat [LICENSE](LICENSE).

---

<p align="center">
  <strong>Siap bertemu teman digital Anda?</strong><br/>
  <a href="https://chibi.bot/start"><strong>Mulai →</strong></a>
</p>
