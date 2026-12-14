# Live Demo Fallback Results

- **Recorded (UTC):** `2026-12-14 20:23:31Z`
- **Live URL:** `https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run`
- **GPU / Models:** `NVIDIA A100-SXM4-40GB (42.4 GB)` · `Qwen/Qwen3-8B` + `AngelSlim/Qwen3-8B_eagle3 (SGLang EAGLE-3 5:4:8)`
- **Settings:** matched `p02_solar` pair, greedy (`do_sample=False`), `max_new_tokens=160`

| Case | tok/s | chars/s | accept_len | Router Decision |
|---|---:|---:|---:|---|
| EN auto | 112.2 | 618.2 | 2.37 | `auto -> speculative (k=5)` (en, Arabic-script 0%) |
| UR auto | 74.9 | 114.2 | — | `auto -> baseline` (ur, Arabic-script 100%) |
| UR forced EAGLE-3 | 53.4 | 79.7 | 1.07 | `speculative -> speculative (k=5)` (ur, Arabic-script 100%) |

## Captured Outputs

### EN auto
- **Prompt:** Explain in simple terms how solar panels turn sunlight into electricity and why many homes are starting to use them.
- **Router:** `auto -> speculative (k=5)` — Auto-routed en prompt (Arabic-script ratio=0.00) to speculative decoding (k=5): SGLang EAGLE-3 (steps=5, topk=4, draft=8) on A100-40GB: 1.60x speedup (120.4 vs 75.2 tok/s; 646.6 vs 404.2 chars/s), accept_len=2.46, 98.1% t2d draft-vocab coverage.
- **Metrics:** `112.2 tok/s`, `618.2 chars/s`, `accept_len=2.37`, `135 tokens`, `744 chars`, `0.181 tok/char`, `1.20 s`

> Solar panels turn sunlight into electricity using a process called the photovoltaic effect. When sunlight hits the panels, it shines on special materials, usually silicon, which are designed to absorb the light. This causes electrons in the material to become excited and move, creating an electric current. This current is then captured and can be used to power homes or stored in batteries for later use.
>
> Many homes are starting to use solar panels because they are a clean, renewable energy source that reduces reliance on fossil fuels. They can lower electricity bills and provide energy independence. Plus, as technology improves, solar panels have become more efficient and affordable, making them a practical choice for many homeowners.

### UR auto
- **Prompt:** آسان الفاظ میں سمجھائیں کہ سولر پینل سورج کی روشنی کو بجلی میں کیسے بدلتے ہیں اور بہت سے گھر انہیں کیوں استعمال کر رہے ہیں۔
- **Router:** `auto -> baseline` — Auto-routed ur prompt (Arabic-script ratio=1.00) to baseline decoding: SGLang EAGLE-3 slows Urdu down (0.70x speedup, accept_len=1.06) because only 18.5% of Urdu output tokens appear in the 32k t2d draft vocab; vanilla SGLang avoids this 30% slowdown (108.9 vs 75.5 chars/s).
- **Metrics:** `74.9 tok/s`, `114.2 chars/s`, `accept_len=—`, `160 tokens`, `244 chars`, `0.656 tok/char`, `2.14 s`

> سولر پینل سورج کی روشنی کو بجلی میں تبدیل کرنے والے ہیں۔ ان میں خاص قسم کے چھوٹے چھوٹے ڈیوڈز ہوتے ہیں جو سورج کی روشنی کے ذرات کو لے کر بجلی پیدا کرتے ہیں۔ یہ بجلی گھر کے مختلف چیزوں کے لیے استعمال کی جاتی ہے۔
>
> بہت سے گھر سولر پینل استعمال کرتے

### UR forced EAGLE-3
- **Prompt:** آسان الفاظ میں سمجھائیں کہ سولر پینل سورج کی روشنی کو بجلی میں کیسے بدلتے ہیں اور بہت سے گھر انہیں کیوں استعمال کر رہے ہیں۔
- **Router:** `speculative -> speculative (k=5)` — Explicitly requested speculative decoding with fixed k=5 (detected ur, Arabic-script ratio=1.00).
- **Metrics:** `53.4 tok/s`, `79.7 chars/s`, `accept_len=1.07`, `160 tokens`, `239 chars`, `0.669 tok/char`, `3.00 s`

> سولر پینل سورج کی روشنی کو بجلی میں تبدیل کرنے والے ہیں۔ ان میں خاصہ چھوٹے چھوٹے ڈیوڈز ہوتے ہیں جو سورج کی روشنی کے ذریعے بجلی پیدا کرتے ہیں۔ یہ بجلی گھر کے مختلف چیزوں کے لیے استعمال کی جاتی ہے۔
>
> بہت سے گھر سولر پینل استعمال کرتے ہیں کیون
