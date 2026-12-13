# Installation and deployment

## Requirements and artifact inventory

The project declares Python >=3.14 and dependencies in `pyproject.toml`; `uv.lock` records resolved dependencies. `uv sync` prepares the Python environment. CUDA-capable PyTorch and compatible NVIDIA drivers are needed to use a GPU; a CPU path exists but can be slow. The current runtime requires:

- `models/pythia-structure-english-aspect-lora` and `models/pythia-gloss-grounded-lora`, including adapter and tokenizer files, plus their cached/downloadable Hugging Face base model;
- `data/dictionary.db`, with the expected English/Spanish `entries` table;
- the `gf` compiler on `PATH`, Python `pgf`, bundled RGL source, and compiled resources in `gf/rgl-install`;
- write access to `gf/generated-cache` for grammar compilation.

These assets are not necessarily included in a source checkout or small enough for ordinary Git hosting. Verify their availability, licensing and provenance separately. The repository currently lacks a verified turnkey build recipe for rebuilding the dictionary and all GF resources from scratch; do not assume `uv sync` creates them. Consult [dictionary and GF](dictionary-and-gf.md).

The Git repository excludes the multi-gigabyte dictionary database and dump, the nested GF resource checkout, compiled GF resources and generated caches. The final structure and gloss adapter weights are intended to be included; intermediate checkpoints are excluded. To obtain the GF source revision used in this workspace, from the repository root:

```bash
git clone https://github.com/GrammaticalFramework/gf-rgl.git gf/rgl
git -C gf/rgl checkout 678b4b6ddc88701ed3d48b39c911c96472cf8dab
```

This supplies source files used by the translator; it does not install the GF compiler or create `gf/rgl-install`. The original dictionary snapshot and compiled GF resources still need to be supplied separately. Their download locations and a verified rebuild recipe are not yet provided, so a new checkout is not turnkey.

```bash
uv sync
command -v gf
uv run python -c 'import pgf, torch; print("CUDA:", torch.cuda.is_available())'
ls data/dictionary.db models/pythia-structure-english-aspect-lora/adapter_config.json models/pythia-gloss-grounded-lora/adapter_config.json
```

## Local web app

```bash
PYTHONPATH=src uv run python -m translator.server
```

Open `http://127.0.0.1:8000/`, `/demo`, or `/presentation`. The CPU server defaults to loopback port 8000. It starts one worker on demand, selects CUDA if available, and unloads after 1,800 seconds (30 minutes) idle. The status bar can also stop idle models manually. Defaults: startup timeout 240 seconds, request timeout 300 seconds, max generation 1024 tokens. Status and errors are visible in the UI and server terminal. To choose a different idle interval:

```bash
PYTHONPATH=src uv run python -m translator.server --idle-seconds 600
```

The model adapters are configurable with `--model` and `--gloss-model`; see [generated server arguments](reference/generated.md#srctranslatorserverpy). The CLI defaults to a base model rather than the two web defaults, so provide both paths explicitly:

```bash
PYTHONPATH=src uv run python -m translator.cli 'The girl reads the letter.' \
  --model models/pythia-structure-english-aspect-lora \
  --gloss-model models/pythia-gloss-grounded-lora --max-new-tokens 1024
```

The first call loads models and may compile GF grammars. Subsequent compatible calls can reuse a running worker and compiled grammars. Keep the model, dictionary and RGL assets unchanged while the worker runs; restart it after changes. Ctrl+C on the server stops its worker.

## Remote access with Windows Tailscale and WSL

These steps assume Tailscale runs on Windows and the translator runs in WSL. Keep the translator on its default loopback address; no router port forwarding is needed. See the [Tailscale Serve CLI reference](https://tailscale.com/docs/reference/tailscale-cli/serve) and [Funnel CLI reference](https://tailscale.com/docs/reference/tailscale-cli/funnel).

1. Start the translator in a WSL terminal as shown above and leave it running. On Windows, open `http://localhost:8000` to confirm that Windows can reach it. WSL normally supports [localhost forwarding](https://learn.microsoft.com/en-us/windows/wsl/networking), but local configuration can affect it.
2. In Windows PowerShell, run `tailscale status` to confirm the PC is connected. If the executable is not on `PATH`, use `& "$env:ProgramFiles\Tailscale\tailscale.exe"` in place of `tailscale` in the commands below.
3. For **private access**, run `tailscale serve 8000` and open the printed HTTPS address from an authorized device on the tailnet. Check the active configuration with `tailscale serve status`. Stop the foreground command with Ctrl+C.
4. For a **public test**, run `tailscale funnel 8000`, follow any enablement prompts, and open the printed HTTPS address from a device outside the tailnet. Check `tailscale funnel status` and stop the foreground command with Ctrl+C. Verify the status after stopping; do not reset unrelated Tailscale routes.
5. From the remote device, test the main page and demo, including live stage progress, an actual translation, cold startup, and an API call. For example, replace the hostname below:

   ```bash
   curl -N -X POST 'https://YOUR-ADDRESS.ts.net/api/translate-stream' \
     -H 'Content-Type: application/json' \
     -d '{"sentence":"The girl reads the letter."}'
   ```

   Progress events should arrive before the final result. A successful request is not guaranteed: the model can fail or select an incorrect sense. If an older PWA appears at the same origin, try a private browser window or inspect that site's cached data and service worker before changing Tailscale configuration.

The `.ts.net` hostname normally remains the same when restarting on the same Tailscale machine and tailnet, but can change if either name changes or the device is re-added. Tailscale automatically provisions an HTTPS certificate for its address; its client terminates TLS on the PC and forwards requests to the local HTTP server. See [how Funnel works](https://tailscale.com/docs/features/tailscale-funnel).

A public Funnel exposes the unauthenticated backend; the URL and HTTPS are not access control. The HTTP server is a development server with no built-in authentication, TLS or public rate limit. This configuration has not been verified for production; do not make it public to untrusted users until appropriate authentication, request limits, bounded queueing and operational controls are in place. A separately hosted frontend also needs explicit allowed origins; see [API](api.md).
