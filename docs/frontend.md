# Frontend and inspection

The static frontend lives in `src/translator/web/index.html`, `app.js`, and `style.css`, served by the Python backend at `/`, `/demo`, and `/presentation`. The Translate page sends one request; the demo runs ten development examples sequentially and compares returned alternatives against listed references after normalization. A stop button prevents scheduling further examples after the active request completes. The header displays worker status, pending requests and the latest queue/startup timing.

The presentation follows the project outline with previous/next buttons and arrow-key navigation. Its live demo slide sends an editable sentence through the same streaming endpoint and shows clickable stage details; a link opens the full ten-example demo. Speaker notes are expandable on each slide. Start the models before presenting to avoid a cold-start delay.

The header's Stop models button releases the idle inference worker while keeping the CPU server online. It is disabled while translations are active or queued; the server also enforces this rule. The worker unloads automatically after 30 minutes of inactivity by default.

The app sends `POST /api/translate-stream` and reads SSE events to update six clickable stages: structure, meaning disambiguation, grammar adaptation, Spanish word selection, GF grammar preparation and realization. A dialog shows a deterministic summary and the recorded artifact; stage data may be partial on failure. Summaries do not use an additional model. Stage timers are wall-clock durations, not GPU kernel benchmarks. Queue timing includes startup/waiting and is shown in the header.

After a successful translation, hover or focus a source word for its role, lemma, features, sense and selected Spanish lemma when recorded. The linked Spanish surface is highlighted if the trace finds a unique compatible dictionary form. This is a heuristic, not a proof of token alignment; function words, repeated words and ambiguous or missing forms may remain unlinked. Touch users can tap a word. The trace refers to the default translation, not every alternative.

A separately hosted frontend may set `window.TRANSLATOR_API_BASE` before loading `app.js` and the server must allow that exact origin with `--cors-origin`. Merely setting CORS does not secure or make the backend internet-accessible. Browser storage and service workers from earlier applications using the same origin can affect testing; try an incognito window if a stale application appears.
