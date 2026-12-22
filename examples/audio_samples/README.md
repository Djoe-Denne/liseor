# Side-by-Side Audio Comparison Samples (`wotw_ch02`, `N51..N67`)

Both clips render the **exact same Public Domain passage** from H. G. Wells' *The War of the Worlds* (Book 1, Chapter 2, Henry-D. Davray French translation, nodes `N51..N67`) driven by the same reconciled Liseor DAG, 3-source Valence × Arousal arbitration (`Ogilvy` panicked `Fear` vs `Henderson` relaxed `Warm` banter), and 4-layer Cast Vocal Sheets:

| File | Synthesis Engine | Pipeline Notes |
| :--- | :--- | :--- |
| [`wotw_ch02_N51_N67_qwen3_local.wav`](wotw_ch02_N51_N67_qwen3_local.wav) | **Local `Qwen3-TTS-12Hz-1.7B-Base` ICL** (Pure Rust Candle CUDA) | Locked single narrator voice (poised anchor + emotion anchor bank), Classic ML micro-pauses, rolling-median F0 pitch guard, and Pure-Rust Studio Mastering DSP (`8.4 kHz` defizz LPF, `-44 dBFS` soft noise expander, `-74 dBFS` warm room tone) |
| [`wotw_ch02_N51_N67_gemini_cloud.wav`](wotw_ch02_N51_N67_gemini_cloud.wav) | **Cloud `Gemini 3.8 Flash TTS`** (Pure Rust `ureq` client, voice `Charon`) | Studio reference benchmark driven by identical Liseor fused blocks and acting cues |

## Passage Transcript (French — Public Domain)

> *« Henderson ! cria-t-il, avez-vous vu le météore, cette nuit ?*
> *— Eh bien ? demanda Henderson.*
> *— Il est là-bas, sur la lande, maintenant.*
> *— Diable ! fit Henderson, un météore qui est tombé. Bonne affaire.*
> *— Mais c'est bien plus qu'un météorite. C'est un cylindre — un cylindre artificiel, mon cher ! Et il y a quelque chose à l'intérieur.*
> *Henderson se redressa, la bêche à la main.*
> *— Comment ? fit-il. Il est sourd d'une oreille. »*
