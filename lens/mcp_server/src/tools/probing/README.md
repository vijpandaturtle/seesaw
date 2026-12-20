# Probing

Reading whether a specific concept or property is linearly (or non-linearly) decodable from activations.

## Built in `seesaw.interp.probing`
The computation lives in the library; the Lens wrapper is in `lens/mcp_server/src/tools/` and the tool is in `shared/lens_tools.py`.
- `linear_probe` — per-layer cross-validated logistic probe with a shuffled-label control, plus the difference-of-means (CAA-style) direction at the best layer
- `transfer` — choose a probe's layer on training texts, score it on held-out ones against shuffled labels, an embeddings-only probe and a bag-of-words classifier (library and pathways only)

## Next: what a probe needs before it can ship as a monitor
- **Activations as served** — capture with Hugging Face hooks, not TransformerLens (which folds layer norms and re-centres weights by default), with a parity test.
- **Token pooling** — score every token and pool (mean, max, last, attention-pooled), not only the final token.
- **Low false-positive metrics** — true-positive rate at 1% and 0.1% false-positive rate with confidence intervals, calibration, a threshold picked on a calibration set.
- **Harder baselines and stress tests** — a small LLM classifier; paraphrases, long context, multi-turn, adversarial suffixes.
- **Probe card** — weights, layer, pooling, threshold, model and tokenizer hashes, eval results and the verdict, exported for a runtime loader.
