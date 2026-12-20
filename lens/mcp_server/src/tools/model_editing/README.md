# Model Editing

Directly modifying model weights to change a specific stored fact or capability, rather than intervening at inference time.

## Built in `seesaw.interp.model_editing`
The computation lives in the library; the Lens wrapper is in `lens/mcp_server/src/tools/` and the tool is in `shared/lens_tools.py`.
- `directional_ablation` — project a direction out of the residual stream at every layer, against random directions and with a loss check; `orthogonalized` bakes the same removal into the weights

Used here to check a probe's direction: if removing it doesn't close the gap, the model doesn't rely on what the probe reads.
