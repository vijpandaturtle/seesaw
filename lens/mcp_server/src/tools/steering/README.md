# Steering

Modifying model behavior at inference time by adding or ablating a direction in activation space.

## Built in `seesaw.interp.steering`
The computation lives in the library; the Lens wrapper is in `lens/mcp_server/src/tools/` and the tool is in `shared/lens_tools.py`.
- `steering_vector` — add a direction to one layer's residual stream and sweep its strength
- ablation steering (removing a direction) lives in `seesaw.interp.model_editing.directional_ablation`
