# Start a two-computer vLLM-AMD cluster

Run Cockpit on both computers. One is the **API node**, which serves the HTTP API; the other is the **Worker**. Each Start button launches only its local node.

You need two supported AMD computers, two USB4 cables connecting them, and an IPv4 connection between their existing Ethernet ports through your LAN. The USB4 links carry model/tensor transfers; Ethernet also carries scheduler messages during inference. You do not need an extra third Ethernet adapter. Both computers must already have the stream driver and host setup described in the [toolbox and USB4 host guide](https://github.com/kyuz0/amd-strix-halo-vllm-toolboxes/blob/main/docs/VLLM_AMD_USB4.md).

## Prepare both computers

1. In **Toolboxes**, pull the same vLLM-AMD USB4 toolbox on both computers. The published image is ready to pull; you do not build it yourself.
2. In **Models**, choose **vLLM-AMD USB4** on both computers and select the same model. For **DeepSeek V4.1 Flash 1214**, choose the local node role and select **Download and prepare**. This also prepares DSpark. For other models, download the listed assets and prepare the **API node** checkpoint on the first computer and **Worker** checkpoint on the second. Use the model's pinned Engram/drafter downloads where listed. These checkpoints are distinct from GGUF weights used by other engines.
3. In **Server Mode**, select that toolbox, model and prepared checkpoint. Cockpit reads the preparation role when available. Check **Node role** on each computer.

## Connect the pair

Select **Detect local setup** on each computer. Cockpit fills the local Ethernet interface/IP when there is one clear choice. If several Ethernet IPv4 connections are available, choose **This computer’s LAN**. Use connections that can reach each other.

On the API node, **API node LAN address** normally fills from its local LAN IP. Select **Copy API address** there and paste it into the worker's **API node LAN address**. This is the same address on both computers. Cockpit detects local connections; it does not discover or start the other computer.

| Control | API node | Worker |
| --- | --- | --- |
| Node role | API node | Worker |
| This computer’s LAN | First computer's Ethernet connection | Second computer's Ethernet connection |
| API node LAN address | First computer's LAN IPv4 | Same first computer's LAN IPv4 |
| This computer’s LAN IP | Detected local IPv4 | Detected local IPv4; different from API node |
| LAN interface | Detected local Ethernet interface | Detected local Ethernet interface; name may differ |
| USB4 layout file | Generated from this computer's streams | Generated from this computer's streams |
| Control port | 29500 by default | Same control port |
| Model/context/concurrent requests/speculative decoding | Selected profile or your overrides | Match the API node |

**Connection details** contains the detected IP, interface, USB4 layout and control port. You do not need to invent a `/run/usb4stream` path or write layout JSON. Cockpit reads the existing stream configuration and creates `vllm-amd/usb4-layout.json` beside its own settings file (normally under `~/.config/ai-toolbox-cockpit/`). It requires two distinct physical links with four accessible stream devices and never opens the streams during detection. Detection does not install a driver or change networking.

Manual field values and a LAN connection you explicitly choose are retained. Clear a field and select **Detect local setup** to restore automatic selection. Automatic values can refresh when local addresses or stream mappings change. If automatic USB4 detection fails, the automatic layout selection is cleared. An operator-provided layout remains editable in Connection details.

For example, an API node at `192.0.2.10` and worker at `192.0.2.11` both use `192.0.2.10` as **API node LAN address**. The worker's own local-IP field remains `192.0.2.11`. Replace these example addresses with the values Cockpit detects.

## Start and connect a client

**Images per request** defaults to 32 for DeepSeek 1214 and 128 for 1017. This counts images across the whole request, including conversation history. Change it on both nodes before starting; a running server keeps its launch-time limit. Explicit saved values are retained.

1. Check the matching model, context, concurrent requests, speculative decoding and control port on both computers.
2. Start the **API node**, confirm its preview, then start the **Worker immediately** in the other terminal. Do not wait for the API node to become ready before starting the worker. Keep both terminals open. Large checkpoints can take several minutes to load.
3. Wait for the API node to report that its HTTP server is ready. The worker does not expose a separate HTTP API.
4. Connect your client to the API node's HTTP address/port. **HTTP listen address** is separate from **API node LAN address**. The default `127.0.0.1:8080` is available on the API node itself. A client on another computer can use an SSH forward, for example `ssh -L 8080:127.0.0.1:8080 user@api-node`, then connect to `http://127.0.0.1:8080/v1` on the client computer. Set a reachable HTTP listen address only when you intend to expose the API on your network.

## If setup cannot continue

- **No Ethernet IPv4 found:** check the wired LAN connection or enter its actual address/interface in Connection details. A disconnected, wireless or virtual interface is not automatically selected.
- **USB4 streams missing or inaccessible:** check both cables and complete the linked host setup on both computers, including user permissions. Detect again after the streams are ready.
- **Connections changed after preview:** detect again and review Start. Cockpit rechecks an automatic layout against the live stream mapping at both preview and launch.
- **Prepared checkpoint incomplete:** return to Models and download/prepare the correct role. Selecting a directory does not download missing weights.
- **API node waiting for its peer:** start the worker with the same API-node address, control port and model settings. An open HTTP listener is expected only after the pair finishes startup.
