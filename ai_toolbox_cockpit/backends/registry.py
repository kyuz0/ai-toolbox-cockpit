from collections.abc import Collection

from .loom.models import LoomModelPanel
from .loom.server import LoomServerPanel
from .maya.models import MayaModelPanel
from .maya.server import MayaServerPanel
from .base import BackendDefinition
from .strix.models import StrixModelPanel
from .strix.server import StrixServerPanel
from .hipfire.models import HipfireModelPanel
from .hipfire.server import HipfireServerPanel
from .affinity.models import AffinityModelPanel
from .affinity.server import AffinityServerPanel
from .xestrata.models import XeStrataModelPanel
from .xestrata.server import XeStrataServerPanel
from .bline.models import BLineModelPanel
from .bline.server import BLineServerPanel
from .strata.models import StrataModelPanel
from .strata.server import StrataServerPanel
from .radiance.models import RadianceModelPanel
from .radiance.server import RadianceServerPanel
from .comfyui.models import ComfyUiModelPanel
from .comfyui.server import ComfyUiServerPanel
from .ds4.models import Ds4ModelPanel
from .ds4.server import Ds4ServerPanel
from .gufo.models import GufoModelPanel
from .gufo.server import GufoServerPanel
from .halogen.models import HalogenModelPanel
from .halogen.server import HalogenServerPanel
from .r9v.models import R9vModelPanel
from .r9v.server import R9vServerPanel
from .llama_cpp.models import LlamaCppModelPanel
from .llama_cpp.server import LlamaCppServerPanel
from .vllm.models import VllmModelPanel
from .vllm.server import VllmServerPanel


BACKENDS: dict[str, BackendDefinition] = {
    "strata": BackendDefinition("strata", "Strata", StrataServerPanel, StrataModelPanel),
    "xestrata": BackendDefinition("xestrata", "XeStrata", XeStrataServerPanel, XeStrataModelPanel),
    "bline": BackendDefinition("bline", "B-Line", BLineServerPanel, BLineModelPanel),
    "llama_cpp": BackendDefinition("llama_cpp", "llama.cpp", LlamaCppServerPanel, LlamaCppModelPanel),
    "strix": BackendDefinition("strix", "Strix Halo Engine Lab", StrixServerPanel, StrixModelPanel),
    "vllm": BackendDefinition("vllm", "vLLM", VllmServerPanel, VllmModelPanel),
    "comfyui": BackendDefinition("comfyui", "ComfyUI", ComfyUiServerPanel, ComfyUiModelPanel),
    "ds4": BackendDefinition("ds4", "DwarfStar (ds4)", Ds4ServerPanel, Ds4ModelPanel),
    "gufo": BackendDefinition("gufo", "Gufo", GufoServerPanel, GufoModelPanel),
    "halogen": BackendDefinition("halogen", "Halogen Flash", HalogenServerPanel, HalogenModelPanel),
    "r9v": BackendDefinition("r9v", "R9V (R9700)", R9vServerPanel, R9vModelPanel),
    "radiance": BackendDefinition("radiance", "Radiance", RadianceServerPanel, RadianceModelPanel),
    "hipfire": BackendDefinition("hipfire", "hipfire", HipfireServerPanel, HipfireModelPanel),
    "affinity": BackendDefinition("affinity", "Affinity", AffinityServerPanel, AffinityModelPanel),
    "maya": BackendDefinition("maya", "Maya", MayaServerPanel, MayaModelPanel),
    "loom": BackendDefinition("loom", "Loom", LoomServerPanel, LoomModelPanel),
}


def backend_options(
    backend_ids: Collection[str] | None = None,
) -> list[tuple[str, str]]:
    available = set(backend_ids) if backend_ids is not None else set(BACKENDS)
    return [
        (definition.label, backend_id)
        for backend_id, definition in BACKENDS.items()
        if backend_id in available
    ]
