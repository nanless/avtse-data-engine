"""2026 Multimodal / Omni Foundation Model Judge & Semantic Profiler for AV-TSE Data Curation.

Supports both self-hosted 2xA800 vLLM/SGLang Omni models (`WeMM-Video-9B/35B-A3B`, `Qwen3-Omni-30B`,
`Nemotron-3-Nano-Omni`, `MiniCPM-o-4.5`, `HumanOmni-Speaker`) and OpenAI-compatible cloud/internal
Omni APIs (`Qwen3.8-Omni-Flash`, `Gemini 3.8 Flash / 3.1 Pro / Gemini 4`).
"""

from avtse_curator.omni.client import OmniModelEndpoint, OpenAICompatibleOmniClient
from avtse_curator.omni.judge import (
    OmniBorderlineJudge,
    OmniDualBlindBenchmarkAuditor,
    OmniVerdict,
)
from avtse_curator.omni.prompts import (
    AVTSE_OMNI_JUDGE_SYSTEM_PROMPT,
    build_avtse_judge_user_prompt,
    parse_omni_judge_json,
)

__all__ = [
    "AVTSE_OMNI_JUDGE_SYSTEM_PROMPT",
    "OmniBorderlineJudge",
    "OmniDualBlindBenchmarkAuditor",
    "OmniModelEndpoint",
    "OmniVerdict",
    "OpenAICompatibleOmniClient",
    "build_avtse_judge_user_prompt",
    "parse_omni_judge_json",
]
