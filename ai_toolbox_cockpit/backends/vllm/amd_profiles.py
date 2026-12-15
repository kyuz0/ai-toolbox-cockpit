"""Finite source-backed serving profiles for the selected vLLM-AMD models."""
from importlib import resources
import json


def runtime_profile(profile_id: str) -> dict:
    profiles=json.loads(resources.files('ai_toolbox_cockpit').joinpath('assets/vllm-amd-profiles.json').read_text())
    if profile_id not in profiles:
        raise ValueError('Choose a supported vLLM-AMD model profile.')
    return profiles[profile_id]


def profile_for_model(model_id: str) -> dict:
    for profile_id in ('ds41','ds411214','glm53reap','qwen38','glm53'):
        profile=runtime_profile(profile_id)
        if profile['model_id']==model_id:return profile
    raise ValueError('Select a curated vLLM-AMD model.')


def profile_defaults(profile_id: str) -> dict:
    profile=runtime_profile(profile_id);args=profile['args']
    def value(key):return int(args[args.index(key)+1])
    image_limit=json.loads(args[args.index('--limit-mm-per-prompt')+1]).get('image',0) if profile.get('image_input') else None
    if profile.get('image_input'):
        image_limit=profile.get('default_image_limit',image_limit)
    return {'image_limit':image_limit,'context':value('--max-model-len'),'concurrent_requests':value('--max-num-seqs'),
            'kv_cache_gib':value('--kv-cache-memory-bytes')/1024**3,
            'speculation':profile['speculation']['method'],
            'draft_tokens':profile['speculation']['num_speculative_tokens']}


def checkpoint_profile(profile_id: str) -> dict:
    if profile_id == 'ds41':
        return json.loads(resources.files('ai_toolbox_cockpit').joinpath('assets/vllm-amd-ds41.json').read_text())
    profiles=json.loads(resources.files('ai_toolbox_cockpit').joinpath('assets/vllm-amd-checkpoints.json').read_text())
    if profile_id not in profiles:
        raise ValueError('Prepare the selected model checkpoint before launching.')
    result = profiles[profile_id]
    placement = runtime_profile(profile_id).get('default_shard_placement')
    return {**result, 'default_shard_placement': placement} if placement else result
