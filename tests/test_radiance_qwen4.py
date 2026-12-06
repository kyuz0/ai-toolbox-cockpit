"""Qwen4's qualified native profiles and explicit user overrides."""
import asyncio
from dataclasses import replace
from unittest.mock import patch

import pytest
from textual.app import App
from textual.widgets import Input

from ai_toolbox_cockpit.catalog import load_toolbox_catalog
from ai_toolbox_cockpit.backends.radiance.model_manager import get_model, download_command
from ai_toolbox_cockpit.backends.radiance.server import RadianceServerPanel
from ai_toolbox_cockpit.backends.radiance.server_runner import build_server_cmd
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect

STRIX = 'radiance-qwen4-iq8r-strix-7e3f4bfd'
R9700 = 'radiance-qwen4-iq8r-r9700-7e3f4bfd'


def launch(tmp_path, model_id, **overrides):
    model = replace(get_model(model_id), size_bytes=4)
    target = tmp_path / model.filename
    target.write_bytes(b'RAD!')
    return build_server_cmd(engine='podman', image='docker.io/owner/radiance:tested',
        engine_args=[], platform_id=model.platforms[0], model=model, model_path=target,
        speculation='dflash2', **overrides)


def value(command, flag):
    return command[command.index(flag) + 1]


@pytest.mark.parametrize('profile,tp', [('tp1-native', 1), ('tp2-native', 2), ('tp4-native', 4)])
def test_r9700_native_profiles_keep_the_tested_allocations(tmp_path, profile, tp):
    cmd = launch(tmp_path, R9700, serving_profile=profile)
    assert value(cmd, '--tp') == str(tp)
    assert value(cmd, '--max-model-len') == '1048576'
    assert value(cmd, '--kv-cache-dtype') == 'i8'
    assert value(cmd, '--placement') == 'auto'
    assert value(cmd, '--reasoning-effort') == 'high'
    assert '--max-num-batched-tokens' not in cmd
    if tp == 1:
        assert value(cmd, '--host-pool-mib') == '20480'
    else:
        assert '--host-pool-mib' not in cmd
    if tp == 4:
        assert value(cmd, '--ngram-placement') == 'ram'


def test_strix_safe_defaults_and_unbounded_explicit_context(tmp_path):
    cmd = launch(tmp_path, STRIX)
    assert value(cmd, '--max-model-len') == '1048576'
    assert value(cmd, '--max-num-seqs') == '1'
    assert value(cmd, '--gpu-memory-mib') == '81920'
    assert value(cmd, '--kv-cache-dtype') == 'bf16'
    assert value(cmd, '--num-speculative-tokens') == '7'
    assert value(cmd, '--reasoning-effort') == 'high'
    assert '--max-num-batched-tokens' not in cmd
    cmd = launch(tmp_path, STRIX, context_size=2097153, max_batched_tokens=4096,
                 thinking_effort='none')
    assert value(cmd, '--max-model-len') == '2097153'
    assert value(cmd, '--max-num-batched-tokens') == '4096'
    assert value(cmd, '--reasoning-effort') == 'none'


def test_both_platform_profiles_reuse_one_pinned_download(tmp_path):
    a, b = get_model(STRIX), get_model(R9700)
    assert (a.repo, a.revision, a.directory, a.filename, a.size_bytes) == (
        b.repo, b.revision, b.directory, b.filename, b.size_bytes)
    assert download_command(a, tmp_path) == download_command(b, tmp_path)
    catalog = load_toolbox_catalog()
    assert catalog.toolboxes[a.toolbox_ids[0]].image == 'docker.io/kyuz0/amd-strix-halo-toolboxes:radiance-rocm-10.1'
    assert a.toolbox_ids[0] in catalog.platform('strix-halo').toolbox_ids


def test_strix_context_override_survives_refresh_and_platform_switch():
    save_backend_settings('radiance', {'model': STRIX, 'profile': 'strix-native', 'context': '2097153', 'vision': 'disabled'})
    class TestApp(App):
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield RadianceServerPanel(id='panel')
    async def check():
        with patch('ai_toolbox_cockpit.backends.radiance.server.detect_container_engines', return_value=[]):
            app = TestApp()
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                panel = app.query_one('#panel', RadianceServerPanel)
                assert app.query_one('#radiance-model', SearchableSelect).value == STRIX
                vision = app.query_one('#radiance-vision', SearchableSelect)
                assert vision.value == 'enabled' and not vision.disabled
                assert app.query_one('#radiance-speculation', SearchableSelect).value == 'bundled'
                vision.value = 'disabled'
                field = app.query_one('#radiance-context', Input)
                assert field.value == '2097153'
                field.value = '3145729'
                panel.refresh_model_inventory()
                await pilot.pause()
                assert field.value == '3145729'
                assert vision.value == 'disabled'
                save_backend_settings('radiance', {'vision_model_id': STRIX, 'vision': 'disabled'})
                panel.set_platform('r9700')
                await pilot.pause()
                assert app.query_one('#radiance-model', SearchableSelect).value != STRIX
                panel.set_platform('strix-halo')
                await pilot.pause()
                assert app.query_one('#radiance-model', SearchableSelect).value == STRIX
                assert field.value == '3145729'
                assert vision.value == 'disabled'
    asyncio.run(check())


def test_download_choices_follow_platform_and_reuse_the_model_directory(tmp_path):
    from textual.widgets import DataTable
    from ai_toolbox_cockpit.catalog import load_model_catalog
    from ai_toolbox_cockpit.backends.radiance.models import RadianceModelPanel
    save_backend_settings('radiance', {'models_dir': str(tmp_path)})
    class TestApp(App):
        active_platform_id = 'strix-halo'
        def compose(self):
            yield RadianceModelPanel(load_model_catalog().backends['radiance'], id='models')
    async def check():
        app = TestApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            panel = app.query_one('#models', RadianceModelPanel)
            select = app.query_one('#radiance-download-model', SearchableSelect)
            table = app.query_one('#radiance-local-models', DataTable)
            assert select.value == STRIX and table.row_count == 1
            panel.set_platform('r9700')
            await pilot.pause()
            assert select.value != STRIX and table.row_count == 2
            panel.set_platform('strix-halo')
            await pilot.pause()
            assert select.value == STRIX and table.row_count == 1
    asyncio.run(check())


def test_strix_vision_is_available_with_dflash_and_explicit_off_is_preserved(tmp_path):
    assert get_model(STRIX).vision is True
    image = launch(tmp_path, STRIX)
    assert '--mm-max-patches' not in image
    assert value(image, '--num-speculative-tokens') == '7'
    text = launch(tmp_path, STRIX, vision_enabled=False)
    assert value(text, '--mm-max-patches') == '0'
