import asyncio
from unittest.mock import patch

from textual.app import App
from textual.widgets import Button, Input, Label

from ai_toolbox_cockpit.backends.strix.server import StrixServerPanel
from ai_toolbox_cockpit.backends.strix.models import StrixModelPanel
from ai_toolbox_cockpit.backends.strix.model_manager import load_models
from ai_toolbox_cockpit.catalog import load_model_catalog, load_toolbox_catalog
from ai_toolbox_cockpit.runtime.engines import ContainerEngine
from ai_toolbox_cockpit.settings import save_backend_settings
from ai_toolbox_cockpit.widgets import SearchableSelect


def test_explicit_large_context_and_speculation_survive_refresh_and_model_switch():
    models = load_models()
    deep = next(model for model in models if model.family.startswith('deepseek'))
    qwen = next(model for model in models if model.family.startswith('qwen'))
    save_backend_settings('strix', {'model': deep.id, 'engine': 'podman', 'model_settings': {
        deep.id: {'context': '4194304', 'concurrency': '4', 'speculation': 'disabled', 'draft-tokens': '5', 'rank': '1'}}})
    class TestApp(App):
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield StrixServerPanel(id='panel')
    async def check():
        with patch('ai_toolbox_cockpit.backends.strix.server.detect_container_engines', return_value=[ContainerEngine.PODMAN]):
            for _ in range(2):
                save_backend_settings('strix', {'model': deep.id, 'engine': 'podman', 'model_settings': {
                    deep.id: {'context': '4194304', 'concurrency': '4', 'speculation': 'disabled', 'draft-tokens': '5', 'rank': '1'}}})
                app = TestApp()
                async with app.run_test(size=(150, 54)) as pilot:
                    await pilot.pause()
                    panel = app.query_one('#panel')
                    assert app.query_one('#strix-image', SearchableSelect).value == 'strix-halo-engine-lab-rocm-10-1'
                    assert not app.query_one('#strix-start', Button).disabled
                    context = app.query_one('#strix-context', Input)
                    mode = app.query_one('#strix-speculation', SearchableSelect)
                    model = app.query_one('#strix-model', SearchableSelect)
                    assert context.value == '4194304'
                    assert mode.value == 'disabled'
                    assert app.query_one('#strix-draft-tokens', Input).disabled
                    assert app.query_one('#strix-rank', SearchableSelect).value == '1'
                    context.value = '8388608'
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    assert context.value == '8388608'
                    model.value = qwen.id
                    await pilot.pause()
                    assert not app.query_one('#strix-rank-row').display
                    assert not app.query_one('#strix-layout-row').display
                    assert mode.value == 'mtp'
                    assert app.query_one('#strix-uma-budget-row').display
                    budget = app.query_one('#strix-uma-budget', Input)
                    assert budget.value == ''
                    budget.value = '160'
                    context.value = '2000001'
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    assert context.value == '2000001'
                    assert budget.value == '160'
                    model.value = deep.id
                    await pilot.pause()
                    assert context.value == '8388608'
                    assert mode.value == 'disabled'
                    assert not app.query_one('#strix-uma-budget-row').display
                    model.value = qwen.id
                    await pilot.pause()
                    assert budget.value == '160'
                    model.value = deep.id
                    await pilot.pause()
                    state = app.query_one('#strix-state', Input)
                    save_backend_settings('strix', {'model_settings': {deep.id: {'state': '/tmp/prepared-state'}}})
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    assert state.value == '/tmp/prepared-state'
                    state.value = '/tmp/explicit-unsaved-state'
                    save_backend_settings('strix', {'model_settings': {deep.id: {'state': '/tmp/another-preparation'}}})
                    panel.refresh_model_inventory()
                    await pilot.pause()
                    assert state.value == '/tmp/explicit-unsaved-state'
                    labels = [str(label.render()) for label in app.query(Label)]
                    assert any('Concurrent requests' in label for label in labels)
                    assert any('Speculative decoding' in label for label in labels)
                    assert not any('Target only' in label or 'Bundled draft' in label for label in labels)
                    app.save_screenshot('/tmp/strix-server-controls.svg')
    asyncio.run(check())


def test_models_panel_exposes_pinned_paths_and_only_qwen_preparation():
    models = load_models()
    qwen = next(model for model in models if model.family.startswith('qwen'))
    deep = next(model for model in models if model.family.startswith('deepseek'))
    class TestApp(App):
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield StrixModelPanel(load_model_catalog().backends['strix'], id='models')
    async def check():
        with patch('ai_toolbox_cockpit.backends.strix.models.detect_container_engines', return_value=[ContainerEngine.PODMAN]):
            app = TestApp()
            async with app.run_test(size=(150, 54)) as pilot:
                await pilot.pause()
                select = app.query_one('#strix-download-model', SearchableSelect)
                select.value = qwen.id
                await pilot.pause()
                assert app.query_one('#strix-qwen-preparation').display
                assert app.query_one('#strix-prep-image', SearchableSelect).value == 'strix-halo-engine-lab-rocm-10-1'
                assert not app.query_one('#strix-model-prepare', Button).disabled
                assert '00001-of-00004' in app.query_one('#strix-prep-source', Input).value
                assert app.query_one('#strix-model-draft-row').display
                assert not app.query_one('#strix-model-dense-row').display
                app.save_screenshot('/tmp/strix-model-controls.svg')
                select.value = deep.id
                await pilot.pause()
                assert not app.query_one('#strix-qwen-preparation').display
                assert app.query_one('#strix-model-draft-row').display
                assert app.query_one('#strix-model-main-row').display
    asyncio.run(check())


def test_full_app_strix_panels_fit_and_support_keyboard_at_normal_terminal_sizes(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    from contextlib import ExitStack
    from ai_toolbox_cockpit.app import AiToolboxCockpitApp
    from textual.widgets import TabbedContent

    async def check():
        for width, height in ((120, 40), (80, 24)):
            with ExitStack() as stack:
                for target in (
                    'ai_toolbox_cockpit.views.toolboxes.ToolboxesView.refresh_installed',
                    'ai_toolbox_cockpit.app.AiToolboxCockpitApp.check_application_update',
                ):
                    stack.enter_context(patch(target))
                stack.enter_context(patch('ai_toolbox_cockpit.app.available_update', return_value=None))
                stack.enter_context(patch('ai_toolbox_cockpit.app.load_active_platform', return_value='strix-halo'))
                stack.enter_context(patch('ai_toolbox_cockpit.backends.ds4.server.scan_local_models', return_value=[]))
                for target in ('server', 'models'):
                    stack.enter_context(patch(f'ai_toolbox_cockpit.backends.strix.{target}.detect_container_engines',
                                             return_value=[ContainerEngine.PODMAN]))
                app = AiToolboxCockpitApp()
                async with app.run_test(size=(width, height)) as pilot:
                    app.query_one(TabbedContent).active = 'tab-servers'
                    app.query_one('#server-backend-select', SearchableSelect).value = 'strix'
                    await pilot.pause()
                    panel = app.query_one('#server-panel-strix')
                    assert app.query_one('#strix-image', SearchableSelect).value
                    qwen = next(m for m in load_models() if m.family.startswith('qwen'))
                    app.query_one('#strix-model', SearchableSelect).value = qwen.id
                    await pilot.pause()
                    assert app.query_one('#strix-uma-budget-row').display
                    assert app.query_one('#strix-uma-budget-label', Label).region.y == app.query_one('#strix-uma-budget', Input).region.y
                    for control in panel.query('Input, SearchableSelect, Button'):
                        if control.display and control.region.width:
                            assert 0 <= control.region.x < control.region.right <= width, (control.id, control.region)
                    label = app.query_one('#strix-engine-label', Label)
                    control = app.query_one('#strix-engine', SearchableSelect)
                    assert label.region.y == control.region.y
                    assert control.region.height == 1
                    app.save_screenshot(f'/tmp/strix-full-server-{width}.svg')
                    budget = app.query_one('#strix-uma-budget', Input)
                    budget.focus()
                    await pilot.pause()
                    assert 0 <= budget.region.y < budget.region.bottom <= height - 1
                    app.save_screenshot(f'/tmp/strix-uma-field-{width}.svg')
                    app.query_one('#strix-context', Input).focus()
                    await pilot.press('home', 'shift+end', *'2097153')
                    await pilot.press('tab')
                    await pilot.pause()
                    assert app.query_one('#strix-context', Input).value == '2097153'
                    assert app.focused.id == 'strix-concurrency'
                    # Focus traversal scrolls the form and reaches its primary action.
                    for _ in range(22):
                        if app.focused.id == 'strix-start':
                            break
                        await pilot.press('tab')
                    assert app.focused.id == 'strix-start'
                    assert app.focused.region.bottom <= height - 1
                    app.save_screenshot(f'/tmp/strix-full-server-bottom-{width}.svg')
                    await pilot.click('#--content-tab-tab-models')
                    await pilot.pause()
                    assert app.query_one(TabbedContent).active == 'tab-models'
                    app.query_one('#model-backend-select', SearchableSelect).value = 'strix'
                    await pilot.pause()
                    models = app.query_one('#model-panel-strix')
                    qwen = next(m for m in load_models() if m.family.startswith('qwen'))
                    model = app.query_one('#strix-download-model', SearchableSelect)
                    model.value = qwen.id
                    await pilot.pause()
                    main = app.query_one('#strix-model-main', Input)
                    root = app.query_one('#strix-model-directory', Input)
                    root.value = '/tmp/strix-ui-models'
                    await pilot.pause()
                    assert main.value.startswith('/tmp/strix-ui-models/')
                    assert app.query_one('#strix-prep-source', Input).value.startswith('/tmp/strix-ui-models/')
                    explicit = '/tmp/existing weights/very long path/Qwen3.8-Flash-Next-canonical.gguf'
                    main.value = explicit
                    other = next(m for m in load_models() if m.family.startswith('deepseek'))
                    model.value = other.id
                    await pilot.pause()
                    model.value = qwen.id
                    await pilot.pause()
                    assert main.value == explicit
                    for control in models.query('Input, SearchableSelect, Button'):
                        if control.display and control.region.width:
                            assert 0 <= control.region.x < control.region.right <= width, (control.id, control.region)
                    models.query_one('VerticalScroll').scroll_home(animate=False)
                    await pilot.pause()
                    app.save_screenshot(f'/tmp/strix-full-models-{width}.svg')
                    app.query_one('#strix-prep-source', Input).focus()
                    await pilot.pause(0.4)
                    await pilot.press('tab')
                    await pilot.pause(0.4)
                    app.save_screenshot(f'/tmp/strix-full-preparation-{width}.svg')
                    assert app.focused.region.bottom <= height - 1
    asyncio.run(check())


def test_fresh_profiles_enable_native_speculation_and_keep_author_draft_defaults():
    models = load_models()
    class TestApp(App):
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield StrixServerPanel(id='panel')
    async def check():
        with patch('ai_toolbox_cockpit.backends.strix.server.detect_container_engines', return_value=[ContainerEngine.PODMAN]):
            app = TestApp()
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                selector = app.query_one('#strix-model', SearchableSelect)
                for model in models:
                    selector.value = model.id
                    await pilot.pause()
                    deep = model.family.startswith('deepseek-')
                    assert app.query_one('#strix-speculation', SearchableSelect).value == ('dspark' if deep else 'mtp')
                    drafts = app.query_one('#strix-draft-tokens', Input)
                    assert drafts.value == '' and not drafts.disabled
                    hint = 'Adaptive, up to 5' if deep else ('7 (HTTP)' if model.family.startswith('qwen') else 'Adaptive, up to 3')
                    assert drafts.placeholder == hint
                    assert app.query_one('#strix-context', Input).value == str(model.tested_context or model.serving_context)
                    assert app.query_one('#strix-concurrency', Input).value == ''
    asyncio.run(check())


def test_qwen_uma_budget_persists_after_save_and_app_restart(tmp_path):
    from contextlib import nullcontext
    from ai_toolbox_cockpit.settings import get_backend_settings
    qwen = next(m for m in load_models() if m.family.startswith('qwen'))
    save_backend_settings('strix', {'model': qwen.id, 'model_settings': {}})
    class TestApp(App):
        active_platform_id = 'strix-halo'
        toolbox_catalog = load_toolbox_catalog()
        def compose(self):
            yield StrixServerPanel(id='panel')
    async def check():
        with patch('ai_toolbox_cockpit.backends.strix.server.detect_container_engines', return_value=[ContainerEngine.PODMAN]):
            app = TestApp()
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                panel = app.query_one('#panel')
                app.query_one('#strix-uma-budget', Input).value = '160'
                panel._stash()
                panel._pending_command = ['podman']
                panel._pending_state = tmp_path
                with patch.object(app, 'suspend', return_value=nullcontext()), patch('ai_toolbox_cockpit.backends.strix.server.run_native_server') as native:
                    panel._confirmed(True)
                    native.assert_called_once_with(['podman'], tmp_path)
                assert get_backend_settings('strix')['model_settings'][qwen.id]['uma-budget'] == '160'
            app = TestApp()
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                assert app.query_one('#strix-uma-budget', Input).value == '160'
                app.query_one('#panel').refresh_model_inventory()
                await pilot.pause()
                assert app.query_one('#strix-uma-budget', Input).value == '160'
    asyncio.run(check())
