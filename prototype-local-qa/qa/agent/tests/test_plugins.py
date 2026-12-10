"""Unit tests for agent.plugins (Pillar 1 core-game plugin boundary)."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from agent.bt.registry import Registry, Status
from agent.contracts import Blackboard, null_emit
from agent.plugins import (
    DEFAULT_REGISTRY,
    GamePlugin,
    PluginMonitor,
    PluginRegistry,
    default_plugin_registry,
)


def _card(data: dict) -> SimpleNamespace:
    return SimpleNamespace(data=data, game=data.get('game'))


class _DummyMonitor:
    def __init__(self, tag: str, emit, bb: Blackboard) -> None:
        self.tag = tag
        self.emit = emit
        self.bb = bb
        self.ticks = 0

    def update(self, snap, now_ns: int, bb: Blackboard) -> None:
        self.ticks += 1
        bb.set(f'mon_{self.tag}', now_ns)

    def stats(self) -> dict:
        return {'tag': self.tag, 'ticks': self.ticks}


class _MinimalMonitor:
    """Monitor without optional stats() method."""

    def update(self, snap, now_ns: int, bb: Blackboard) -> None:
        bb.set('minimal_seen', True)


class GamePluginDescriptorTest(unittest.TestCase):
    def test_rejects_empty_or_whitespace_name(self) -> None:
        for bad in ('', '   ', 123, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    GamePlugin(name=bad)  # type: ignore[arg-type]

    def test_rejects_non_callable_hook(self) -> None:
        with self.assertRaises(TypeError):
            GamePlugin(name='bad_hook', register_leaves='not_callable')  # type: ignore[arg-type]

    def test_descriptor_is_immutable(self) -> None:
        p = GamePlugin(name='immutable')
        with self.assertRaises(AttributeError):
            p.name = 'other'  # type: ignore[misc]


class PluginRegistryLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = PluginRegistry()

    def test_register_get_names_unregister(self) -> None:
        p1 = GamePlugin(name='alpha')
        p2 = GamePlugin(name='beta')
        self.assertIs(self.reg.register(p1), p1)
        self.assertIs(self.reg.register(p2), p2)
        self.assertIs(self.reg.get('alpha'), p1)
        self.assertIs(self.reg.get('beta'), p2)
        self.assertIsNone(self.reg.get('missing'))
        self.assertIsNone(self.reg.get(123))
        self.assertEqual(self.reg.names(), ['alpha', 'beta'])

        removed = self.reg.unregister('alpha')
        self.assertIs(removed, p1)
        self.assertIsNone(self.reg.get('alpha'))
        self.assertIsNone(self.reg.unregister('alpha'))
        self.assertEqual(self.reg.names(), ['beta'])

    def test_duplicate_registration_rejected_and_reregister_allowed_after_unregister(self) -> None:
        p1 = GamePlugin(name='dup')
        self.reg.register(p1)
        with self.assertRaises(ValueError):
            self.reg.register(GamePlugin(name='dup'))
        self.reg.unregister('dup')
        p2 = GamePlugin(name='dup')
        self.reg.register(p2)
        self.assertIs(self.reg.get('dup'), p2)

    def test_register_rejects_non_plugin(self) -> None:
        with self.assertRaises(TypeError):
            self.reg.register({'name': 'raw'})  # type: ignore[arg-type]


class PluginResolutionAndValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = PluginRegistry()
        self.p_explicit = GamePlugin(
            name='explicit_one',
            validate_card=lambda d: ['missing foo'] if 'foo' not in d else [],
        )
        self.p_auto = GamePlugin(
            name='auto_nav',
            match=lambda card: bool(card.data.get('enable_auto')),
            validate_card=lambda d: ['bad threshold'] if d.get('threshold', 1) <= 0 else [],
        )
        self.p_both = GamePlugin(
            name='dual',
            match=lambda card: card.data.get('mode') == 'dual',
        )
        self.reg.register(self.p_explicit)
        self.reg.register(self.p_auto)
        self.reg.register(self.p_both)

    def test_for_card_explicit_auto_and_dedup(self) -> None:
        card = _card({
            'game': 'demo',
            'plugins': ['explicit_one', 'dual', 'explicit_one'],
            'enable_auto': True,
            'mode': 'dual',
        })
        resolved = self.reg.for_card(card)
        self.assertEqual([p.name for p in resolved], ['explicit_one', 'dual', 'auto_nav'])

    def test_for_card_accepts_raw_dict_card(self) -> None:
        resolved = self.reg.for_card({'plugins': ['explicit_one']})
        self.assertEqual([p.name for p in resolved], ['explicit_one'])

    def test_for_card_raises_on_unknown_or_bad_plugins_field(self) -> None:
        with self.assertRaises(KeyError):
            self.reg.for_card(_card({'plugins': ['ghost']}))
        with self.assertRaises(TypeError):
            self.reg.for_card(_card({'plugins': 'explicit_one'}))
        with self.assertRaises(ValueError):
            self.reg.for_card(_card({'plugins': ['']}))

    def test_validate_card_structural_and_plugin_hooks(self) -> None:
        self.assertEqual(self.reg.validate_card({'game': 'plain'}), [])
        self.assertTrue(self.reg.validate_card('not_a_dict'))

        bad_type = self.reg.validate_card({'plugins': 'oops'})
        self.assertEqual(len(bad_type), 1)

        errs = self.reg.validate_card({
            'plugins': ['explicit_one', 'explicit_one', '', 'unknown_x'],
            'enable_auto': True,
            'threshold': 0,
        })
        self.assertTrue(any('duplicate' in e for e in errs))
        self.assertTrue(any('non-empty string' in e for e in errs))
        self.assertTrue(any('unknown plugin' in e for e in errs))
        self.assertIn('missing foo', errs)
        self.assertIn('bad threshold', errs)

        ok = self.reg.validate_card({
            'plugins': ['explicit_one'],
            'foo': 1,
            'enable_auto': True,
            'threshold': 5,
        })
        self.assertEqual(ok, [])


class PluginCompositionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = PluginRegistry()

        def reg_leaves_a(bt_reg: Registry) -> None:
            @bt_reg.condition('cond_a', params=())
            def cond_a(ctx):
                return True

            @bt_reg.action('act_a', instant=True, params=())
            def act_a(ctx):
                return Status.SUCCESS

        def reg_leaves_b(bt_reg: Registry) -> None:
            @bt_reg.condition('cond_b', params=('limit',))
            def cond_b(ctx, limit):
                return limit > 0

        self.sig_a = lambda img: {'sig_a': 1.0}
        self.sig_b = lambda img: {'sig_b': 2.0}

        self.reg.register(GamePlugin(
            name='plug_a',
            register_leaves=reg_leaves_a,
            build_library=lambda card: {'tree_a': {'type': 'Action', 'name': 'act_a'}},
            build_signals=lambda card: [self.sig_a],
            build_monitors=lambda card, emit, bb: [_DummyMonitor('a', emit, bb)],
        ))
        self.reg.register(GamePlugin(
            name='plug_b',
            register_leaves=reg_leaves_b,
            build_library=lambda card: {'tree_b': {'type': 'Condition', 'name': 'cond_b'}},
            build_signals=lambda card: [self.sig_b],
            build_monitors=lambda card, emit, bb: [_MinimalMonitor()],
            match=lambda card: bool(card.data.get('use_b')),
        ))
        self.reg.register(GamePlugin(
            name='plug_inactive',
            register_leaves=lambda bt_reg: bt_reg.register_condition('cond_inactive', lambda ctx: False, params=()),
            build_library=lambda card: {'tree_inactive': {'type': 'Condition', 'name': 'cond_inactive'}},
            build_signals=lambda card: [lambda img: {'inactive': 1}],
        ))

    def test_apply_leaves_library_signals_monitors(self) -> None:
        card = _card({'plugins': ['plug_a'], 'use_b': True})

        bt_reg = Registry()
        applied = self.reg.apply_leaves(card, bt_reg)
        self.assertEqual(applied, ['plug_a', 'plug_b'])
        self.assertIsNotNone(bt_reg.get_condition('cond_a'))
        self.assertIsNotNone(bt_reg.get_action('act_a'))
        self.assertIsNotNone(bt_reg.get_condition('cond_b'))
        self.assertIsNone(bt_reg.get_condition('cond_inactive'))

        lib = self.reg.collect_library(card)
        self.assertEqual(set(lib.keys()), {'tree_a', 'tree_b'})

        sigs = self.reg.collect_signals(card)
        self.assertEqual(sigs, [self.sig_a, self.sig_b])

        bb = Blackboard()
        mons = self.reg.collect_monitors(card, null_emit, bb)
        self.assertEqual(len(mons), 2)
        for m in mons:
            self.assertIsInstance(m, PluginMonitor)
            m.update(bb.snapshot(), 42, bb)
        self.assertEqual(bb.get('mon_a'), 42)
        self.assertTrue(bb.get('minimal_seen'))
        self.assertEqual(mons[0].stats(), {'tag': 'a', 'ticks': 1})

    def test_duplicate_subtree_name_raises(self) -> None:
        self.reg.register(GamePlugin(
            name='collider',
            build_library=lambda card: {'tree_a': {'type': 'Action', 'name': 'other'}},
        ))
        card = _card({'plugins': ['plug_a', 'collider']})
        with self.assertRaises(ValueError):
            self.reg.collect_library(card)

    def test_invalid_hook_return_types_raise(self) -> None:
        self.reg.register(GamePlugin(
            name='bad_lib',
            build_library=lambda card: ['not_a_dict'],  # type: ignore[return-value]
        ))
        self.reg.register(GamePlugin(
            name='bad_sig',
            build_signals=lambda card: ['not_callable'],  # type: ignore[list-item]
        ))
        self.reg.register(GamePlugin(
            name='bad_mon',
            build_monitors=lambda card, emit, bb: [object()],
        ))
        with self.assertRaises(TypeError):
            self.reg.collect_library(_card({'plugins': ['bad_lib']}))
        with self.assertRaises(TypeError):
            self.reg.collect_signals(_card({'plugins': ['bad_sig']}))
        with self.assertRaises(TypeError):
            self.reg.collect_monitors(_card({'plugins': ['bad_mon']}), null_emit, Blackboard())


class PluginRegistryIsolationTest(unittest.TestCase):
    def test_isolated_registries_and_default_singleton(self) -> None:
        r1 = PluginRegistry()
        r2 = PluginRegistry()
        r1.register(GamePlugin(name='only_in_r1'))
        self.assertIsNotNone(r1.get('only_in_r1'))
        self.assertIsNone(r2.get('only_in_r1'))
        self.assertIsNone(default_plugin_registry().get('only_in_r1'))
        self.assertIs(default_plugin_registry(), DEFAULT_REGISTRY)


if __name__ == '__main__':
    unittest.main()
