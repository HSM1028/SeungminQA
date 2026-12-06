"""다중 세이브포인트 QA 스위트 실행기(suite.py) 단위 테스트."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.runtime.suite import (
    SavepointCase,
    SuiteSpec,
    compute_c3_metrics,
    incident_signature,
    render_suite_report,
    run_suite,
)


def _sample_spec_dict() -> dict:
    return {
        'suite_name': 'unload-basecamp-smoke',
        'game': 'unload',
        'savepoints': [
            {
                'id': 'sp-crash',
                'label': 'Truck Bay Spawn',
                'seconds': 120,
                'driver': 'bt',
                'probe': True,
                'slm': False,
                'note': 'Simulates runner exception',
                'tags': ['basecamp', 'probe'],
            },
            {
                'id': 'sp-stuck',
                'label': 'Doorway Corridor',
                'seconds': 120,
                'driver': 'bt',
                'probe': True,
                'slm': True,
                'pre_macro': [{'tap': 'w', 'ms': 100}],
                'tags': ['corridor', 'door_wedge'],
            },
            {
                'id': 'sp-ok-1',
                'label': 'Cargo Dock',
                'seconds': 180,
                'driver': 'bt',
                'probe': True,
                'slm': True,
                'tags': ['cargo', 'drop_pickup_spam'],
            },
            {
                'id': 'sp-ok-2',
                'label': 'Main Hall',
                'seconds': 180,
                'driver': 'bt',
                'probe': False,
                'slm': True,
                'tags': ['roam'],
            },
        ],
    }


class TestSuiteSpec(unittest.TestCase):
    def test_load_and_roundtrip(self) -> None:
        raw = _sample_spec_dict()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'suite.json'
            p.write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8')
            loaded = SuiteSpec.load(p)
        self.assertEqual(loaded.suite_name, 'unload-basecamp-smoke')
        self.assertEqual(loaded.game, 'unload')
        self.assertEqual(len(loaded.savepoints), 4)
        self.assertEqual(loaded.savepoints[1].pre_macro, [{'tap': 'w', 'ms': 100}])
        self.assertEqual(loaded.savepoints[0].tags, ['basecamp', 'probe'])
        rt = SuiteSpec.from_dict(loaded.to_dict())
        self.assertEqual(rt.to_dict(), loaded.to_dict())

    def test_invalid_spec_raises(self) -> None:
        with self.assertRaises(ValueError):
            SuiteSpec.from_dict({'suite_name': '', 'game': 'unload', 'savepoints': []})
        with self.assertRaises(ValueError):
            SavepointCase.from_dict({'id': ''})


class TestC3Metrics(unittest.TestCase):
    def test_normal_reviews(self) -> None:
        reviews = [
            {'incident_id': 'inc-1', 'verdict': 'tp', 'review_s': 30.0},
            {'incident_id': 'inc-2', 'verdict': 'tp', 'review_s': 45.0},
            {'incident_id': 'inc-3', 'verdict': 'fp', 'review_s': 15.0},
            {'incident_id': 'inc-4', 'verdict': 'unsure', 'review_s': 90.0},
        ]
        m = compute_c3_metrics(reviews)
        self.assertEqual(m['reviewed_count'], 4)
        self.assertEqual(m['tp'], 2)
        self.assertEqual(m['fp'], 1)
        self.assertEqual(m['unsure'], 1)
        self.assertAlmostEqual(m['precision'], 2 / 3)
        self.assertAlmostEqual(m['mean_review_s'], 45.0)
        self.assertAlmostEqual(m['median_review_s'], 37.5)
        self.assertAlmostEqual(m['estimated_minutes_per_10_incidents'], 7.5)

    def test_empty_and_unsure_only_no_div_zero(self) -> None:
        empty = compute_c3_metrics([])
        self.assertEqual(empty['reviewed_count'], 0)
        self.assertIsNone(empty['precision'])
        self.assertIsNone(empty['mean_review_s'])
        self.assertIsNone(empty['median_review_s'])
        self.assertIsNone(empty['estimated_minutes_per_10_incidents'])

        unsure_only = compute_c3_metrics([{'incident_id': 'i1', 'verdict': 'unsure', 'review_s': 20.0}])
        self.assertEqual(unsure_only['reviewed_count'], 1)
        self.assertIsNone(unsure_only['precision'])
        self.assertAlmostEqual(unsure_only['mean_review_s'], 20.0)
        self.assertAlmostEqual(unsure_only['median_review_s'], 20.0)
        self.assertAlmostEqual(unsure_only['estimated_minutes_per_10_incidents'], 200.0 / 60.0)


class TestRunSuite(unittest.TestCase):
    def test_isolation_aggregation_and_outputs(self) -> None:
        executed: list[str] = []

        def fake_runner(case: SavepointCase) -> dict:
            executed.append(case.id)
            if case.id == 'sp-crash':
                raise RuntimeError('Access violation in render loop')
            if case.id == 'sp-stuck':
                return {
                    'end_reason': 'stuck',
                    'unattended_s': 45.5,
                    'operator_interventions': 1,
                    'forbidden_entries': 0,
                    'incidents': [
                        {'id': 'inc-stuck-1', 'kind': 'terrain_stuck', 'severity': 'S2', 'state': 'gameplay'},
                    ],
                }
            if case.id == 'sp-ok-1':
                return {
                    'end_reason': 'done',
                    'unattended_s': 180.0,
                    'operator_interventions': 0,
                    'forbidden_entries': 0,
                    'incidents': [
                        # 같은 시그니처(terrain_stuck|S2|gameplay) 중복 발생 + 새 S3 결함
                        {'id': 'inc-stuck-2', 'kind': 'terrain_stuck', 'severity': 'S2', 'state': 'gameplay'},
                        {'id': 'inc-hitch-1', 'kind': 'frame_hitch', 'severity': 'S3', 'state': 'gameplay'},
                    ],
                }
            return {
                'end_reason': 'done',
                'unattended_s': 180.0,
                'operator_interventions': 0,
                'forbidden_entries': 1,
                'incidents': [],
            }

        reviews = [
            {'incident_id': 'sp-crash-crash', 'verdict': 'tp', 'review_s': 24.0},
            {'incident_id': 'inc-stuck-1', 'verdict': 'tp', 'review_s': 36.0},
            {'incident_id': 'inc-hitch-1', 'verdict': 'fp', 'review_s': 12.0},
        ]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / 'out'
            summary = run_suite(_sample_spec_dict(), fake_runner, out_dir, reviews=reviews)

            # 격리: 앞의 크래시·끼임 이후에도 모든 세이브포인트가 끝까지 실행된다
            self.assertEqual(executed, ['sp-crash', 'sp-stuck', 'sp-ok-1', 'sp-ok-2'])
            self.assertEqual(summary.total_savepoints, 4)
            self.assertEqual(summary.completed_savepoints, 2)
            self.assertEqual(summary.failed_savepoints, 2)
            self.assertAlmostEqual(summary.coverage_ratio, 0.5)

            # C1 집계
            self.assertAlmostEqual(summary.total_unattended_s, 405.5)
            self.assertEqual(summary.operator_interventions, 1)
            self.assertEqual(summary.forbidden_entries, 1)

            # C2 집계 (runner_crash S1 1건 + terrain_stuck S2 2건 + frame_hitch S3 1건 = 총 4건, 고유 3개)
            self.assertEqual(summary.total_incidents, 4)
            self.assertEqual(summary.severity_breakdown, {'S1': 1, 'S2': 2, 'S3': 1, 'S4': 0})
            self.assertEqual(
                summary.unique_incident_signatures,
                sorted(['runner_crash|S1', 'terrain_stuck|S2|gameplay', 'frame_hitch|S3|gameplay']),
            )

            # C3 집계
            self.assertEqual(summary.c3_metrics['reviewed_count'], 3)
            self.assertAlmostEqual(summary.c3_metrics['precision'], 2 / 3)
            self.assertAlmostEqual(summary.c3_metrics['mean_review_s'], 24.0)
            self.assertAlmostEqual(summary.c3_metrics['median_review_s'], 24.0)
            self.assertAlmostEqual(summary.c3_metrics['estimated_minutes_per_10_incidents'], 4.0)

            # 산출물 파일 확인
            summary_json = out_dir / 'suite_summary.json'
            report_md = out_dir / 'suite_report.md'
            self.assertTrue(summary_json.exists())
            self.assertTrue(report_md.exists())

            parsed = json.loads(summary_json.read_text(encoding='utf-8'))
            self.assertEqual(parsed['suite_name'], 'unload-basecamp-smoke')
            self.assertEqual(parsed['coverage_ratio'], 0.5)
            self.assertEqual(len(parsed['savepoint_results']), 4)

            md = report_md.read_text(encoding='utf-8')
            for marker in ('**C1**', '**C2**', '**C3**', '**C4**', 'sp-crash', 'sp-stuck', 'sp-ok-1', 'sp-ok-2', 'runner_crash|S1'):
                self.assertIn(marker, md)
            self.assertEqual(md, render_suite_report(summary))

    def test_stuck_without_explicit_incident_synthesizes_s2(self) -> None:
        spec = SuiteSpec('stuck-synth', 'l4d2', [SavepointCase('sp-1', label='Safe Room')])

        def stuck_runner(_case: SavepointCase) -> dict:
            return {'end_reason': 'stuck', 'unattended_s': 12.0}

        with tempfile.TemporaryDirectory() as td:
            summary = run_suite(spec, stuck_runner, td)
        self.assertEqual(summary.completed_savepoints, 0)
        self.assertEqual(summary.total_incidents, 1)
        self.assertEqual(summary.severity_breakdown['S2'], 1)
        self.assertEqual(summary.incidents[0]['kind'], 'session_stuck')
        self.assertEqual(incident_signature(summary.incidents[0]), 'session_stuck|S2')


if __name__ == '__main__':
    unittest.main()
