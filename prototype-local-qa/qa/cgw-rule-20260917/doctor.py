"""Read-only package/environment doctor. No Player launch, desktop input or model inference."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_package(target):
    archive = Path(target['archive'])
    assert archive.stat().st_size == target['archiveBytes'], 'ZIP size mismatch'
    assert sha(archive) == target['archiveSha256'], 'ZIP hash mismatch'
    manifest_path = Path(target['filesManifest'])
    assert sha(manifest_path) == target['filesManifestSha256'], 'Manifest hash mismatch'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    expected = {r['path']: r for r in manifest}
    assert len(expected) == len(manifest) == 491, 'Unexpected or duplicate manifest members'
    root = Path(target['workingDirectory'])
    assert not (os.lstat(root).st_file_attributes & 0x400), 'Linked build root'
    all_entries = list(root.rglob('*'))
    assert not any((os.lstat(p).st_file_attributes & 0x400) != 0 for p in all_entries), 'Linked build entry'
    actual = {p.relative_to(root).as_posix(): p for p in all_entries if p.is_file()}
    assert set(actual) == set(expected), 'Payload member set differs'
    for name, path in actual.items():
        assert path.stat().st_size == expected[name]['bytes'], f'Payload size mismatch: {name}'
        assert sha(path) == expected[name]['sha256'], f'Payload hash mismatch: {name}'
    with zipfile.ZipFile(archive) as z:
        assert len(z.namelist()) == len(expected), 'ZIP duplicate/additional entries'
        assert set(z.namelist()) == set(expected), 'ZIP member set differs'
        assert z.testzip() is None, 'ZIP CRC mismatch'
        for name in z.namelist():
            with z.open(name) as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == expected[name]['sha256'], f'ZIP member hash mismatch: {name}'
    assert (root / 'steam_appid.txt').read_text(encoding='utf-8-sig').strip() == '480', 'App ID differs'
    package = json.loads(Path(target['buildPackage']).read_text(encoding='utf-8-sig'))
    assert package['archiveSha256'] == target['archiveSha256'] and package['sourceHasBuildFix'], 'Provenance mismatch'
    for name, digest in package['sourceFixHashes'].items():
        assert sha(manifest_path.parent / 'source-used' / name) == digest, f'Source-used hash mismatch: {name}'
    return {'status': 'PASS', 'archiveSha256': target['archiveSha256'], 'files': len(expected),
            'zipCrc': 'PASS', 'zipMembersMatchPayload': 'PASS', 'sourceUsedHashes': 'PASS',
            'sourceBase': package['sourceBase'], 'sourceHasBuildFix': True,
            'currentCheckoutIsExactBuildInput': 'NOT_ASSUMED',
            'handOffEvidence': {p.name: sha(p) for p in manifest_path.parent.iterdir() if p.is_file()}}


def environment():
    # Record process presence/session metadata, never Steam account/token values.
    code = r"""
    $ErrorActionPreference = 'Stop'
    $currentSession = (Get-Process -Id $PID).SessionId
    $processes = @(Get-Process steam,CGW_QA,SeungminQA -ErrorAction SilentlyContinue | ForEach-Object {
      [ordered]@{name=$_.ProcessName;pid=$_.Id;sessionId=$_.SessionId;title=$_.MainWindowTitle;windowHandle=$_.MainWindowHandle.ToInt64()}
    })
    $loginHint = $null
    try { $value = (Get-ItemProperty -LiteralPath 'HKCU:\Software\Valve\Steam\ActiveProcess' -Name ActiveUser -ErrorAction Stop).ActiveUser; $loginHint = ($value -ne 0) } catch {}
    [ordered]@{userInteractive=[Environment]::UserInteractive;sessionId=$currentSession;processes=$processes;steamActiveUserNonzeroHint=$loginHint;steamAuthenticated='NOT_VERIFIED';desktopUnlocked='NOT_VERIFIED';inputOwner='UNASSIGNED';gameWindowInputCapture='NOT_RUN'} | ConvertTo-Json -Depth 5 -Compress
    """
    shell = shutil.which('pwsh') or shutil.which('powershell')
    result = subprocess.run([shell, '-NoProfile', '-Command', code], capture_output=True, text=True, encoding='utf-8', timeout=20)
    if result.returncode:
        return {'status': 'UNAVAILABLE', 'error': result.stderr}
    return json.loads(result.stdout)


def model_probe():
    try:
        with urllib.request.urlopen('http://127.0.0.1:1234/v1/models', timeout=3) as response:
            body = json.load(response)
        return {'endpointStatus': 'RESPONDED', 'modelIds': [x.get('id') for x in body.get('data', [])], 'inference': 'NOT_RUN', 'gameObservation': 'UNSUPPORTED'}
    except Exception as ex:
        return {'endpointStatus': 'UNAVAILABLE', 'error': str(ex), 'inference': 'NOT_RUN', 'gameObservation': 'UNSUPPORTED'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file; prior evidence is immutable.')
    config = Path(__file__).parent
    target = json.loads((config / 'target.json').read_text(encoding='utf-8'))
    report = {'checkedAtUtc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'overallGameplayReadiness': 'BLOCKED', 'actualGameplay': 'NOT_RUN',
              'configHashes': {p.name: sha(p) for p in config.glob('*.json')}}
    exit_code = 0
    try:
        report['package'] = verify_package(target)
    except Exception as ex:
        report['package'] = {'status': 'FAIL', 'error': str(ex)}
        exit_code = 1
    report['environment'] = environment()
    report['localModel'] = model_probe()
    report['diskFreeBytes'] = shutil.disk_usage(target['workingDirectory']).free
    report['blockers'] = ['ExternalBuild execution rejected by PilotService and CampaignRunner',
                          'No real game capture/input adapter or observed game-state oracle',
                          'Mouse/Shift/Ctrl/T and compound controls are not supported by current profile',
                          'Input owner, foreground, Steam authentication and save-write isolation not verified',
                          'PlayerPrefs/Steam state protection must be resolved before launch']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    # 0 means inspection completed, not gameplay readiness. Explicit readiness remains BLOCKED.
    return exit_code


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
