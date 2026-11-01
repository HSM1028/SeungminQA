using System.Security.Cryptography;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Adapters;

public sealed class BuildInspector : IBuildInspector
{
    public Task<BuildDefinition> InspectAsync(string name, string exe, string[] arguments, string logPath, IProgress<string>? progress, CancellationToken token) => Task.Run(async () =>
    {
        if (string.IsNullOrWhiteSpace(name) || !Path.IsPathFullyQualified(exe) || !File.Exists(exe) || !exe.EndsWith(".exe", StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException("이름과 실제 Windows exe 파일을 지정하세요.");
        var path = Path.GetFullPath(exe); var root = Path.GetDirectoryName(path)!;
        if ((File.GetAttributes(root) & FileAttributes.ReparsePoint) != 0) throw new InvalidDataException("링크된 빌드 폴더는 지원하지 않습니다.");
        using (var header = File.OpenRead(path)) if (header.ReadByte() != 'M' || header.ReadByte() != 'Z') throw new InvalidDataException("실행 파일에 Windows PE 헤더가 없습니다.");
        List<BuildFile> files = []; Stack<string> pending = new(); pending.Push(root);
        while (pending.TryPop(out var current))
        {
            foreach (var entry in Directory.EnumerateFileSystemEntries(current))
            {
                token.ThrowIfCancellationRequested(); var attr = File.GetAttributes(entry);
                if ((attr & FileAttributes.ReparsePoint) != 0) throw new InvalidDataException("빌드 안에 reparse point가 있습니다. 일반 폴더로 패키징하세요.");
                if ((attr & FileAttributes.Directory) != 0) { pending.Push(entry); continue; }
                if (files.Count >= 50000) throw new InvalidDataException("파일이 너무 많습니다. 개발 저장소 대신 배포 빌드 폴더를 선택하세요.");
                var before = new FileInfo(entry); long length = before.Length; var modified = before.LastWriteTimeUtc;
                await using var stream = new FileStream(entry, FileMode.Open, FileAccess.Read, FileShare.Read, 65536, true);
                var hash = Convert.ToHexStringLower(await SHA256.HashDataAsync(stream, token));
                before.Refresh(); if (length != before.Length || modified != before.LastWriteTimeUtc) throw new IOException("등록 중 빌드 파일이 변경됐습니다.");
                files.Add(new(Path.GetRelativePath(root, entry).Replace('\\', '/'), length, hash));
                if (files.Count % 20 == 0) progress?.Report($"빌드 지문 계산 중 · {files.Count:N0}개 파일");
            }
        }
        var sorted = files.OrderBy(f => f.RelativePath, StringComparer.Ordinal).ToArray();
        return new BuildDefinition(Documents.Id(), name.Trim(), TargetKind.ExternalBuild, root, path, arguments, logPath,
            Documents.Hash(Documents.Encode(sorted)), sorted, DateTimeOffset.UtcNow);
    }, token);
}
