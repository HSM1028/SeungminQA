using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace SeungminQA.Pilot.Adapters;

public record DocFile(string Path, string Title)
{
    public string Name => System.IO.Path.GetFileName(Path);
    public override string ToString() => $"{Title}  · {Name}";
}
public record GameRunSummary(string Directory, string Scenario, string Status, DateTime Started, string Detail)
{
    public override string ToString() => $"{Started:MM-dd HH:mm}  {Scenario}  · {Status}";
}

/// <summary>Real-game scenario run in a separate Python process (qa/qwen-player/runner.py). The Studio only starts it, writes stop files and reads its evidence.</summary>
public sealed class GameRunSession
{
    public const string LmStudioModelKey = "qwen3.5-4b";
    public string RunDirectory { get; }
    public Process Process { get; }
    public bool Running => !Process.HasExited;
    private long eventsOffset;

    public static string Workspace => workspace.Value;
    private static readonly Lazy<string> workspace = new(() =>
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
            if (File.Exists(System.IO.Path.Combine(dir.FullName, "qa", "qwen-player", "runner.py"))) return dir.FullName;
        throw new DirectoryNotFoundException("qa/qwen-player/runner.py를 찾지 못했습니다. 프로토타입 폴더 안의 실행 파일을 사용하세요.");
    });
    public static string Folder(string kind) { var path = System.IO.Path.Combine(Workspace, "qa", kind); Directory.CreateDirectory(path); return path; }
    public static string RunsFolder => System.IO.Path.Combine(Workspace, "artifacts", "runs");

    public static DocFile[] Documents(string kind) => Directory.EnumerateFiles(Folder(kind), "*.json").OrderBy(p => p, StringComparer.OrdinalIgnoreCase).Select(p => new DocFile(p, TitleOf(p))).ToArray();
    private static string TitleOf(string path)
    {
        try { return JsonNode.Parse(File.ReadAllText(path))?["name"]?.GetValue<string>() ?? System.IO.Path.GetFileNameWithoutExtension(path); }
        catch (Exception ex) when (ex is JsonException or IOException or InvalidOperationException) { return System.IO.Path.GetFileNameWithoutExtension(path) + " (읽기 오류)"; }
    }

    public bool IsParty { get; }
    public static GameRunSession Solo(DocFile target, DocFile profile, DocFile scenario, string model, string api, bool attach)
    {
        var args = new List<string> { "run", "--target", target.Path, "--profile", profile.Path, "--scenario", scenario.Path };
        if (attach) args.Add("--attach");
        return new(scenario.Path, args, model, api, party: false);
    }
    /// <summary>Up to four tiled game windows on this PC, driven in turns (runner.py party).</summary>
    public static GameRunSession Party(DocFile party, string model, string api) => new(party.Path, ["party", "--party", party.Path], model, api, party: true);
    private GameRunSession(string document, List<string> args, string model, string api, bool party)
    {
        Directory.CreateDirectory(RunsFolder); IsParty = party;
        RunDirectory = System.IO.Path.Combine(RunsFolder, DateTime.Now.ToString("yyyyMMdd-HHmmss") + "-" + System.IO.Path.GetFileNameWithoutExtension(document));
        args.InsertRange(1, ["--run", RunDirectory]); args.AddRange(["--model", model, "--api", api]);
        Process = Process.Start(Python(args, redirect: true)) ?? throw new IOException("Python 실행기를 시작하지 못했습니다.");
        var log = RunDirectory + ".process.log"; var gate = new object();
        void Write(string? line) { if (line is not null) lock (gate) File.AppendAllText(log, line + Environment.NewLine); }
        Process.OutputDataReceived += (_, e) => Write(e.Data); Process.ErrorDataReceived += (_, e) => Write(e.Data);
        Process.BeginOutputReadLine(); Process.BeginErrorReadLine();
    }
    private static ProcessStartInfo Python(IEnumerable<string> args, bool redirect)
    {
        var start = new ProcessStartInfo("python") { WorkingDirectory = Workspace, UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = redirect, RedirectStandardError = redirect };
        foreach (var arg in new[] { "-X", "utf8", System.IO.Path.Combine(Workspace, "qa", "qwen-player", "runner.py") }.Concat(args)) start.ArgumentList.Add(arg);
        start.Environment["PYTHONIOENCODING"] = "utf-8";
        return start;
    }
    public static async Task<(int Code, string Output)> RunnerAsync(IEnumerable<string> args, TimeSpan timeout)
    {
        using var process = Process.Start(Python(args, redirect: true)) ?? throw new IOException("Python 실행기를 시작하지 못했습니다.");
        var output = process.StandardOutput.ReadToEndAsync(); var error = process.StandardError.ReadToEndAsync();
        using var deadline = new CancellationTokenSource(timeout);
        try { await process.WaitForExitAsync(deadline.Token); }
        catch (OperationCanceledException) { process.Kill(true); throw new TimeoutException("실행기 응답 시간이 초과되었습니다."); }
        return (process.ExitCode, (await output) + (await error));
    }
    public static async Task<string> LoadModelAsync(string model, string api)
    {
        var lms = System.IO.Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".lmstudio", "bin", "lms.exe");
        if (!File.Exists(lms)) throw new FileNotFoundException("LM Studio CLI(lms.exe)를 찾지 못했습니다.", lms);
        var port = new Uri(api).Port; var lines = new List<string>();
        foreach (var args in new[] { new[] { "server", "start", "--port", port.ToString(), "--bind", "127.0.0.1" },
                     new[] { "load", LmStudioModelKey, "--gpu", "max", "--context-length", "8192", "--parallel", "1", "--ttl", "3600", "--identifier", model, "--yes" } })
        {
            var start = new ProcessStartInfo(lms) { UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true, RedirectStandardError = true };
            foreach (var arg in args) start.ArgumentList.Add(arg);
            using var process = Process.Start(start)!; var text = await process.StandardOutput.ReadToEndAsync() + await process.StandardError.ReadToEndAsync();
            await process.WaitForExitAsync();
            lines.Add($"lms {args[0]} → {(process.ExitCode == 0 ? "OK" : "실패 " + process.ExitCode)}");
            if (process.ExitCode != 0) { lines.Add(text.Trim().Split('\n').LastOrDefault() ?? ""); break; }
        }
        return string.Join("\n", lines);
    }

    public void Stop()
    {
        File.WriteAllText(RunDirectory + ".stop", "Studio stop");
        if (!Directory.Exists(RunDirectory)) return;
        File.WriteAllText(System.IO.Path.Combine(RunDirectory, "stop.request"), "Studio stop");
        if (File.Exists(System.IO.Path.Combine(RunDirectory, "binding.json"))) File.WriteAllText(System.IO.Path.Combine(RunDirectory, "binding.json.stop"), "Studio stop");
    }
    /// <summary>Events appended to events.jsonl since the last call.</summary>
    public List<JsonObject> ReadNewEvents()
    {
        var file = System.IO.Path.Combine(RunDirectory, "events.jsonl"); var result = new List<JsonObject>();
        if (!File.Exists(file)) return result;
        using var stream = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        if (stream.Length <= eventsOffset) return result;
        stream.Seek(eventsOffset, SeekOrigin.Begin); using var reader = new StreamReader(stream);
        var text = reader.ReadToEnd(); var complete = text.LastIndexOf('\n');
        if (complete < 0) return result;
        eventsOffset += System.Text.Encoding.UTF8.GetByteCount(text[..(complete + 1)]);
        foreach (var line in text[..complete].Split('\n', StringSplitOptions.RemoveEmptyEntries))
            try { if (JsonNode.Parse(line) is JsonObject o) result.Add(o); } catch (JsonException) { }
        return result;
    }
    /// <summary>Newest screen of any player (solo: frames/, party: role/frames/).</summary>
    public string? LatestFrame()
    {
        if (!Directory.Exists(RunDirectory)) return null;
        var folders = IsParty ? Directory.EnumerateDirectories(RunDirectory).Select(d => System.IO.Path.Combine(d, "frames")) : [System.IO.Path.Combine(RunDirectory, "frames")];
        return folders.Where(Directory.Exists).SelectMany(Directory.EnumerateFiles).Where(f => f.EndsWith(".png") || f.EndsWith(".jpg"))
            .Select(f => new FileInfo(f)).OrderBy(f => f.LastWriteTimeUtc).LastOrDefault()?.FullName;
    }
    public static GameRunSummary[] History()
    {
        if (!Directory.Exists(RunsFolder)) return [];
        return Directory.EnumerateDirectories(RunsFolder).OrderByDescending(d => d, StringComparer.Ordinal).Select(d =>
        {
            var started = Directory.GetCreationTime(d); var name = System.IO.Path.GetFileName(d); string status = "진행 중 또는 미완료", scenario = name, detail = "";
            try
            {
                var file = System.IO.Path.Combine(d, "result.json");
                if (File.Exists(file) && JsonNode.Parse(File.ReadAllText(file)) is JsonObject r)
                {
                    status = r["status"]?.ToString() ?? status; scenario = r["scenario"]?.ToString() ?? scenario;
                    var steps = (r["steps"] as JsonArray ?? []).OfType<JsonObject>().Select((s, i) => $"{i + 1:00} {s["title"]} · {s["status"]} · {s["seconds"]}s · 마지막 상태 {s["lastState"]}");
                    detail = string.Join("\n", steps) + (r["error"] is JsonNode e && e.GetValueKind() == JsonValueKind.String ? "\n오류: " + e : "") + (r["stoppedAt"] is JsonNode stop && stop.GetValueKind() == JsonValueKind.String ? "\n중단 지점: " + stop : "");
                }
            }
            catch (Exception ex) when (ex is JsonException or IOException) { detail = "result.json 읽기 오류: " + ex.Message; }
            return new GameRunSummary(d, scenario, status, started, detail);
        }).ToArray();
    }
}
