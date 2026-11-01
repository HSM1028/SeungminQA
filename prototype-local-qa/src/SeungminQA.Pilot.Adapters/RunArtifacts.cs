using System.Diagnostics;
using System.Net;
using System.Text;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Adapters;

public sealed class RunArtifacts(string root) : IRunArtifacts
{
    public string Begin(RunSpecification specification)
    {
        var folder = Path.Combine(root, "runs", specification.RunId);
        if (Directory.Exists(folder)) throw new IOException("Run 폴더가 이미 존재합니다.");
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "specification.json"), Documents.Encode(specification), new UTF8Encoding(false));
        return folder;
    }
    public Task WriteEventAsync(string directory, StepEvent value, CancellationToken token) =>
        File.AppendAllTextAsync(Path.Combine(directory, "timeline.jsonl"), System.Text.Json.JsonSerializer.Serialize(value, new System.Text.Json.JsonSerializerOptions(Documents.Json) { WriteIndented = false }) + "\n", new UTF8Encoding(false), token);
    public long BytesUsed(string directory) => Directory.EnumerateFiles(directory).Sum(x => new FileInfo(x).Length);
    public async Task<(string? Path, string? Error)> EncodeAsync(string directory, CancellationToken token)
    {
        var frames = Directory.GetFiles(directory, "frame-*.png").Order(StringComparer.Ordinal).ToArray();
        if (frames.Length == 0) return (null, "증거 프레임 없음");
        var concat = string.Join("\n", frames.Select(f => $"file '{Path.GetFileName(f)}'\nduration 0.4"));
        await File.WriteAllTextAsync(Path.Combine(directory, "frames.ffconcat"), concat + "\n", new UTF8Encoding(false), token);
        var output = Path.Combine(directory, "evidence-slideshow.mp4");
        try
        {
            using var process = new Process { StartInfo = new("ffmpeg") { UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = directory, RedirectStandardError = true, RedirectStandardOutput = true } };
            foreach (var arg in new[] { "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "1", "-i", "frames.ffconcat", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-n", "evidence-slideshow.mp4" }) process.StartInfo.ArgumentList.Add(arg);
            process.Start(); var errorTask = process.StandardError.ReadToEndAsync(); var outputTask = process.StandardOutput.ReadToEndAsync();
            try { await process.WaitForExitAsync(token); }
            catch (OperationCanceledException) { if (!process.HasExited) process.Kill(true); await process.WaitForExitAsync(CancellationToken.None); return (null, "인코더 기한 초과"); }
            var error = await errorTask; await outputTask;
            return process.ExitCode == 0 && File.Exists(output) ? (output, null) : (null, "인코더 실패: " + error[..Math.Min(error.Length, 1000)]);
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or IOException) { return (null, "영상 미생성: " + ex.Message); }
    }
    public async Task CompleteAsync(RunSpecification specification, RunResult result)
    {
        static string H(string text) => WebUtility.HtmlEncode(text);
        string rows = string.Join("\n", result.Events.Select(e => $"<tr><td>{e.Iteration}</td><td>{H(e.NodeId)}</td><td>{H(e.Status)}</td><td>{H(e.State)}</td><td>{H(e.Message)}</td><td>{(e.EvidencePath is null ? "없음" : $"<a href='{H(Path.GetFileName(e.EvidencePath))}'>PNG</a>")}</td></tr>"));
        var html = $$"""
        <!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SeungminQA — {{H(result.Name)}}</title>
        <style>body{font-family:'Segoe UI','Malgun Gothic',sans-serif;background:#0d1522;color:#dbe5f1;margin:0;padding:48px;line-height:1.6}main{max-width:1200px;margin:auto}h1{font-size:34px}small,.muted{color:#91a6bf}.tag{color:#77e7c5}.cards{display:flex;gap:16px;flex-wrap:wrap}.card{background:#172437;border:1px solid #2d405a;border-radius:12px;padding:24px;min-width:130px}b{font-size:32px;display:block}table{width:100%;border-collapse:collapse;margin-top:28px;font-size:13px}td,th{text-align:left;border-bottom:1px solid #2d405a;padding:12px}a{color:#79e5d0}code{overflow-wrap:anywhere}video{max-width:100%;margin-top:20px}</style>
        <main><div class="tag">SEUNGMINQA / PILOT REPORT</div><h1>{{H(result.Name)}}</h1><p>{{H(result.Status)}} · {{result.StartedAt.ToLocalTime():yyyy-MM-dd HH:mm:ss}} · {{(result.FinishedAt - result.StartedAt).TotalSeconds:F1}}초</p>
        <p class="muted">내장 시험 환경의 합성 화면·의미 행동 결과입니다. 실제 게임 입력·게임 버그 발견·게임 FPS 증거가 아닙니다.</p>
        <div class="cards"><div class="card"><b>{{result.Passed}}</b>성공 반복</div><div class="card"><b>{{result.Failed}}</b>실패 반복</div><div class="card"><b>{{result.Cancelled}}</b>취소 반복</div><div class="card"><b>{{result.HumanIntervened}}</b>사람 개입 반복</div></div>
        <p>실행 {{H(result.RunId)}}<br>고정 계획 SHA-256 <code>{{H(specification.PlanHash)}}</code></p>
        <p><a href="specification.json">실행 스냅샷</a> · <a href="timeline.jsonl">입력/관측 시간선</a> · <a href="result.json">결과 JSON</a></p>
        {{(result.VideoPath is null ? $"<p>영상: {H(result.VideoError ?? "설정에서 비활성화")}</p>" : "<p>증거 프레임 슬라이드 — 실제 시간의 게임 녹화가 아닙니다.</p><video controls src=\"evidence-slideshow.mp4\"></video>")}}
        <table><thead><tr><th>반복</th><th>단계</th><th>결과</th><th>상태</th><th>설명</th><th>증거</th></tr></thead><tbody>{{rows}}</tbody></table></main></html>
        """;
        await File.WriteAllTextAsync(Path.Combine(result.Directory, "result.json"), Documents.Encode(result), new UTF8Encoding(false));
        await File.WriteAllTextAsync(result.ReportPath, html, new UTF8Encoding(false));
    }
}
