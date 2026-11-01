using System.Collections.Concurrent;
using System.Diagnostics;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Application;

public sealed class RunControl : IDisposable
{
    private readonly CancellationTokenSource stop = new();
    private readonly object gate = new();
    private TaskCompletionSource resume = Completed();
    private int iteration;
    public CancellationToken Token => stop.Token;
    public ConcurrentDictionary<int, bool> Intervened { get; } = new();
    public bool Paused { get { lock (gate) return !resume.Task.IsCompleted; } }
    private static TaskCompletionSource Completed() { var t = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously); t.SetResult(); return t; }
    public void SetIteration(int value) => Volatile.Write(ref iteration, value);
    public void Pause() { lock (gate) { if (resume.Task.IsCompleted) resume = new(TaskCreationOptions.RunContinuationsAsynchronously); Intervened[Volatile.Read(ref iteration)] = true; } }
    public void Resume() { lock (gate) resume.TrySetResult(); }
    public void Stop() => stop.Cancel();
    public Task WaitAsync(CancellationToken token) { lock (gate) return resume.Task.WaitAsync(token); }
    public void Dispose() => stop.Dispose();
}

public sealed class CampaignRunner(IDocumentStore store, Func<bool, ITestTarget> targetFactory, IRunArtifacts artifacts, IVisionObserver vision)
{
    private int running;
    public async Task<RunResult> RunAsync(RunSpecification input, RunControl control, IProgress<RunProgress>? progress = null)
    {
        if (Interlocked.CompareExchange(ref running, 1, 0) != 0) throw new InvalidOperationException("동시에 하나의 실행만 가능합니다.");
        try { return await ExecuteAsync(Documents.Clone(input), control, progress); }
        finally { Volatile.Write(ref running, 0); }
    }
    private async Task<RunResult> ExecuteAsync(RunSpecification spec, RunControl control, IProgress<RunProgress>? progress)
    {
        if (spec.Build.Kind != TargetKind.BuiltinHarness) throw new NotSupportedException("External OS execution is not available in this milestone.");
        Validation.Require(Validation.Profile(spec.Profile).Concat(PilotService.CampaignErrors(spec.Campaign)).Concat(Validation.Route(spec.Route, spec.Profile)).Concat(Validation.Settings(spec.Settings)));
        var actualHash = Documents.Hash(Documents.Encode(new { spec.Campaign, spec.Build, spec.Profile, spec.Route, spec.Settings }));
        if (actualHash != spec.PlanHash) throw new InvalidDataException("실행 스냅샷 지문이 일치하지 않습니다.");
        var started = DateTimeOffset.UtcNow; var folder = artifacts.Begin(spec);
        List<StepEvent> events = []; int passed = 0, failed = 0, cancelled = 0;
        string status = "Completed";
        using var overall = CancellationTokenSource.CreateLinkedTokenSource(control.Token);
        overall.CancelAfter(TimeSpan.FromSeconds(spec.Campaign.MaximumSeconds));
        var token = overall.Token;
        async Task<Observation> Observe(ITestTarget target, CancellationToken ct)
        {
            if (artifacts.BytesUsed(folder) > (long)spec.Settings.MaxDiskMiB * 1024 * 1024) throw new IOException("프레임 수집 용량 상한에 도달했습니다.");
            return await target.ObserveAsync(folder, ct);
        }
        async Task Emit(int iteration, RouteNode node, string state, string outcome, string message, Observation? obs)
        {
            var e = new StepEvent(iteration, node.Id, node.Type, outcome, state, message, DateTimeOffset.UtcNow, obs?.FramePath, obs?.FrameHash);
            events.Add(e); await artifacts.WriteEventAsync(folder, e, CancellationToken.None);
            progress?.Report(new(spec.RunId, iteration, spec.Campaign.Repetitions, node.Id, outcome, obs, e));
        }
        for (int iteration = 1; iteration <= spec.Campaign.Repetitions; iteration++)
        {
            control.SetIteration(iteration);
            await using var target = targetFactory(spec.Campaign.InjectFault);
            var node = spec.Route.Nodes.First(n => n.Id == spec.Route.Route.Start);
            var map = spec.Route.Nodes.ToDictionary(n => n.Id);
            Observation? observation = null;
            using var routeDeadline = CancellationTokenSource.CreateLinkedTokenSource(token);
            routeDeadline.CancelAfter(spec.Route.Route.TimeoutMs);
            var rt = routeDeadline.Token;
            try
            {
                int visits = 0;
                while (true)
                {
                    rt.ThrowIfCancellationRequested(); await control.WaitAsync(rt);
                    if (++visits > spec.Route.Route.MaxNodeVisits) throw new InvalidDataException("경로 방문 상한에 도달했습니다.");
                    if (artifacts.BytesUsed(folder) > (long)spec.Settings.MaxDiskMiB * 1024 * 1024) throw new IOException("실행 저장 용량 상한에 도달했습니다.");
                    observation = await Observe(target, rt);
                    if (node.Type == "End")
                    {
                        bool success = node.Args.Result == "success";
                        if (success) passed++; else failed++;
                        await Emit(iteration, node, observation.State, success ? "Succeeded" : "Failed", "내장 시험 환경의 반복 종료", observation);
                        break;
                    }
                    bool succeeded = false; string detail = "", nodeStatus = "Failed";
                    for (int attempt = 0; attempt <= node.Retries; attempt++)
                    {
                        await control.WaitAsync(rt);
                        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(rt);
                        deadline.CancelAfter(node.TimeoutMs!.Value);
                        var nt = deadline.Token; var clock = Stopwatch.StartNew();
                        string? artifact = null, checkpoint = null;
                        try
                        {
                            if (node.Precondition is not null && !Validation.Matches(node.Precondition, observation)) throw new InvalidDataException("선행 조건이 맞지 않습니다. 입력하지 않았습니다.");
                            if (node.Type is "PressAction" or "HoldAction")
                            {
                                var binding = spec.Profile.Controls.Single(x => x.Name == node.Args.Action);
                                progress?.Report(new(spec.RunId, iteration, spec.Campaign.Repetitions, node.Id, "Executing", observation, null));
                                try { await target.ApplyAsync(binding, node.Type == "HoldAction" ? node.Args.DurationMs!.Value : binding.DurationMs, nt); }
                                finally { await target.ReleaseAsync(); }
                            }
                            else if (node.Type == "Wait") await Task.Delay(node.Args.DurationMs!.Value, nt);
                            if (node.Type == "Checkpoint") checkpoint = node.Args.Name;
                            do
                            {
                                nt.ThrowIfCancellationRequested();
                                observation = await Observe(target, nt);
                                if (node.Type == "Screenshot") artifact = "screenshot";
                                if (spec.Campaign.UseLocalVision && (UsesScreen(node.Success) || node.Type is "WaitForState" or "Branch"))
                                {
                                    var prediction = await vision.ObserveAsync(observation, spec.Settings, nt);
                                    await Emit(iteration, node, observation.State, "Perception", Documents.Encode(prediction), observation);
                                    progress?.Report(new(spec.RunId, iteration, spec.Campaign.Repetitions, node.Id, "Perception", observation, null, prediction));
                                    if (prediction.Error is not null || prediction.State == "Unknown") throw new InvalidDataException("로컬 모델 기권/오류: " + prediction.Error);
                                    if (prediction.State != observation.State) throw new InvalidDataException($"모델 상태 {prediction.State} / 시험 Oracle {observation.State} 불일치. 게임 버그로 판정하지 않음.");
                                }
                                if (node.Failure is not null && Validation.Matches(node.Failure, observation)) throw new InvalidDataException("실패 조건이 관측되었습니다.");
                                if (node.Type == "Branch") { succeeded = observation.State == node.Args.State; detail = "관측 상태에 따른 분기"; break; }
                                succeeded = node.Type == "WaitForState" ? observation.State == node.Args.State : true;
                                if (node.Success is not null) succeeded &= Validation.Matches(node.Success, observation, artifact, checkpoint, (int)clock.ElapsedMilliseconds);
                                if (!succeeded) await Task.Delay(100, nt);
                            } while (!succeeded);
                            nodeStatus = succeeded ? "Succeeded" : "BranchFalse";
                            detail = detail.Length > 0 ? detail : "행동 후 새 관측/제어 완료 조건 확인";
                        }
                        catch (OperationCanceledException) when (!rt.IsCancellationRequested) { nodeStatus = "TimedOut"; detail = "단계 기한 초과"; }
                        catch (InvalidDataException ex) { nodeStatus = "Inconclusive"; detail = ex.Message; }
                        await Emit(iteration, node, observation.State, nodeStatus, $"시도 {attempt + 1}: {detail}", observation);
                        if (succeeded || node.Type == "Branch") break;
                    }
                    node = map[(succeeded ? node.OnSuccess : node.OnFailure)!];
                }
            }
            catch (OperationCanceledException)
            {
                if (control.Token.IsCancellationRequested) { cancelled++; status = "Cancelled"; }
                else { failed++; status = "TimedOut"; }
                await Emit(iteration, node, observation?.State ?? "Unknown", status, "입력 해제 후 중단", observation);
                if (token.IsCancellationRequested) break;
            }
            catch (Exception ex)
            {
                failed++; status = "Failed";
                await Emit(iteration, node, observation?.State ?? "Unknown", "Failed", ex.Message, observation);
                break;
            }
            finally { await target.ReleaseAsync(); }
            if (failed >= spec.Campaign.StopAfterFailures) { status = "FailureLimit"; break; }
        }
        if (status == "Completed" && failed > 0) status = "CompletedWithFailures";
        string? video = null, videoError = null;
        if (spec.Campaign.EncodeVideo)
        {
            using var encodeDeadline = new CancellationTokenSource(TimeSpan.FromSeconds(30));
            (video, videoError) = await artifacts.EncodeAsync(folder, encodeDeadline.Token);
        }
        var result = new RunResult(spec.RunId, spec.Campaign.Name, status, passed, failed, cancelled,
            control.Intervened.Keys.Count(i => i > 0 && i <= passed + failed + cancelled), started, DateTimeOffset.UtcNow,
            folder, Path.Combine(folder, "report.html"), "BUILTIN_HARNESS / SEMANTIC_CONTROL / SYNTHETIC_FRAMES", video, videoError, events.ToArray());
        await artifacts.CompleteAsync(spec, result);
        store.Put("run", result.RunId, _ => result);
        return result;
    }
    private static bool UsesScreen(Condition? c) => c is not null && (c.ScreenState is not null || (c.All ?? []).Concat(c.Any ?? []).Any(UsesScreen));
}
