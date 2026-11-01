using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using SeungminQA.Pilot.Adapters;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

var root = Path.GetFullPath(args.FirstOrDefault() ?? "artifacts/tests-" + DateTime.Now.ToString("yyyyMMdd-HHmmss"));
Directory.CreateDirectory(root); List<string> checks = [];
void Assert(bool value, string message) { if (!value) throw new Exception(message); }
async Task Test(string name, Func<Task> action) { try { await action(); checks.Add("PASS " + name); } catch (Exception ex) { checks.Add("FAIL " + name + ": " + ex); } Console.WriteLine(checks[^1]); }
CampaignDefinition Campaign(string name, int repetitions = 1) => new(Documents.Id(), name, Samples.Harness.Id, Samples.Profile.Id, Samples.Route.Route.Id, repetitions, 30, 1, false, false, false);
RunSpecification Rehash(RunSpecification s) => s with { PlanHash = Documents.Hash(Documents.Encode(new { s.Campaign, s.Build, s.Profile, s.Route, s.Settings })) };
using var host = new PilotHost(Path.Combine(root, "data"));
await Test("Persisted version and immutable run snapshot", () =>
{
    var spec = host.Service.Resolve(Campaign("snapshot")); var saved = host.Service.SaveProfile(Samples.Profile with { Name = "edited", Controls = Samples.Profile.Controls.Select(x => x with { Key = "E" }).ToArray() });
    Assert(saved.Version == 2 && spec.Profile.Version == 1 && spec.Profile.Controls[0].Key == "Enter", "Snapshot changed after editing catalog");
    var reopened = new SqliteDocumentStore(Path.Combine(root, "data")); Assert(reopened.Get<GameProfile>("profile", Samples.Profile.Id)!.Version == 2, "Version not persisted"); host.Service.SaveProfile(Samples.Profile); return Task.CompletedTask;
});
await Test("Strict JSON rejects unknown fields", () => { try { Documents.Decode<RouteDocument>(Documents.Encode(Samples.Route).Replace("\"schemaVersion\": 1", "\"unsupported\": true, \"schemaVersion\": 1")); throw new Exception("Accepted unknown field"); } catch (JsonException) { } return Task.CompletedTask; });
await Test("Unsupported node and dangling reference rejected", () =>
{
    var nodes = Samples.Route.Nodes.ToArray(); nodes[0] = nodes[0] with { Type = "RestoreCheckpoint", OnSuccess = "missing" };
    Assert(Validation.Route(Samples.Route with { Nodes = nodes }).Count >= 2, "Unsupported route accepted"); return Task.CompletedTask;
});
await Test("Action mode and duration validated", () =>
{
    var nodes = Samples.Route.Nodes.ToArray(); nodes[2] = nodes[2] with { Args = new() { Action = "Confirm", DurationMs = 1000 } };
    Assert(Validation.Route(Samples.Route with { Nodes = nodes }, Samples.Profile).Count >= 2, "Unsafe hold accepted"); return Task.CompletedTask;
});
await Test("Remote model endpoints and invalid ROI rejected", () =>
{
    foreach (var endpoint in new[] { "http://example.com", "https://127.0.0.1:1234", "http://127.0.0.1:1234/path", "http://127.0.0.1@evil.test" }) Assert(Validation.Settings(PilotSettings.Default with { Endpoint = endpoint }).Count > 0, "Endpoint accepted " + endpoint);
    Assert(Validation.Profile(Samples.Profile with { Anchors = [new("x", "x", "x", .8, 0, .5, 1)] }).Count > 0, "Invalid ROI accepted"); return Task.CompletedTask;
});
await Test("Three repetitions create verifiable evidence", async () =>
{
    using var control = new RunControl(); var result = await host.Runner.RunAsync(host.Service.Resolve(Campaign("normal", 3)), control);
    Assert(result.Passed == 3 && result.Failed == 0 && result.Status == "Completed", "Normal route failed"); Assert(File.Exists(result.ReportPath), "Report missing");
    foreach (var e in result.Events.Where(x => x.EvidencePath is not null)) Assert(Convert.ToHexStringLower(SHA256.HashData(await File.ReadAllBytesAsync(e.EvidencePath!))) == e.EvidenceHash, "Frame hash mismatch");
    Assert(host.Service.Store.Get<RunResult>("run", result.RunId) is not null && File.Exists(Path.Combine(result.Directory, "specification.json")), "Persisted run missing");
});
await Test("Injected failure stops at failure limit", async () =>
{
    using var control = new RunControl(); var result = await host.Runner.RunAsync(host.Service.Resolve(Campaign("injected", 3) with { InjectFault = true }), control);
    Assert(result.Failed == 1 && result.Passed == 0 && result.Status == "FailureLimit", "Fault was reported as pass"); Assert(result.Events.Any(e => e.State == "ErrorDialog"), "Missing fault evidence");
});
await Test("Wrong configured key cannot pass observed transition", async () =>
{
    var spec = host.Service.Resolve(Campaign("wrong-key")); spec.Profile.Controls[0] = spec.Profile.Controls[0] with { Key = "E" };
    using var control = new RunControl(); var result = await host.Runner.RunAsync(Rehash(spec), control); Assert(result.Failed == 1 && result.Passed == 0, "Key delivery treated as success");
});
await Test("Cycle is bounded by visit budget", async () =>
{
    var spec = host.Service.Resolve(Campaign("cycle")); var route = new RouteDocument(1, new("loop", 1, "loop", 10000, 3), [Samples.State("loop", "MainMenu", "loop"), Samples.End("failed", "failed")]);
    using var control = new RunControl(); var result = await host.Runner.RunAsync(Rehash(spec with { Route = route }), control);
    Assert(result.Failed == 1 && result.Events.Any(e => e.Message.Contains("방문 상한")), "Unbounded loop");
});
await Test("Cancellation during hold releases action", async () =>
{
    var arena = new TestArena(false); using var cancel = new CancellationTokenSource(40);
    try { await arena.ApplyAsync(new("MoveForward", "W", "hold", 500), 500, cancel.Token); throw new Exception("Hold ignored cancellation"); } catch (OperationCanceledException) { }
    Assert(!arena.Holding && arena.ReleaseCount > 0, "Held action leaked");
});
await Test("Runner cancellation persists cancelled result and releases target", async () =>
{
    TestArena? arena = null; var runner = new CampaignRunner(host.Service.Store, fault => arena = new(fault), new RunArtifacts(Path.Combine(root, "cancel")), host.Vision);
    using var control = new RunControl(); var task = runner.RunAsync(host.Service.Resolve(Campaign("cancel", 100)), control);
    await Task.Delay(120); control.Stop(); var result = await task; Assert(result.Status == "Cancelled" && result.Cancelled == 1 && arena is { Holding: false }, "Cancellation not finalized safely");
});
await Test("Paused run resumes and marks human intervention", async () =>
{
    using var control = new RunControl(); var task = host.Runner.RunAsync(host.Service.Resolve(Campaign("pause", 2)), control); control.Pause();
    await Task.Delay(150); Assert(!task.IsCompleted && control.Paused, "Pause ignored"); control.Resume(); var result = await task; Assert(result.Passed == 2 && result.HumanIntervened == 1, "Intervention metadata missing");
});
await Test("Concurrent run is rejected", async () =>
{
    using var control = new RunControl(); control.Pause(); var task = host.Runner.RunAsync(host.Service.Resolve(Campaign("first")), control);
    try { using var other = new RunControl(); await host.Runner.RunAsync(host.Service.Resolve(Campaign("second")), other); throw new Exception("Concurrent run admitted"); } catch (InvalidOperationException) { }
    control.Stop(); await task;
});
await Test("External executable is fingerprinted but cannot execute", async () =>
{
    var folder = Path.Combine(root, "external-fixture"); Directory.CreateDirectory(folder); var exe = Path.Combine(folder, "NotAnActualGame.exe"); await File.WriteAllBytesAsync(exe, [77, 90, 0, 0]); await File.WriteAllTextAsync(Path.Combine(folder, "payload.txt"), "fixture only");
    var build = await host.Service.RegisterAsync("등록 시험 전용", exe, ["--sample"], "", null, CancellationToken.None); Assert(build.Files.Length == 2 && build.ArtifactHash.Length == 64, "Manifest incomplete");
    try { host.Service.Resolve(Campaign("external") with { BuildId = build.Id }); throw new Exception("External execution admitted"); } catch (NotSupportedException) { }
});
await Test("Model abstention is not accepted as screen success", async () =>
{
    var runner = new CampaignRunner(host.Service.Store, f => new TestArena(f), new RunArtifacts(Path.Combine(root, "model-offline")), new AbstainingVision());
    using var control = new RunControl(); var result = await runner.RunAsync(host.Service.Resolve(Campaign("abstain") with { UseLocalVision = true }), control);
    Assert(result.Failed == 1 && result.Passed == 0 && result.Events.Any(x => x.Status == "Inconclusive"), "Abstention produced pass");
});
await Test("Tampered run snapshot is rejected", async () =>
{
    using var control = new RunControl(); var spec = host.Service.Resolve(Campaign("tampered"));
    try { await host.Runner.RunAsync(spec with { Settings = spec.Settings with { MaxDiskMiB = 64 } }, control); throw new Exception("Tampered run admitted"); } catch (InvalidDataException) { }
});
await Test("DSL serialization round trip retains exact semantics", () =>
{
    var encoded = Documents.Encode(Samples.Route); Assert(encoded == Documents.Encode(Documents.Decode<RouteDocument>(encoded)), "Serialization introduced node defaults"); return Task.CompletedTask;
});
await Test("Null conditions and ignored End conditions are rejected", () =>
{
    var nodes = Samples.Route.Nodes.ToArray(); nodes[0] = nodes[0] with { Success = new() { All = [null!] } }; nodes[^1] = nodes[^1] with { Success = new() { ScreenState = "Gameplay" } };
    Assert(Validation.Route(Samples.Route with { Nodes = nodes }).Count >= 2, "Ambiguous conditions accepted"); return Task.CompletedTask;
});
await Test("Rebrand updates built-in target without replacing user documents", () =>
{
    using var rebrand = new PilotHost(Path.Combine(root, "rebrand"));
    var legacy = Samples.Harness with { Name = "Sentinel Test Arena", ArtifactHash = Documents.Hash("Sentinel Test Arena semantic harness v1") };
    rebrand.Service.Store.Put("build", legacy.Id, _ => legacy);
    var profile = rebrand.Service.SaveProfile(Samples.Profile with { Name = "사용자 프로필 유지" });
    var settings = PilotSettings.Default with { Model = "existing-user-model" }; rebrand.Service.SaveSettings(settings);
    var before = rebrand.Service.Resolve(Campaign("historical snapshot"));
    rebrand.Service.Seed();
    Assert(rebrand.Service.Store.Get<BuildDefinition>("build", legacy.Id)!.Name == "SeungminQA Test Arena", "Built-in target was not renamed");
    Assert(rebrand.Service.Store.Get<GameProfile>("profile", profile.Id) == profile || Documents.Encode(rebrand.Service.Store.Get<GameProfile>("profile", profile.Id)) == Documents.Encode(profile), "User profile changed");
    Assert(rebrand.Service.Store.Get<PilotSettings>("settings", "default") == settings, "User model settings changed");
    Assert(before.Build.Name == "Sentinel Test Arena" && before.Build.ArtifactHash == legacy.ArtifactHash, "Historical snapshot was rewritten");
    return Task.CompletedTask;
});
await Test("Stored legacy default model id is renamed", () =>
{
    using var renamed = new PilotHost(Path.Combine(root, "model-rename"));
    var legacy = PilotSettings.Default with { Model = "sentinelqa-vision", ModelTimeoutSeconds = 45 };
    renamed.Service.Store.Put("settings", "default", _ => legacy); renamed.Service.Seed();
    Assert(renamed.Service.Store.Get<PilotSettings>("settings", "default") == legacy with { Model = "seungminqa-player" }, "Legacy model id not renamed or other settings changed");
    return Task.CompletedTask;
});
await Test("Legacy data folder is copied once and never modified", () =>
{
    var legacy = Path.Combine(root, "legacy-data", "SentinelQA", "Pilot"); var target = Path.Combine(root, "legacy-data", "SeungminQA", "Pilot");
    static Dictionary<string, string> Snapshot(string dir) => Directory.EnumerateFiles(dir, "*", SearchOption.AllDirectories).ToDictionary(f => Path.GetRelativePath(dir, f), f => Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(f))));
    using (var running = new PilotHost(legacy))
    {
        try { LegacyDataMigration.CopyIfNeeded(legacy, target); throw new Exception("Copied while a legacy instance held the lock"); } catch (IOException ex) when (ex.Message.Contains("이전 버전")) { }
        var parent = Path.GetDirectoryName(target)!;
        Assert(!Directory.Exists(target) && (!Directory.Exists(parent) || Directory.GetDirectories(parent).Length == 0), "Blocked copy left a data or staging folder");
        running.Service.Store.Put("settings", "default", _ => PilotSettings.Default with { Model = "sentinelqa-vision" });
    }
    SqliteConnection.ClearAllPools();
    Directory.CreateDirectory(Path.Combine(legacy, "runs", "old-run")); File.WriteAllText(Path.Combine(legacy, "runs", "old-run", "result.json"), "{}");
    var original = Snapshot(legacy);
    Assert(LegacyDataMigration.CopyIfNeeded(legacy, target), "Legacy folder not copied");
    var copied = Snapshot(target);
    Assert(!copied.ContainsKey(LegacyDataMigration.LockFileName) && copied.Count == original.Count - 1 && copied.All(x => original.GetValueOrDefault(x.Key) == x.Value), "Copy differs from legacy folder");
    Assert(!LegacyDataMigration.CopyIfNeeded(legacy, target), "Copied again although the new folder exists");
    using (var migrated = new PilotHost(target)) Assert(migrated.Service.Store.Get<PilotSettings>("settings", "default")!.Model == "seungminqa-player", "Copied settings keep legacy model id");
    SqliteConnection.ClearAllPools();
    var after = Snapshot(legacy); Assert(after.Count == original.Count && after.All(x => original.GetValueOrDefault(x.Key) == x.Value), "Legacy folder was modified");
    return Task.CompletedTask;
});
if (args.Contains("--vision"))
{
    await Test("Real local VLM classifies three synthetic states", async () =>
    {
        var folder = Path.Combine(root, "real-vision"); Directory.CreateDirectory(folder); var settings = PilotSettings.Default with { ModelTimeoutSeconds = 120 };
        await host.Vision.CheckAsync(settings, CancellationToken.None); await using var arena = new TestArena(false); List<object> evidence = [];
        foreach (var state in new[] { "MainMenu", "Gameplay", "PauseMenu" })
        {
            if (state == "Gameplay") await arena.ApplyAsync(new("Confirm", "Enter", "tap", 80), 80, CancellationToken.None);
            if (state == "PauseMenu") await arena.ApplyAsync(new("Cancel", "Escape", "tap", 80), 80, CancellationToken.None);
            var frame = await arena.ObserveAsync(folder, CancellationToken.None); var prediction = await host.Vision.ObserveAsync(frame, settings, CancellationToken.None);
            evidence.Add(new { Frame = frame, Prediction = prediction }); await File.WriteAllTextAsync(Path.Combine(folder, "observations.json"), Documents.Encode(evidence));
            Assert(prediction.Error is null && prediction.State == state, $"Expected {state}, actual {prediction.State}, {prediction.Error}");
        }
    });
    await Test("Real local VLM participates in a complete bounded route", async () =>
    {
        var spec = host.Service.Resolve(Campaign("real-local-vision") with { UseLocalVision = true, MaximumSeconds = 120 });
        spec = Rehash(spec with { Settings = spec.Settings with { ModelTimeoutSeconds = 30 }, Route = spec.Route with { Route = spec.Route.Route with { TimeoutMs = 100000 }, Nodes = spec.Route.Nodes.Select(n => n.Type == "End" ? n : n with { TimeoutMs = 15000 }).ToArray() } });
        using var control = new RunControl(); var result = await host.Runner.RunAsync(spec, control);
        Assert(result.Passed == 1 && result.Failed == 0 && result.Events.Count(e => e.Status == "Perception") == 5, "Local model route failed or perception evidence missing");
    });
}
File.WriteAllLines(Path.Combine(root, "checks.txt"), checks); Console.WriteLine($"TOTAL {checks.Count} / PASS {checks.Count(x => x.StartsWith("PASS"))}");
return checks.Any(x => x.StartsWith("FAIL")) ? 1 : 0;

sealed class AbstainingVision : IVisionObserver
{
    public Task<string> CheckAsync(PilotSettings settings, CancellationToken token) => Task.FromResult("test fixture");
    public Task<VisionResult> ObserveAsync(Observation frame, PilotSettings settings, CancellationToken token) => Task.FromResult(new VisionResult("Unknown", [], 0, "fixture abstention"));
}
