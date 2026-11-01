using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Application;

public interface IDocumentStore
{
    IReadOnlyList<T> List<T>(string kind);
    T? Get<T>(string kind, string id);
    int Put<T>(string kind, string id, Func<int, T> versionedValue);
}
public interface IBuildInspector { Task<BuildDefinition> InspectAsync(string name, string exe, string[] arguments, string logPath, IProgress<string>? progress, CancellationToken token); }
public interface IVisionObserver { Task<VisionResult> ObserveAsync(Observation frame, PilotSettings settings, CancellationToken token); Task<string> CheckAsync(PilotSettings settings, CancellationToken token); }
public interface ITestTarget : IAsyncDisposable
{
    Task<Observation> ObserveAsync(string directory, CancellationToken token);
    Task ApplyAsync(ControlBinding action, int durationMs, CancellationToken token);
    Task ReleaseAsync();
}
public interface IRunArtifacts
{
    string Begin(RunSpecification specification);
    Task WriteEventAsync(string directory, StepEvent value, CancellationToken token);
    Task<(string? Path, string? Error)> EncodeAsync(string directory, CancellationToken token);
    Task CompleteAsync(RunSpecification specification, RunResult result);
    long BytesUsed(string directory);
}

public sealed class PilotService(IDocumentStore store, IBuildInspector builds, IVisionObserver vision)
{
    // Default model id used before the 2026-10-27 rename to seungminqa-player.
    private const string LegacyDefaultModel = "sentinelqa-vision";
    public IDocumentStore Store => store;
    public IVisionObserver Vision => vision;
    public void Seed()
    {
        var builtin = store.Get<BuildDefinition>("build", Samples.Harness.Id);
        if (builtin is null || (builtin.Kind == TargetKind.BuiltinHarness && builtin.ArtifactHash != Samples.Harness.ArtifactHash))
            store.Put("build", Samples.Harness.Id, _ => Samples.Harness);
        if (store.Get<GameProfile>("profile", Samples.Profile.Id) is null) SaveProfile(Samples.Profile);
        if (store.Get<RouteDocument>("route", Samples.Route.Route.Id) is null) SaveRoute(Samples.Route);
        var settings = store.Get<PilotSettings>("settings", "default");
        if (settings is null) SaveSettings(PilotSettings.Default);
        // Appends a new settings version; earlier versions and run snapshots keep the old id. Other model ids are left alone.
        else if (settings.Model == LegacyDefaultModel) store.Put("settings", "default", _ => settings with { Model = PilotSettings.Default.Model });
    }
    public GameProfile SaveProfile(GameProfile profile)
    {
        Validation.Require(Validation.Profile(profile));
        var version = store.Put("profile", profile.Id, n => profile with { Version = n });
        return Documents.Clone(profile with { Version = version });
    }
    public RouteDocument SaveRoute(RouteDocument route)
    {
        Validation.Require(Validation.Route(route));
        var version = store.Put("route", route.Route.Id, n => route with { Route = route.Route with { Version = n } });
        return Documents.Clone(route with { Route = route.Route with { Version = version } });
    }
    public void SaveSettings(PilotSettings settings) { Validation.Require(Validation.Settings(settings)); store.Put("settings", "default", _ => settings); }
    public void SaveCampaign(CampaignDefinition campaign)
    {
        Validation.Require(CampaignErrors(campaign));
        store.Put("campaign", campaign.Id, _ => campaign);
    }
    public async Task<BuildDefinition> RegisterAsync(string name, string exe, string[] args, string logPath, IProgress<string>? progress, CancellationToken token)
    {
        var b = await builds.InspectAsync(name, exe, args, logPath, progress, token);
        store.Put("build", b.Id, _ => b); return b;
    }
    public static IEnumerable<string> CampaignErrors(CampaignDefinition c)
    {
        if (string.IsNullOrWhiteSpace(c.Name)) yield return "캠페인 이름이 필요합니다.";
        if (c.Repetitions is < 1 or > 100 || c.MaximumSeconds is < 5 or > 3600 || c.StopAfterFailures is < 1 or > 100) yield return "반복 1~100회·전체 기한 5~3600초·실패 상한 1~100회를 확인하세요.";
    }
    public RunSpecification Resolve(CampaignDefinition c)
    {
        Validation.Require(CampaignErrors(c));
        var b = store.Get<BuildDefinition>("build", c.BuildId) ?? throw new InvalidDataException("빌드를 선택하세요.");
        var p = store.Get<GameProfile>("profile", c.ProfileId) ?? throw new InvalidDataException("프로필을 선택하세요.");
        var r = store.Get<RouteDocument>("route", c.RouteId) ?? throw new InvalidDataException("시나리오를 선택하세요.");
        var s = store.Get<PilotSettings>("settings", "default") ?? PilotSettings.Default;
        Validation.Require(Validation.Profile(p).Concat(Validation.Route(r, p)).Concat(Validation.Settings(s)));
        if (b.Kind != TargetKind.BuiltinHarness) throw new NotSupportedException("외부 게임 빌드는 등록만 지원합니다. 실제 입력·캡처 Worker는 후속 구현/실증 대상입니다. 내장 시험 환경을 선택하세요.");
        if (p.Controls.Any(x => x.Name is not ("Confirm" or "MoveForward" or "Cancel")))
            throw new NotSupportedException("내장 시험 환경은 Confirm / MoveForward / Cancel 행동을 지원합니다. 게임별 추가 조작은 저장할 수 있지만 이 대상에서는 실행할 수 없습니다.");
        var hash = Documents.Hash(Documents.Encode(new { Campaign = c, Build = b, Profile = p, Route = r, Settings = s }));
        return Documents.Clone(new RunSpecification(Documents.Id(), DateTimeOffset.UtcNow, c, b, p, r, s, hash));
    }
}
