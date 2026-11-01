using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace SeungminQA.Pilot.Core;

public static class Documents
{
    public static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        Converters = { new JsonStringEnumConverter() }
    };
    public static string Encode<T>(T value) => JsonSerializer.Serialize(value, Json);
    public static T Decode<T>(string text) => JsonSerializer.Deserialize<T>(text, Json) ?? throw new InvalidDataException("문서가 비어 있습니다.");
    public static T Clone<T>(T value) => Decode<T>(Encode(value));
    public static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
    public static string Id() => Guid.NewGuid().ToString("N");
}

public enum TargetKind { BuiltinHarness, ExternalBuild }
public record BuildFile(string RelativePath, long Bytes, string Sha256);
public record BuildDefinition(string Id, string Name, TargetKind Kind, string Root, string Executable,
    string[] Arguments, string LogPath, string ArtifactHash, BuildFile[] Files, DateTimeOffset RegisteredAt)
{
    public override string ToString() => Name + (Kind == TargetKind.BuiltinHarness ? "  · 내장 시험" : "  · 등록됨 / 실행 미지원");
}
public record ControlBinding(string Name, string Key, string Mode, int DurationMs);
public record AnchorDefinition(string Name, string ImagePath, string Sha256, double X, double Y, double Width, double Height);
public record GameProfile(string Id, int Version, string Name, ControlBinding[] Controls, AnchorDefinition[] Anchors)
{
    public override string ToString() => $"{Name}  · v{Version}";
}
public record RouteHeader(string Id, int Version, string Start, int TimeoutMs, int MaxNodeVisits, int MaxRestartsPerIteration = 0);
public record NodeArgs
{
    public string? Action { get; init; }
    public int? DurationMs { get; init; }
    public string? State { get; init; }
    public string? Name { get; init; }
    public string? Result { get; init; }
}
public record Condition
{
    public string? ScreenState { get; init; }
    public string? ArtifactStored { get; init; }
    public string? CheckpointRecorded { get; init; }
    public int? ElapsedMsAtLeast { get; init; }
    public Condition[]? All { get; init; }
    public Condition[]? Any { get; init; }
}
public record RouteNode
{
    public string Id { get; init; } = "";
    public string Type { get; init; } = "WaitForState";
    public NodeArgs Args { get; init; } = new();
    public Condition? Precondition { get; init; }
    public Condition? Success { get; init; }
    public Condition? Failure { get; init; }
    public int? TimeoutMs { get; init; }
    public int Retries { get; init; }
    public string? OnSuccess { get; init; }
    public string? OnFailure { get; init; }
    public override string ToString() => $"{Id}  · {Type}  · {Args.Action ?? Args.State ?? Args.Result ?? Args.Name ?? ""}";
}
public record RouteDocument(int SchemaVersion, RouteHeader Route, RouteNode[] Nodes)
{
    public override string ToString() => $"{Route.Id}  · v{Route.Version} / {Nodes.Length}단계";
}
public record PilotSettings(string Endpoint, string Model, int ModelTimeoutSeconds, int MaxDiskMiB)
{
    public static PilotSettings Default => new("http://127.0.0.1:1234", "seungminqa-player", 20, 1024);
}
public record CampaignDefinition(string Id, string Name, string BuildId, string ProfileId, string RouteId,
    int Repetitions, int MaximumSeconds, int StopAfterFailures, bool InjectFault, bool UseLocalVision, bool EncodeVideo)
{
    public override string ToString() => $"{Name}  · {Repetitions}회";
}
public record RunSpecification(string RunId, DateTimeOffset CreatedAt, CampaignDefinition Campaign,
    BuildDefinition Build, GameProfile Profile, RouteDocument Route, PilotSettings Settings, string PlanHash);
public record Observation(string State, int Position, DateTimeOffset CapturedAt, string FramePath, string FrameHash);
public record VisionResult(string State, string[] VisibleText, double ElapsedSeconds, string? Error);
public record StepEvent(int Iteration, string NodeId, string Type, string Status, string State, string Message,
    DateTimeOffset Timestamp, string? EvidencePath, string? EvidenceHash);
public record RunResult(string RunId, string Name, string Status, int Passed, int Failed, int Cancelled,
    int HumanIntervened, DateTimeOffset StartedAt, DateTimeOffset FinishedAt, string Directory,
    string ReportPath, string EvidenceLevel, string? VideoPath, string? VideoError, StepEvent[] Events)
{
    public override string ToString() => $"{StartedAt.ToLocalTime():MM-dd HH:mm}  {Name}  · {Status}  ({Passed}/{Passed + Failed + Cancelled})";
}
public record RunProgress(string RunId, int Iteration, int Total, string Node, string Phase,
    Observation? Observation, StepEvent? Event, VisionResult? Vision = null);

public static class Samples
{
    public static readonly string[] States = ["Unknown", "MainMenu", "Loading", "Gameplay", "PauseMenu", "ErrorDialog"];
    public static readonly string[] NodeTypes = ["WaitForState", "PressAction", "HoldAction", "Wait", "Branch", "Screenshot", "Checkpoint", "End"];
    public static readonly string[] Keys = ["Enter", "Escape", "W", "A", "S", "D", "E", "Space"];
    public static BuildDefinition Harness => new("builtin-arena", "SeungminQA Test Arena", TargetKind.BuiltinHarness,
        "", "", [], "", Documents.Hash("SeungminQA Test Arena semantic harness v2 - renamed frame header"), [], DateTimeOffset.UnixEpoch);
    public static GameProfile Profile => new("arena-profile", 1, "시험 환경 기본 조작",
        [new("Confirm", "Enter", "tap", 80), new("MoveForward", "W", "hold", 200), new("Cancel", "Escape", "tap", 80)], []);
    public static RouteDocument Route => new(1, new("메뉴와 이동 확인", 1, "menu", 15000, 40),
    [
        State("menu", "MainMenu", "start"),
        Action("start", "PressAction", "Confirm", "Gameplay", "move"),
        Action("move", "HoldAction", "MoveForward", "Gameplay", "pause") with { Args = new() { Action = "MoveForward", DurationMs = 200 } },
        Action("pause", "PressAction", "Cancel", "PauseMenu", "capture"),
        new() { Id = "capture", Type = "Screenshot", TimeoutMs = 2000, Success = new() { ArtifactStored = "screenshot" }, OnSuccess = "resume", OnFailure = "failed" },
        Action("resume", "PressAction", "Cancel", "Gameplay", "done"),
        End("done", "success"), End("failed", "failed")
    ]);
    public static RouteNode End(string id, string result) => new() { Id = id, Type = "End", Args = new() { Result = result }, TimeoutMs = null };
    public static RouteNode State(string id, string state, string next) => new()
    { Id = id, Type = "WaitForState", TimeoutMs = 2000, Args = new() { State = state }, Success = new() { ScreenState = state }, OnSuccess = next, OnFailure = "failed" };
    public static RouteNode Action(string id, string type, string action, string state, string next) => new()
    { Id = id, Type = type, TimeoutMs = 2000, Args = new() { Action = action }, Success = new() { ScreenState = state }, OnSuccess = next, OnFailure = "failed" };
}
