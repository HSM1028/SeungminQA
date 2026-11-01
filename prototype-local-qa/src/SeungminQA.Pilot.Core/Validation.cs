namespace SeungminQA.Pilot.Core;

public static class Validation
{
    public static void Require(IEnumerable<string> errors)
    {
        var all = errors.ToArray();
        if (all.Length > 0) throw new InvalidDataException(string.Join("\n", all));
    }
    public static List<string> Profile(GameProfile p)
    {
        List<string> errors = [];
        if (p.Controls is null || p.Anchors is null || p.Controls.Any(x => x is null) || p.Anchors.Any(x => x is null)) return ["조작·기준점 배열과 항목은 null일 수 없습니다."];
        if (string.IsNullOrWhiteSpace(p.Name)) errors.Add("프로필 이름이 필요합니다.");
        if (p.Controls.Length == 0) errors.Add("조작을 하나 이상 등록하세요.");
        if (p.Controls.Select(x => x.Name).Distinct(StringComparer.Ordinal).Count() != p.Controls.Length) errors.Add("조작 이름이 중복됩니다.");
        foreach (var c in p.Controls)
        {
            if (string.IsNullOrWhiteSpace(c.Name) || !Samples.Keys.Contains(c.Key) || c.Mode is not ("tap" or "hold") || c.DurationMs is < 20 or > 500)
                errors.Add($"조작 {c.Name}: 키·tap/hold·20~500ms 범위를 확인하세요.");
        }
        foreach (var a in p.Anchors)
            if (string.IsNullOrWhiteSpace(a.Name) || !double.IsFinite(a.X + a.Y + a.Width + a.Height) || a.X < 0 || a.Y < 0 || a.Width <= 0 || a.Height <= 0 || a.X + a.Width > 1 || a.Y + a.Height > 1)
                errors.Add($"기준점 {a.Name}: ROI는 0~1 범위 안에 있어야 합니다.");
        return errors;
    }
    public static List<string> Route(RouteDocument r, GameProfile? profile = null)
    {
        List<string> errors = [];
        if (r.Route is null || r.Nodes is null || r.Nodes.Any(n => n is null || n.Args is null || n.Id is null)) return ["경로·단계 배열·ID·인자는 null일 수 없습니다."];
        if (r.SchemaVersion != 1 || string.IsNullOrWhiteSpace(r.Route.Id) || r.Route.Version < 1) errors.Add("유효한 DSL v1 경로 ID·버전이 필요합니다.");
        if (r.Nodes.Length is < 1 or > 500 || r.Route.TimeoutMs is < 1 or > 3600000 || r.Route.MaxNodeVisits is < 1 or > 10000 || r.Route.MaxRestartsPerIteration != 0)
            errors.Add("경로 크기·기한·방문 상한을 확인하세요. 이 Pilot은 재시작을 지원하지 않습니다.");
        var ids = r.Nodes.Select(n => n.Id).ToHashSet(StringComparer.Ordinal);
        if (ids.Count != r.Nodes.Length || ids.Contains("")) errors.Add("단계 ID가 비어 있거나 중복됩니다.");
        if (!ids.Contains(r.Route.Start)) errors.Add("시작 단계가 없습니다.");
        foreach (var n in r.Nodes)
        {
            if (string.IsNullOrWhiteSpace(n.Id)) errors.Add("단계 ID가 비어 있습니다.");
            if (!Samples.NodeTypes.Contains(n.Type)) errors.Add($"{n.Id}: {n.Type}은 이 Pilot에서 Unsupported입니다.");
            if (n.Type == "End")
            {
                if (n.Args.Result is not ("success" or "failed")) errors.Add($"{n.Id}: End 결과는 success 또는 failed입니다.");
                if (n.OnSuccess is not null || n.OnFailure is not null) errors.Add($"{n.Id}: End에는 전이가 없습니다.");
                if (n.Precondition is not null || n.Success is not null || n.Failure is not null || n.Retries != 0) errors.Add($"{n.Id}: End의 조건·재시도는 지원하지 않습니다.");
                continue;
            }
            if (n.TimeoutMs is null or < 1 or > 60000 || n.Retries is < 0 or > 3) errors.Add($"{n.Id}: 기한 1~60000ms, 재시도 0~3회를 지정하세요.");
            if (n.OnSuccess is null || !ids.Contains(n.OnSuccess) || n.OnFailure is null || !ids.Contains(n.OnFailure)) errors.Add($"{n.Id}: 성공·실패 대상 단계를 지정하세요.");
            if (n.Type is "PressAction" or "HoldAction")
            {
                if (string.IsNullOrWhiteSpace(n.Args.Action)) errors.Add($"{n.Id}: 행동 이름이 필요합니다.");
                if (profile is not null)
                {
                    var c = profile.Controls.FirstOrDefault(c => c.Name == n.Args.Action);
                    if (c is null || c.Mode != (n.Type == "HoldAction" ? "hold" : "tap")) errors.Add($"{n.Id}: 프로필의 행동 이름·tap/hold가 맞지 않습니다.");
                }
                if (n.Type == "HoldAction" && n.Args.DurationMs is null or < 20 or > 500) errors.Add($"{n.Id}: hold 시간은 20~500ms입니다.");
                if (n.Success is null) errors.Add($"{n.Id}: 입력 후 성공 조건이 필요합니다.");
            }
            if (n.Type is "WaitForState" or "Branch" && !Samples.States.Contains(n.Args.State)) errors.Add($"{n.Id}: 지원 상태를 지정하세요.");
            if (n.Type == "Wait" && n.Args.DurationMs is null or < 1 or > 60000) errors.Add($"{n.Id}: 대기 시간이 필요합니다.");
            if (n.Type == "Checkpoint" && string.IsNullOrWhiteSpace(n.Args.Name)) errors.Add($"{n.Id}: 체크포인트 이름이 필요합니다.");
            if (n.Type == "Branch" && n.Success is not null) errors.Add($"{n.Id}: Branch는 args.state로 분기합니다. success 조건은 지원하지 않습니다.");
            Check(n.Precondition, n.Id, errors); Check(n.Success, n.Id, errors); Check(n.Failure, n.Id, errors);
        }
        if (ids.Count == r.Nodes.Length && ids.Contains(r.Route.Start))
        {
            var map = r.Nodes.ToDictionary(n => n.Id); var seen = new HashSet<string>(); var queue = new Queue<string>(); queue.Enqueue(r.Route.Start);
            while (queue.TryDequeue(out var id))
            {
                if (!seen.Add(id) || !map.TryGetValue(id, out var n)) continue;
                if (n.OnSuccess is not null) queue.Enqueue(n.OnSuccess);
                if (n.OnFailure is not null) queue.Enqueue(n.OnFailure);
            }
            if (!r.Nodes.Any(n => seen.Contains(n.Id) && n.Type == "End")) errors.Add("시작부터 도달 가능한 End가 없습니다.");
        }
        return errors;
    }
    private static void Check(Condition? c, string id, List<string> errors, int depth = 0)
    {
        if (c is null) return;
        if (depth > 8) { errors.Add($"{id}: 조건 중첩이 너무 깊습니다."); return; }
        var fields = new[] { c.ScreenState is not null, c.ArtifactStored is not null, c.CheckpointRecorded is not null, c.ElapsedMsAtLeast is not null, c.All is not null, c.Any is not null }.Count(x => x);
        if (fields != 1) errors.Add($"{id}: 조건은 한 종류 또는 all/any 조합이어야 합니다.");
        if (c.ScreenState is not null && !Samples.States.Contains(c.ScreenState)) errors.Add($"{id}: 알 수 없는 화면 상태입니다.");
        if (c.ElapsedMsAtLeast is < 0 || c.All?.Length == 0 || c.Any?.Length == 0) errors.Add($"{id}: 빈 조건/음수 시간이 허용되지 않습니다.");
        foreach (var child in (c.All ?? []).Concat(c.Any ?? [])) { if (child is null) errors.Add($"{id}: null 하위 조건이 있습니다."); else Check(child, id, errors, depth + 1); }
    }
    public static bool Matches(Condition c, Observation o, string? artifact = null, string? checkpoint = null, int elapsed = 0) =>
        c.ScreenState is not null ? o.State == c.ScreenState :
        c.ArtifactStored is not null ? artifact == c.ArtifactStored :
        c.CheckpointRecorded is not null ? checkpoint == c.CheckpointRecorded :
        c.ElapsedMsAtLeast is not null ? elapsed >= c.ElapsedMsAtLeast :
        c.All is not null ? c.All.All(x => Matches(x, o, artifact, checkpoint, elapsed)) :
        c.Any is not null && c.Any.Any(x => Matches(x, o, artifact, checkpoint, elapsed));
    public static List<string> Settings(PilotSettings s)
    {
        List<string> errors = [];
        if (!Uri.TryCreate(s.Endpoint, UriKind.Absolute, out var uri) || uri.Scheme != "http" || !System.Net.IPAddress.TryParse(uri.Host, out var ip) || !System.Net.IPAddress.IsLoopback(ip) || uri.AbsolutePath != "/" || uri.UserInfo.Length > 0 || uri.Query.Length > 0 || uri.Fragment.Length > 0)
            errors.Add("모델 주소는 http://127.0.0.1:포트 또는 loopback IP만 허용합니다.");
        if (string.IsNullOrWhiteSpace(s.Model) || s.ModelTimeoutSeconds is < 1 or > 120 || s.MaxDiskMiB is < 32 or > 102400) errors.Add("모델 이름·응답 기한(1~120초)·실행 저장 상한(32~102400MiB)을 확인하세요.");
        return errors;
    }
}
