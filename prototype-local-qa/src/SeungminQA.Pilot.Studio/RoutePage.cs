using Avalonia.Controls;
using Avalonia.Platform.Storage;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Studio;

public partial class MainWindow
{
    private Control RoutesPage()
    {
        Heading("시나리오 편집", "목록 순서와 실행 연결은 별개입니다. 각 단계의 성공·실패 목적지를 명시하세요.");
        var saved = host.Service.Store.List<RouteDocument>("route"); var chooser = Pick(saved, saved.FirstOrDefault(), "route-select");
        var title = Input("", "route-name"); var start = Input("", "route-start"); var deadline = Number(15000, 1, 3600000); var visits = Number(40, 1, 10000);
        var nodes = new List<RouteNode>(); var list = Track(new ListBox { MinHeight = 250, MaxHeight = 370 }, "route-nodes");
        var edit = new ContentControl(); var version = 1;
        void Refresh(int index = 0) { list.ItemsSource = nodes.ToArray(); list.SelectedIndex = Math.Clamp(index, 0, Math.Max(0, nodes.Count - 1)); }
        void Load(RouteDocument route) { title.Text = route.Route.Id; start.Text = route.Route.Start; deadline.Value = route.Route.TimeoutMs; visits.Value = route.Route.MaxNodeVisits; version = route.Route.Version; nodes.Clear(); nodes.AddRange(Documents.Clone(route).Nodes); Refresh(); }
        RouteDocument Read() => new(1, new(Value(title), version, Value(start), Int(deadline), Int(visits)), nodes.ToArray());
        void EditNode(RouteNode old)
        {
            var id = Input(old.Id, "node-id"); var type = Pick(Samples.NodeTypes, old.Type, "node-type");
            var action = Input(old.Args.Action ?? "Confirm"); var state = Pick(Samples.States, old.Args.State ?? "Gameplay");
            var duration = Number(old.Args.DurationMs ?? 200, 1, 60000); var label = Input(old.Args.Name ?? "bookmark"); var result = Pick(new[] { "success", "failed" }, old.Args.Result ?? "success");
            var success = Input(old.OnSuccess ?? "done", "node-success"); var failure = Input(old.OnFailure ?? "failed", "node-failure");
            var timeout = Number(old.TimeoutMs ?? 2000, 1, 60000); var retries = Number(old.Retries, 0, 3);
            var conditions = Input(old.Success is null ? "" : Documents.Encode(old.Success)); conditions.AcceptsReturn = true; conditions.Height = 90; conditions.FontSize = 20;
            var pre = Input(old.Precondition is null ? "" : Documents.Encode(old.Precondition)); pre.AcceptsReturn = true; pre.Height = 65;
            var fail = Input(old.Failure is null ? "" : Documents.Encode(old.Failure)); fail.AcceptsReturn = true; fail.Height = 65;
            var expected = Pick(Samples.States, old.Success?.ScreenState ?? "Gameplay");
            state.SelectionChanged += (_, _) => { if ((string?)type.SelectedItem == "WaitForState") conditions.Text = Documents.Encode(new Condition { ScreenState = (string?)state.SelectedItem }); };
            var argsPanel = new StackPanel { Spacing = 10 };
            void RenderArguments(bool replaceCondition)
            {
                argsPanel.Children.Clear(); var kind = (string)type.SelectedItem!;
                if (kind is "PressAction" or "HoldAction") argsPanel.Children.Add(Field("프로필의 행동 이름", action));
                if (kind is "HoldAction" or "Wait") argsPanel.Children.Add(Field("지속 시간(ms) · 입력 유지 최대 500", duration));
                if (kind is "WaitForState" or "Branch") argsPanel.Children.Add(Field("대상 화면 상태", state));
                if (kind == "Checkpoint") argsPanel.Children.Add(Field("책갈피 이름 · 게임 상태 복원 아님", label));
                if (kind == "End") argsPanel.Children.Add(Field("종료 결과", result));
                if (replaceCondition) conditions.Text = kind switch { "Screenshot" => "{\"artifactStored\":\"screenshot\"}", "Checkpoint" => Documents.Encode(new Condition { CheckpointRecorded = Value(label) }), "Wait" => Documents.Encode(new Condition { ElapsedMsAtLeast = Int(duration) }), "End" or "Branch" => "", _ => "{\"screenState\":\"Gameplay\"}" };
            }
            type.SelectionChanged += (_, _) => RenderArguments(true); RenderArguments(false);
            Condition? Parse(TextBox box) => string.IsNullOrWhiteSpace(box.Text) ? null : Documents.Decode<Condition>(box.Text);
            edit.Content = Stack(Text("단계 상세", 18, bold: true), Field("고유 단계 ID", id), Field("단계 종류", type), argsPanel,
                Columns(Field("성공 → 단계 ID", success), Field("실패 → 단계 ID", failure)), Columns(Field("단계 기한(ms)", timeout), Field("재시도 횟수", retries)),
                Field("성공 화면 상태 · 조건 생성 후 단계 적용", Row(expected, Button("조건 생성", () => conditions.Text = Documents.Encode(new Condition { ScreenState = (string?)expected.SelectedItem })))),
                Field("성공 조건 JSON · 화면 대기는 선택한 상태가 기본값", conditions),
                new Expander { Header = "고급: 사전 조건 / 실패 조건", Content = Stack(Field("사전 조건", pre), Field("실패 조건", fail)) },
                Button("단계 적용", () =>
                {
                    var kind = (string)type.SelectedItem!; var newId = Value(id); if (newId.Length == 0 || nodes.Any(n => n != old && n.Id == newId)) throw new InvalidDataException("비어 있지 않은 고유 단계 ID가 필요합니다.");
                    var arguments = kind switch { "PressAction" => new NodeArgs { Action = Value(action) }, "HoldAction" => new() { Action = Value(action), DurationMs = Int(duration) }, "WaitForState" or "Branch" => new() { State = (string)state.SelectedItem! }, "Wait" => new() { DurationMs = Int(duration) }, "Checkpoint" => new() { Name = Value(label) }, "End" => new() { Result = (string)result.SelectedItem! }, _ => new NodeArgs() };
                    var condition = Parse(conditions); if (kind == "WaitForState" && condition is null) condition = new() { ScreenState = arguments.State };
                    var updated = new RouteNode { Id = newId, Type = kind, Args = arguments, TimeoutMs = kind == "End" ? null : Int(timeout), Retries = kind == "End" ? 0 : Int(retries),
                        OnSuccess = kind == "End" ? null : Value(success), OnFailure = kind == "End" ? null : Value(failure), Success = kind == "End" ? null : condition, Precondition = Parse(pre), Failure = Parse(fail) };
                    var index = nodes.IndexOf(old); if (index < 0) throw new InvalidOperationException("단계를 다시 선택하세요."); nodes[index] = updated;
                    if (old.Id != newId) { for (var i = 0; i < nodes.Count; i++) nodes[i] = nodes[i] with { OnSuccess = nodes[i].OnSuccess == old.Id ? newId : nodes[i].OnSuccess, OnFailure = nodes[i].OnFailure == old.Id ? newId : nodes[i].OnFailure }; if (Value(start) == old.Id) start.Text = newId; }
                    Refresh(index); Message("단계를 적용했습니다. 시나리오 저장을 눌러 버전을 확정하세요.");
                }, "node-apply"));
        }
        list.SelectionChanged += (_, _) => { if (list.SelectedItem is RouteNode n) EditNode(n); else edit.Content = Text("단계를 추가하세요."); };
        chooser.SelectionChanged += (_, _) => { if (chooser.SelectedItem is RouteDocument r) Load(r); }; Load(saved.First());
        void Move(int offset) { var i = list.SelectedIndex; var j = i + offset; if (i < 0 || j < 0 || j >= nodes.Count) return; (nodes[i], nodes[j]) = (nodes[j], nodes[i]); Refresh(j); }
        var toolbar = Row(Button("새로 만들기", () => { Load(new(1, new("새 시나리오 " + DateTime.Now.ToString("HHmmss"), 1, "menu", 15000, 40), [Samples.State("menu", "MainMenu", "done"), Samples.End("done", "success"), Samples.End("failed", "failed")])); }, "route-new"),
            Button("복제", () => { title.Text = Value(title) + " 복사"; version = 1; }),
            AsyncButton("JSON 가져오기", async () => { var p = await ChooseFile("DSL v1 시나리오", ["*.json"]); if (p is null) return; if (new FileInfo(p).Length > 1024 * 1024) throw new InvalidDataException("시나리오는 1MiB 이하만 지원합니다."); var route = Documents.Decode<RouteDocument>(await File.ReadAllTextAsync(p)); Validation.Require(Validation.Route(route)); Load(route); Message("가져왔습니다. 저장 전 내용을 검토하세요."); }),
            AsyncButton("JSON 내보내기", async () => { var r = Read(); Validation.Require(Validation.Route(r)); var f = await StorageProvider.SaveFilePickerAsync(new FilePickerSaveOptions { Title = "시나리오 내보내기", SuggestedFileName = "route.json", DefaultExtension = "json" }); if (f is null) return; await using var stream = await f.OpenWriteAsync(); stream.SetLength(0); await using var writer = new StreamWriter(stream, new System.Text.UTF8Encoding(false)); await writer.WriteAsync(Documents.Encode(r)); Message("DSL v1 JSON을 내보냈습니다."); }));
        return Scroll(Stack(Card(Stack(chooser, toolbar, Field("시나리오 ID / 이름 · 바꾸면 다른 문서로 저장", title), Columns(Field("시작 단계 ID", start), Columns(Field("전체 기한(ms)", deadline), Field("최대 단계 방문", visits))),
            Button("검증 · 시나리오 저장", () => { var r = host.Service.SaveRoute(Read()); version = r.Route.Version; var refreshed = host.Service.Store.List<RouteDocument>("route"); chooser.ItemsSource = refreshed; chooser.SelectedItem = refreshed.First(x => x.Route.Id == r.Route.Id); Message($"시나리오 저장 완료: {r.Route.Id} v{version}"); }, "route-save"))),
            Columns(Card(Stack(Text("단계 목록", 18, bold: true), list, Row(Button("+ 단계", () => { var n = Samples.State("step-" + Documents.Id()[..6], "Gameplay", "done"); nodes.Add(n); Refresh(nodes.Count - 1); }), Button("삭제", () => { var i = list.SelectedIndex; if (i >= 0) { nodes.RemoveAt(i); Refresh(); } }), Button("↑", () => Move(-1)), Button("↓", () => Move(1))), Text("적용 → 시나리오 저장 순서로 반영됩니다.\n삭제 후 끊어진 연결은 저장 검사에서 거절됩니다.", 12, "#AAAAAA"))), Card(edit))));
    }
}
