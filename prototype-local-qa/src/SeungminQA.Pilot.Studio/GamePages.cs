using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Avalonia.Controls;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using SeungminQA.Pilot.Adapters;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Studio;

public partial class MainWindow
{
    private static readonly JsonSerializerOptions Pretty = new() { WriteIndented = true, Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };
    private static readonly string[] ActionKinds = ["press", "look", "clickText", "clickAt", "wait", "drag", "explore", "aim"];
    private const string ScenarioTemplate = "{\n  \"name\": \"새 시나리오\",\n  \"maxSeconds\": 600,\n  \"states\": {\n    \"gameplay\": \"first-person 3D world view with the in-game HUD\"\n  },\n  \"steps\": [\n    { \"id\": \"ready\", \"title\": \"게임플레이 화면 확인\", \"timeoutSeconds\": 60, \"until\": { \"state\": \"gameplay\" } }\n  ]\n}\n";
    private GameRunSession? gameSession;
    private DispatcherTimer? gameTimer;
    private readonly List<string> gameSteps = [];
    private string gameStatus = "아직 실행하지 않았습니다.";
    private string? shownFrame, lastTarget, lastProfile, lastScenario, lastParty;
    private TextBlock? gameStatusBlock;
    private ListBox? gameStepList;
    private Image? gamePreview;
    private Bitmap? gameBitmap;
    private bool GameRunning => gameSession is { Running: true };
    private PilotSettings CurrentSettings => host.Service.Store.Get<PilotSettings>("settings", "default") ?? PilotSettings.Default;

    private Control RunPage()
    {
        Heading("게임 실행", "대상 게임에서 시나리오를 실행합니다. 입력은 조작 프로필을 따르고, 화면 판정은 로컬 Qwen이 합니다.");
        var targets = GameRunSession.Documents("targets"); var profiles = GameRunSession.Documents("profiles"); var scenarios = GameRunSession.Documents("scenarios");
        var target = Pick(targets, targets.FirstOrDefault(x => x.Path == lastTarget), "run-target");
        var profile = Pick(profiles, profiles.FirstOrDefault(x => x.Path == lastProfile), "run-profile");
        var scenario = Pick(scenarios, scenarios.FirstOrDefault(x => x.Path == lastScenario), "run-scenario");
        var exe = Text("", 12, "#AAAAAA");
        void ShowExe() { if (target.SelectedItem is DocFile t) { lastTarget = t.Path; var path = JsonNode.Parse(File.ReadAllText(t.Path))?["executable"]?.ToString(); exe.Text = string.IsNullOrWhiteSpace(path) ? "실행 파일 미지정 · exe 선택을 누르세요" : path; } }
        target.SelectionChanged += (_, _) => ShowExe(); ShowExe();
        profile.SelectionChanged += (_, _) => lastProfile = (profile.SelectedItem as DocFile)?.Path; scenario.SelectionChanged += (_, _) => lastScenario = (scenario.SelectedItem as DocFile)?.Path;
        var parties = new[] { new DocFile("", "사용 안 함 · 1인 실행") }.Concat(GameRunSession.Documents("parties")).ToArray();
        var party = Pick(parties, parties.FirstOrDefault(x => x.Path == lastParty), "run-party");
        DocFile? Party() => party.SelectedItem is DocFile { Path.Length: > 0 } p ? p : null;
        var partyNote = Text("", 12, "#AAAAAA");
        void ShowParty() { lastParty = Party()?.Path; partyNote.Text = Party() is null ? "" : "파티 문서의 대상 게임 · 조작 프로필 · 플레이어별 시나리오를 씁니다.\n창을 2×2로 띄우는 동안만 게임 화면 모드를 창 모드로 바꾸고 바로 되돌립니다.\n전체 화면을 덮으므로 Studio는 보조 모니터에서 보세요."; }
        party.SelectionChanged += (_, _) => ShowParty(); ShowParty();
        var attach = Track(new CheckBox { Content = Text("이미 실행 중인 게임 창에 연결", 20) }, "run-attach");
        var check = Text("시작 전 점검으로 문서 · 도구 · 모델 준비 상태를 확인하세요.", 12, "#BBBBBB");
        DocFile Selected(ComboBox box, string what) => box.SelectedItem as DocFile ?? throw new InvalidDataException(what + "을(를) 선택하세요.");
        gameStatusBlock = Text("", 20); gamePreview = new Image { Stretch = Stretch.Uniform, MaxHeight = 320, MinHeight = 180 }; shownFrame = null;
        gameStepList = Track(new ListBox { MinHeight = 140, MaxHeight = 300 }, "run-steps");
        var setup = Card(Stack(Text("구성", 20),
            Field("대상 게임", target), exe,
            Row(AsyncButton("exe 선택", async () =>
            {
                var t = Selected(target, "대상 게임"); var path = await ChooseFile("게임 실행 파일", ["*.exe"]); if (path is null) return;
                var doc = JsonNode.Parse(File.ReadAllText(t.Path)) as JsonObject ?? throw new InvalidDataException("대상 문서가 객체가 아닙니다.");
                doc["executable"] = path; doc["workingDirectory"] = Path.GetDirectoryName(path); File.WriteAllText(t.Path, doc.ToJsonString(Pretty)); ShowExe(); Message("대상 게임 실행 파일을 저장했습니다.");
            }, "run-exe"), Button("대상 폴더", () => OpenPath(GameRunSession.Folder("targets")))),
            Field("조작 프로필", profile), Field("시나리오", scenario), attach,
            Field("멀티 플레이 (파티)", party), partyNote,
            Row(AsyncButton("시작 전 점검", async () =>
            {
                var s = CurrentSettings; check.Text = "점검 중…";
                List<string> args = Party() is { } p ? ["check", "--party", p.Path] : ["check", "--target", Selected(target, "대상 게임").Path, "--profile", Selected(profile, "조작 프로필").Path, "--scenario", Selected(scenario, "시나리오").Path];
                var (_, output) = await GameRunSession.RunnerAsync([.. args, "--model", s.Model, "--api", s.Endpoint], TimeSpan.FromSeconds(60));
                check.Text = CheckSummary(output);
            }, "run-check"),
            Button("▶ 실행", () => { if (Party() is { } p) StartGameRun(p); else StartGameRun(Selected(target, "대상 게임"), Selected(profile, "조작 프로필"), Selected(scenario, "시나리오"), attach.IsChecked == true); }, "run-start"),
            Button("■ 중단", () => { gameSession?.Stop(); Message("중단 요청 · 입력 해제와 보고서 작성을 기다립니다."); }, "run-stop")),
            check,
            Text("실행 중에는 키보드와 마우스를 만지지 마세요. F8 또는 ■ 중단으로 멈춥니다.\n연결 모드는 이미 켜 둔 게임 창 하나에 입력합니다.", 12, "#AAAAAA")));
        var live = Card(Stack(Text("진행", 20), gameStatusBlock, gamePreview, gameStepList,
            Row(Button("보고서", () => OpenPath(Path.Combine(CurrentRun(), "report.html"))), Button("영상", () => OpenPath(Path.Combine(CurrentRun(), "gameplay.mp4"))),
                Button("실행 폴더", () => OpenPath(CurrentRun())), Button("기록 전체", () => Navigate("history")))));
        RenderGameRun();
        return Scroll(Columns(setup, live, "5*,6*"));
    }
    private string CurrentRun() => gameSession?.RunDirectory ?? throw new InvalidOperationException("이번 실행 기록이 없습니다. 실행 기록 메뉴를 확인하세요.");
    private void StartGameRun(DocFile target, DocFile profile, DocFile scenario, bool attach)
    {
        StartSession(() => GameRunSession.Solo(target, profile, scenario, CurrentSettings.Model, CurrentSettings.Endpoint, attach), $"게임 실행 시작 · {scenario.Title}" + (attach ? " · 연결 모드" : ""));
    }
    private void StartGameRun(DocFile party)
    {
        StartSession(() => GameRunSession.Party(party, CurrentSettings.Model, CurrentSettings.Endpoint), $"파티 실행 시작 · {party.Title} · F8 또는 전체 중단으로 멈춥니다");
    }
    private void StartSession(Func<GameRunSession> start, string message)
    {
        if (GameRunning || ActiveRun is { IsCompleted: false }) throw new InvalidOperationException("이미 실행 중입니다. 먼저 중단하거나 완료를 기다리세요.");
        gameSession = start();
        gameSteps.Clear(); gameStatus = "실행기 준비 중…";
        gameTimer?.Stop(); gameTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(500) }; gameTimer.Tick += (_, _) => PollGameRun(); gameTimer.Start();
        RenderGameRun(); Message(message);
    }
    private void PollGameRun()
    {
        if (gameSession is null) return;
        var finished = !gameSession.Running;
        foreach (var e in gameSession.ReadNewEvents()) ApplyGameEvent(e);
        if (finished) { gameTimer?.Stop(); Message("게임 실행 종료 · " + gameStatus); if (!gameStatus.StartsWith("종료") && !gameStatus.StartsWith("오류")) gameStatus = "실행기 종료 · " + gameSession.RunDirectory + ".process.log 확인"; }
        RenderGameRun();
    }
    private void ApplyGameEvent(JsonObject e)
    {
        string S(string key) => e[key]?.ToString() ?? "";
        var tag = S("role").Length > 0 ? $"[{S("role")}] " : "";  // Party events carry the player role.
        switch (S("phase"))
        {
            case "STEP": gameSteps.Add($"▶ {tag}{S("title")}"); gameStatus = tag + S("title"); break;
            case "STEP_RESULT":
                var line = $"{(S("status") == "PASSED" ? "OK" : "--")} {tag}{S("title")} · {S("status")} · {S("seconds")}s";
                var open = gameSteps.FindLastIndex(x => x.StartsWith("▶ " + tag)); if (open >= 0) gameSteps[open] = line; else gameSteps.Add(line); break;
            case "OBSERVE": gameStatus = $"{tag}{S("step")}\n화면 상태 {(S("state").Length > 0 ? S("state") : "-")} · 연속 {S("streak")}"; break;
            case "EXPLORE": gameStatus = $"{tag}{S("step")}\n탐색 {S("n")} · {S("action")} · {S("reason")}"; break;
            case "ACTION_SKIPPED" or "WAITING": gameSteps.Add($"   {tag}{S("message")}"); break;
            case "WAITING_FOR_WINDOW" or "WAITING_FOR_FOCUS" or "PARTY_READY": gameStatus = S("message"); break;
            case "ERROR": gameStatus = $"오류 · {tag}{S("error")}"; break;
            case "FINISHED": gameStatus = "종료 · " + S("result"); break;
        }
    }
    private void RenderGameRun()
    {
        if (section != "run" || gameStatusBlock is null || gameStepList is null || gamePreview is null) return;
        gameStatusBlock.Text = gameStatus;
        gameStepList.ItemsSource = gameSteps.ToArray(); gameStepList.SelectedIndex = gameStepList.ItemCount - 1;
        var frame = gameSession?.LatestFrame();
        if (frame is null || frame == shownFrame) return;
        try { var bitmap = new Bitmap(new MemoryStream(File.ReadAllBytes(frame))); gamePreview.Source = bitmap; gameBitmap?.Dispose(); gameBitmap = bitmap; shownFrame = frame; }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException) { }
    }

    private static string CheckSummary(string output)
    {
        try
        {
            var r = JsonNode.Parse(output) as JsonObject ?? throw new JsonException();
            var lines = new List<string> { r["ok"]?.GetValue<bool>() == true ? "준비됨" : "고칠 항목이 있습니다" };
            lines.AddRange((r["errors"] as JsonArray ?? []).Select(x => "오류 · " + x)); lines.AddRange((r["warnings"] as JsonArray ?? []).Select(x => "주의 · " + x));
            if (r["summary"] is JsonObject s && s["steps"] is not null) lines.Add($"{s["scenario"]} · {s["steps"]}단계 · 상태 {string.Join(", ", (s["states"] as JsonArray ?? []).Select(x => x?.ToString()))}");
            return string.Join("\n", lines);
        }
        catch (JsonException) { return output.Trim(); }
    }
    private static async Task<(bool Ok, string Text)> ValidateDraft(string kind, string json, string? profilePath)
    {
        JsonNode.Parse(json); // Syntax first, with the parser's line/column message.
        var temp = Path.Combine(Path.GetTempPath(), $"seungminqa-{Guid.NewGuid():N}.json"); await File.WriteAllTextAsync(temp, json);
        try
        {
            var args = new List<string> { "check" };
            if (kind == "profiles") args.AddRange(["--profile", temp]); else args.AddRange(["--scenario", temp, "--profile", profilePath ?? throw new InvalidDataException("검증에 사용할 조작 프로필을 선택하세요.")]);
            var (code, output) = await GameRunSession.RunnerAsync(args, TimeSpan.FromSeconds(30));
            return (code == 0, CheckSummary(output));
        }
        finally { File.Delete(temp); }
    }
    private static void SaveDocument(string path, string json) { if (File.Exists(path)) File.Copy(path, path + ".bak", true); File.WriteAllText(path, json); }
    private string NewDocument(string kind, string json, string stem)
    {
        var path = Path.Combine(GameRunSession.Folder(kind), $"{stem}-{DateTime.Now:MMdd-HHmmss}.json"); File.WriteAllText(path, json); return path;
    }
    private static string ActionText(JsonObject a)
    {
        var kind = ActionKinds.FirstOrDefault(a.ContainsKey) ?? "?"; var v = a[kind];
        return kind switch
        {
            "press" => v + (a["ms"] is JsonNode ms ? $" {ms}ms" : ""), "look" => "시점 " + v?.ToJsonString(), "clickText" => "클릭 '" + (v as JsonArray)?.FirstOrDefault() + "'",
            "clickAt" => "클릭 " + v?.ToJsonString(), "wait" => v + "ms 대기", "drag" => "끌기 " + v?["action"] + " " + v?["ms"] + "ms", "explore" => "Qwen 탐색 " + (v?["maxActions"] ?? 20) + "회", "aim" => "조준 '" + v?["target"] + "'" + (v?["press"] is JsonNode p ? " → " + p : ""), _ => "?"
        };
    }
    private static string ConditionText(JsonNode? c) => c is not JsonObject o ? "-" : string.Join(" & ", new[]
    {
        o["state"] is JsonNode s ? "상태 " + (s is JsonArray a ? string.Join("|", a) : s) : null, o["text"] is JsonArray t ? "글자 '" + t.FirstOrDefault() + "'" : null,
        o["log"] is JsonNode l ? "로그 /" + l + "/" : null, o["afterSeconds"] is JsonNode after ? after + "초 후" : null,
        o["all"] is JsonArray all ? "(" + string.Join(" & ", all.Select(ConditionText)) + ")" : null, o["any"] is JsonArray any ? "(" + string.Join(" | ", any.Select(ConditionText)) + ")" : null
    }.Where(x => x is not null));
    private static string[] StepLines(JsonNode? root) => (root?["steps"] as JsonArray ?? []).OfType<JsonObject>().Select((s, i) =>
        $"{i + 1:00} {s["title"] ?? s["id"]}\n    {((s["do"] as JsonArray)?.Count > 0 ? string.Join(", ", s["do"]!.AsArray().OfType<JsonObject>().Select(ActionText)) : "입력 없음")} → {ConditionText(s["until"])} · {s["timeoutSeconds"]}초" +
        (s["onTimeout"] is JsonNode t ? $" · 초과 시 {t}" : "") + (s["failIf"] is JsonNode f ? $" · 실패 {ConditionText(f)}" : "")).ToArray();

    private Control ScenariosPage()
    {
        Heading("시나리오", "단계마다 입력 행동과 완료 조건을 적습니다. Qwen은 화면을 정의된 상태 하나로 분류만 합니다.");
        var files = GameRunSession.Documents("scenarios"); var pick = Pick(files, files.FirstOrDefault(x => x.Path == lastScenario), "scenario-select");
        var profiles = GameRunSession.Documents("profiles"); var profile = Pick(profiles, profiles.FirstOrDefault(x => x.Path == lastProfile), "scenario-profile");
        var editor = Track(new TextBox { AcceptsReturn = true, FontFamily = new FontFamily("Consolas"), FontSize = 13, MinHeight = 460, MaxHeight = 640, TextWrapping = TextWrapping.NoWrap }, "scenario-json");
        var steps = Track(new ListBox { MinHeight = 160, MaxHeight = 420 }, "scenario-steps"); var states = Text("", 12, "#CCCCCC"); var result = Text("검증하면 결과가 여기에 표시됩니다.", 12, "#BBBBBB");
        var probe = Text("게임 스크린샷을 고르면 현재 상태 정의로 분류한 결과와 OCR 글자를 보여 줍니다.", 12, "#BBBBBB");
        void Summarize()
        {
            try { var root = JsonNode.Parse(editor.Text ?? ""); steps.ItemsSource = StepLines(root); states.Text = string.Join("\n", (root?["states"] as JsonObject ?? []).Select(x => $"{x.Key} · {x.Value}")); }
            catch (JsonException ex) { result.Text = "JSON 문법 오류 · " + ex.Message; }
        }
        void Load() { if (pick.SelectedItem is DocFile f) { lastScenario = f.Path; editor.Text = File.ReadAllText(f.Path); Summarize(); result.Text = "불러옴 · " + f.Name; } else editor.Text = ScenarioTemplate; }
        pick.SelectionChanged += (_, _) => Load(); profile.SelectionChanged += (_, _) => lastProfile = (profile.SelectedItem as DocFile)?.Path; editor.LostFocus += (_, _) => Summarize(); Load();
        var toolbar = Row(pick, Button("새로 만들기", () => { lastScenario = NewDocument("scenarios", ScenarioTemplate, "scenario"); Navigate("scenarios"); }, "scenario-new"),
            Button("복제", () => { if (pick.SelectedItem is DocFile f) { lastScenario = NewDocument("scenarios", editor.Text ?? "", Path.GetFileNameWithoutExtension(f.Path)); Navigate("scenarios"); } }),
            Button("폴더 열기", () => OpenPath(GameRunSession.Folder("scenarios"))));
        var actions = Row(AsyncButton("검증", async () => { Summarize(); result.Text = (await ValidateDraft("scenarios", editor.Text ?? "", (profile.SelectedItem as DocFile)?.Path)).Text; }, "scenario-validate"),
            AsyncButton("검증 · 저장", async () =>
            {
                var f = pick.SelectedItem as DocFile ?? throw new InvalidDataException("저장할 시나리오를 선택하세요.");
                var (ok, text) = await ValidateDraft("scenarios", editor.Text ?? "", (profile.SelectedItem as DocFile)?.Path); result.Text = text;
                if (!ok) throw new InvalidDataException("검증 오류를 고친 뒤 저장하세요.");
                SaveDocument(f.Path, editor.Text ?? ""); Summarize(); Message($"저장했습니다 · {f.Name} (이전 내용은 .bak)");
            }, "scenario-save"), Button("다시 읽기", Load));
        var classify = AsyncButton("스크린샷으로 상태 시험", async () =>
        {
            var frame = await ChooseFile("게임 스크린샷", ["*.png", "*.jpg", "*.jpeg"]); if (frame is null) return;
            JsonNode.Parse(editor.Text ?? ""); var temp = Path.Combine(Path.GetTempPath(), $"seungminqa-{Guid.NewGuid():N}.json"); await File.WriteAllTextAsync(temp, editor.Text);
            try
            {
                probe.Text = "분류 중…"; var s = CurrentSettings;
                var (code, output) = await GameRunSession.RunnerAsync(["classify", "--scenario", temp, "--frame", frame, "--ocr", "--model", s.Model, "--api", s.Endpoint], TimeSpan.FromSeconds(90));
                var r = code == 0 ? JsonNode.Parse(output) : null;
                probe.Text = r is null ? output.Trim().Split('\n').Last() : $"{Path.GetFileName(frame)}\n상태 {r["state"]} · {r["seconds"]}초\nOCR {r["text"]}";
            }
            finally { File.Delete(temp); }
        }, "scenario-classify");
        return Scroll(Stack(toolbar, Columns(
            Stack(Card(Stack(Text("단계", 20), steps)), Card(Stack(Text("화면 상태", 20), states)), Card(Stack(Text("상태 정의 시험", 20), classify, probe))),
            Card(Stack(Text("JSON", 20), Field("검증에 쓸 조작 프로필", profile), editor, actions, result)), "5*,6*")));
    }

    private Control ControlsPage()
    {
        Heading("조작 프로필", "시나리오의 행동 이름을 실제 키 · 마우스 입력에 연결합니다.");
        var files = GameRunSession.Documents("profiles"); var pick = Pick(files, files.FirstOrDefault(x => x.Path == lastProfile), "controls-select");
        var name = Input("", "controls-name"); var stepX = Number(160, 1, 2000, "controls-stepx"); var stepY = Number(80, 1, 2000, "controls-stepy");
        var panel = new StackPanel { Spacing = 8 }; var rows = new List<(TextBox Name, TextBox Keys, TextBox Buttons, NumericUpDown Ms)>(); var result = Text("", 12, "#BBBBBB");
        JsonObject document = [];
        void AddRow(string action, string keys, string buttons, int ms)
        {
            var n = Input(action); n.Width = 170; var k = Input(keys, placeholder: "w shift"); k.Width = 170; var b = Input(buttons, placeholder: "left"); b.Width = 130; var d = Number(ms, 20, 6000); d.Width = 140;
            var row = Row(n, k, b, d); var entry = (n, k, b, d); rows.Add(entry); row.Children.Add(Button("삭제", () => { rows.Remove(entry); panel.Children.Remove(row); })); panel.Children.Add(row);
        }
        void Load()
        {
            rows.Clear(); panel.Children.Clear(); if (pick.SelectedItem is not DocFile f) return; lastProfile = f.Path;
            document = JsonNode.Parse(File.ReadAllText(f.Path)) as JsonObject ?? []; name.Text = document["name"]?.ToString();
            stepX.Value = document["look"]?["stepX"]?.GetValue<int>() ?? 160; stepY.Value = document["look"]?["stepY"]?.GetValue<int>() ?? 80;
            foreach (var (key, value) in document["actions"] as JsonObject ?? [])
                AddRow(key, string.Join(" ", value?["keys"] as JsonArray ?? []), string.Join(" ", value?["buttons"] as JsonArray ?? []), value?["ms"]?.GetValue<int>() ?? 80);
        }
        string Build()
        {
            var o = document.DeepClone().AsObject(); o["name"] = Value(name); o["look"] = new JsonObject { ["stepX"] = Int(stepX), ["stepY"] = Int(stepY) };
            var actions = new JsonObject();
            foreach (var (n, k, b, d) in rows)
            {
                var a = new JsonObject(); var keys = Value(k).Split(' ', StringSplitOptions.RemoveEmptyEntries); var buttons = Value(b).Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (keys.Length > 0) a["keys"] = new JsonArray(keys.Select(x => (JsonNode?)x).ToArray()); if (buttons.Length > 0) a["buttons"] = new JsonArray(buttons.Select(x => (JsonNode?)x).ToArray());
                a["ms"] = Int(d); actions[Value(n)] = a;
            }
            o["actions"] = actions; return o.ToJsonString(Pretty);
        }
        pick.SelectionChanged += (_, _) => Load(); Load();
        Control Header(string text, int width) => new Border { Width = width, Child = Text(text, 12, "#AAAAAA") };
        return Scroll(Stack(Row(pick, Button("복제", () => { if (pick.SelectedItem is DocFile f) { lastProfile = NewDocument("profiles", Build(), Path.GetFileNameWithoutExtension(f.Path)); Navigate("controls"); } }),
                Button("폴더 열기", () => OpenPath(GameRunSession.Folder("profiles")))),
            Card(Stack(Field("프로필 이름", name), Row(Header("행동 이름", 170), Header("키 (공백 구분)", 170), Header("마우스 버튼", 130), Header("누르는 시간 ms", 140)), panel,
                Row(Button("+ 행동 추가", () => AddRow("new_action", "", "", 100), "controls-add")),
                Row(Field("시점 한 칸 X (look_left/right)", stepX), Field("시점 한 칸 Y (look_up/down)", stepY)),
                Row(AsyncButton("검증 · 저장", async () =>
                {
                    var f = pick.SelectedItem as DocFile ?? throw new InvalidDataException("프로필을 선택하세요."); var json = Build();
                    var (ok, text) = await ValidateDraft("profiles", json, null); result.Text = text; if (!ok) throw new InvalidDataException("검증 오류를 고친 뒤 저장하세요.");
                    SaveDocument(f.Path, json); Message($"저장했습니다 · {f.Name} (이전 내용은 .bak)");
                }, "controls-save")), result,
                Text("키: w a s d e f q r g t 1 2 3 4 space ctrl shift tab escape enter up down left right\n버튼: left right middle · 끌기처럼 길게 누르는 행동은 최대 6000ms\n행동 이름은 시나리오의 press / drag / explore에서 그대로 씁니다.", 12, "#AAAAAA")))));
    }

    private Control HistoryPage()
    {
        Heading("실행 기록", "실행마다 단계 결과, 영상, 게임 로그, 화면 증거가 폴더로 남습니다.");
        var runs = GameRunSession.History(); var list = Track(new ListBox { ItemsSource = runs, MinHeight = 240, MaxHeight = 560 }, "history-list");
        var detail = new ContentControl { Content = Text("아직 실행 기록이 없습니다.", 20) };
        list.SelectionChanged += (_, _) =>
        {
            if (list.SelectedItem is not GameRunSummary r) return;
            detail.Content = Stack(Text(r.Scenario, 20), Text(r.Status, 28), Text(r.Detail.Length > 0 ? r.Detail : "단계 결과가 없습니다.", 12, "#CCCCCC"),
                Row(Button("보고서", () => OpenPath(Path.Combine(r.Directory, "report.html")), "history-report"), Button("영상", () => OpenPath(Path.Combine(r.Directory, "gameplay.mp4"))),
                    Button("게임 로그", () => OpenPath(Path.Combine(r.Directory, "Player.log"))), Button("폴더", () => OpenPath(r.Directory))),
                Text(r.Directory, 12, "#888888"));
        };
        list.SelectedIndex = 0;
        return Scroll(Columns(Card(Stack(Text("최근 실행", 20), list)), Card(detail), "5*,6*"));
    }
}
