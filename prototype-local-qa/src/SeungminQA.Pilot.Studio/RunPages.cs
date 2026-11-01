using Avalonia.Controls;
using Avalonia.Media;
using Avalonia.Media.Imaging;
using Avalonia.Threading;
using SeungminQA.Pilot.Adapters;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Studio;

public partial class MainWindow
{
    private Control CampaignPage()
    {
        Heading("캠페인 설정", "저장된 프로필과 시나리오를 선택하세요. 시작 시 버전과 설정을 고정합니다.");
        var campaigns = host.Service.Store.List<CampaignDefinition>("campaign"); var chooser = Pick(campaigns, campaigns.FirstOrDefault());
        var name = Input("시험 환경 반복 검증", "campaign-name"); var id = Documents.Id();
        var builds = host.Service.Store.List<BuildDefinition>("build"); var profiles = host.Service.Store.List<GameProfile>("profile"); var routes = host.Service.Store.List<RouteDocument>("route");
        var build = Pick(builds, builds.First(b => b.Kind == TargetKind.BuiltinHarness), "campaign-build"); var profile = Pick(profiles, profiles.FirstOrDefault(), "campaign-profile"); var route = Pick(routes, routes.FirstOrDefault(), "campaign-route");
        var repeat = Number(3, 1, 100, "campaign-repeat"); var maximum = Number(60, 5, 3600, "campaign-deadline"); var failures = Number(1, 1, 100, "campaign-failures");
        var fault = Track(new CheckBox { Content = Text("시험 결함 주입 · 시작 시 오류 화면", 20), IsChecked = false }, "campaign-fault");
        var vision = Track(new CheckBox { Content = Text("로컬 모델로 화면 상태 대조", 20), IsChecked = false }, "campaign-vision");
        var video = Track(new CheckBox { Content = Text("증거 프레임을 슬라이드 영상으로 저장", 20), IsChecked = true }, "campaign-video");
        CampaignDefinition Read() => new(id, Value(name), (build.SelectedItem as BuildDefinition ?? throw new InvalidDataException("대상 빌드를 선택하세요.")).Id, (profile.SelectedItem as GameProfile ?? throw new InvalidDataException("프로필을 선택하세요.")).Id, (route.SelectedItem as RouteDocument ?? throw new InvalidDataException("시나리오를 선택하세요.")).Route.Id, Int(repeat), Int(maximum), Int(failures), fault.IsChecked == true, vision.IsChecked == true, video.IsChecked == true);
        void Load(CampaignDefinition c) { id = c.Id; name.Text = c.Name; build.SelectedItem = builds.FirstOrDefault(x => x.Id == c.BuildId); profile.SelectedItem = profiles.FirstOrDefault(x => x.Id == c.ProfileId); route.SelectedItem = routes.FirstOrDefault(x => x.Route.Id == c.RouteId); repeat.Value = c.Repetitions; maximum.Value = c.MaximumSeconds; failures.Value = c.StopAfterFailures; fault.IsChecked = c.InjectFault; vision.IsChecked = c.UseLocalVision; video.IsChecked = c.EncodeVideo; }
        chooser.SelectionChanged += (_, _) => { if (chooser.SelectedItem is CampaignDefinition c) Load(c); };
        var preflight = Text("시작 전 검증으로 지원 여부와 실행 지문을 확인할 수 있습니다.", 13, "#BBBBBB");
        return Scroll(Columns(Card(Stack(Text("실행 구성", 19, bold: true), Row(chooser, Button("선택 캠페인 불러오기", () => { if (chooser.SelectedItem is CampaignDefinition c) Load(c); })), Field("캠페인 이름", name), Field("대상 빌드", build), Field("게임 프로필", profile), Field("시나리오", route),
            Columns(Field("반복 횟수", repeat), Field("전체 기한(초)", maximum)), Field("실패 반복 상한", failures), Button("캠페인 저장", () => { host.Service.SaveCampaign(Read()); Message("캠페인을 저장했습니다."); }, "campaign-save"))),
            Card(Stack(Text("관측과 실행 옵션", 19, bold: true), fault, vision, video,
                Text("모델을 끄면 시험 환경의 상태와 명시적인 규칙으로 실행합니다. 모델을 켜도 게임 버그를 자동 확정하지 않습니다.\n첫 모델 로딩은 단계 기한보다 오래 걸릴 수 있으므로 설정 화면에서 먼저 예열하세요.", 13, "#BBBBBB"),
                Button("시작 전 검증", () => { var s = host.Service.Resolve(Read()); preflight.Text = $"준비됨 · {s.Route.Nodes.Length}단계\n프로필 v{s.Profile.Version} / 경로 v{s.Route.Route.Version}\nRun 계획 SHA-256\n{s.PlanHash}"; }, "campaign-check"), preflight,
                Button("▶ 캠페인 시작", () => StartCampaign(Read()), "campaign-start"),
                Text("이번 단계의 입력은 내장 환경의 의미 행동입니다. 외부 게임 키 입력, 포커스 변경, OS 전역 키보드 제어는 수행하지 않습니다.", 13, "#CCCCCC")))));
    }
    private void StartCampaign(CampaignDefinition campaign)
    {
        if (GameRunning || ActiveRun is { IsCompleted: false }) throw new InvalidOperationException("이미 실행 중입니다. 먼저 중단하거나 완료를 기다리세요.");
        var specification = host.Service.Resolve(campaign); host.Service.SaveCampaign(campaign);
        runControl?.Dispose(); runControl = new(); var control = runControl;
        liveEvents.Clear(); latest = null; LastResult = null; Navigate("live");
        var progress = new Progress<RunProgress>(p =>
        {
            if (p.RunId != specification.RunId) return;
            latest = p; if (p.Event is not null) liveEvents.Add(p.Event); RenderProgress();
        });
        ActiveRun = Task.Run(() => host.Runner.RunAsync(specification, control, progress));
        _ = FinishRun(ActiveRun);
        Message($"실행 시작 · {specification.RunId} · 설정 고정됨");
    }
    private async Task FinishRun(Task<RunResult> task)
    {
        try { LastResult = await task; Message($"실행 마감: {LastResult.Status} / 성공 {LastResult.Passed}, 실패 {LastResult.Failed}, 취소 {LastResult.Cancelled}"); RenderProgress(); }
        catch (Exception ex) { Message("실행 저장/환경 오류: " + ex.Message); if (runInfo is not null) runInfo.Text = "실행 오류: " + ex.Message; }
        finally { if (closeAfterStop) Close(); }
    }
    private Control LivePage()
    {
        Heading("실행 현황", "새 관측을 확인한 뒤 다음 단계로 진행합니다. 일시정지는 단계 사이에서 적용됩니다.");
        runImage = new Image { Stretch = Stretch.Uniform, MaxHeight = 400, MinHeight = 210 };
        runInfo = Text("실행 대기 · 캠페인 설정에서 시작하세요.", 14);
        runEvents = Track(new ListBox { MinHeight = 130, MaxHeight = 240 }, "live-events");
        var result = Scroll(Stack(Card(Stack(runInfo, runImage)),
            Row(Button("Ⅱ 일시정지", () => { if (ActiveRun is { IsCompleted: false }) { runControl?.Pause(); Message("일시정지 요청 · 현재 반복은 사용자 개입으로 기록됩니다."); } }, "live-pause"),
                Button("▶ 계속", () => { runControl?.Resume(); Message("실행 재개 요청"); }, "live-resume"), Button("■ 중단", () => runControl?.Stop(), "live-stop"), Button("결과 보기", () => Navigate("results"))),
            Card(Stack(Text("단계 시간선", 18, bold: true), runEvents)))); RenderProgress(); return result;
    }
    private void RenderProgress()
    {
        if (section != "live" || runInfo is null) return;
        if (latest is not null)
        {
            runInfo.Text = $"반복 {latest.Iteration}/{latest.Total}  ·  {latest.Node}  ·  {latest.Phase}\n상태: {latest.Observation?.State ?? "Unknown"} / 이동 위치: {latest.Observation?.Position ?? 0}";
            if (latest.Vision is not null) runInfo.Text += $"\n로컬 모델: {latest.Vision.State} / {latest.Vision.ElapsedSeconds:0.00}초 / {latest.Vision.Error}";
            if (latest.Observation is not null && runImage is not null)
            {
                try { var bitmap = new Bitmap(latest.Observation.FramePath); runImage.Source = bitmap; var previous = previewBitmap; previewBitmap = bitmap; previous?.Dispose(); }
                catch (IOException ex) { Message("미리보기 읽기 오류: " + ex.Message); }
            }
        }
        if (LastResult is not null) runInfo.Text = $"{LastResult.Status} · 성공 {LastResult.Passed} / 실패 {LastResult.Failed} / 취소 {LastResult.Cancelled} / 사용자 개입 {LastResult.HumanIntervened}\n내장 시험 환경의 결과입니다. 실제 게임 수용 시험은 미실행입니다.";
        if (runEvents is not null) { runEvents.ItemsSource = liveEvents.TakeLast(150).Select(e => $"#{e.Iteration}  {e.NodeId} · {e.Status} · {e.State} · {e.Message}").ToArray(); runEvents.SelectedIndex = runEvents.ItemCount - 1; }
    }
    private Control ResultsPage()
    {
        Heading("실행 결과", "고정된 실행 구성, 단계 시간선, PNG 증거와 보고서를 확인하세요.");
        var results = host.Service.Store.List<RunResult>("run"); var list = Track(new ListBox { ItemsSource = results, MinHeight = 240, MaxHeight = 520 }, "results-list"); var detail = new ContentControl { Content = Text("저장된 실행이 없습니다.") };
        list.SelectionChanged += (_, _) =>
        {
            if (list.SelectedItem is not RunResult r) return;
            detail.Content = Stack(Text(r.Name, 21, bold: true), Text(r.Status, 28, r.Failed > 0 ? "#FFFFFF" : "#FFFFFF", true),
                Text($"성공 {r.Passed}   실패 {r.Failed}   취소 {r.Cancelled}\n사용자 개입 {r.HumanIntervened}회 (자동 성공과 별도 해석)\n경과 {(r.FinishedAt - r.StartedAt).TotalSeconds:0.00}초 / 이벤트 {r.Events.Length}개", 14),
                Text("증거 수준\n" + r.EvidenceLevel, 12, "#CCCCCC"), Text("Run ID: " + r.RunId, 12),
                Row(Button("HTML 보고서 열기", () => OpenPath(r.ReportPath), "results-report"), Button("증거 폴더", () => OpenPath(r.Directory))),
                r.VideoPath is null ? Text("영상: " + (r.VideoError ?? "생성 안 함"), 12) : Button("프레임 슬라이드 영상", () => OpenPath(r.VideoPath)),
                Text("게임 녹화 영상이 아니라 저장된 시험 프레임을 묶은 영상입니다. Checkpoint는 실행 책갈피이며 게임 저장 상태를 복원하지 않습니다.", 13, "#AAAAAA"));
        }; list.SelectedIndex = 0;
        return Scroll(Columns(Card(Stack(Text("실행 기록", 18, bold: true), list)), Card(detail)));
    }
    private Control SettingsPage()
    {
        Heading("설정 · 모델", "이 PC의 LM Studio(127.0.0.1)만 연결합니다. 게임 실행과 데모가 같은 모델 식별자를 씁니다.");
        var current = host.Service.Store.Get<PilotSettings>("settings", "default") ?? PilotSettings.Default;
        var endpoint = Input(current.Endpoint, "settings-endpoint"); var model = Input(current.Model, "settings-model"); var timeout = Number(current.ModelTimeoutSeconds, 1, 120); var disk = Number(current.MaxDiskMiB, 32, 102400);
        var response = Text("연결 확인을 실행하세요.", 13); PilotSettings Read() => new(Value(endpoint), Value(model), Int(timeout), Int(disk));
        return Scroll(Columns(Card(Stack(Field("API 주소 · http://127.0.0.1:포트", endpoint), Field("모델 식별자", model), Field("모델 요청 기한(초)", timeout), Field("Run 프레임 수집 중단 기준(MiB) · 보고서/영상 별도", disk),
            Button("설정 저장", () => { host.Service.SaveSettings(Read()); Message("설정을 저장했습니다. 다음 Run부터 적용합니다."); }, "settings-save"),
            AsyncButton("LM Studio 켜기 · 모델 로드", async () => { Validation.Require(Validation.Settings(Read())); response.Text = "LM Studio 서버와 모델을 준비하는 중…"; response.Text = await GameRunSession.LoadModelAsync(Read().Model, Read().Endpoint); }, "settings-load-model"),
            AsyncButton("API 연결 확인", async () => { Validation.Require(Validation.Settings(Read())); response.Text = await host.Vision.CheckAsync(Read(), CancellationToken.None); }, "settings-check"),
            AsyncButton("시험 이미지로 모델 확인", async () =>
            {
                Validation.Require(Validation.Settings(Read())); response.Text = "시험 이미지 요청 중…"; var folder = Path.Combine(host.DataDirectory, "model-probes", Documents.Id()); Directory.CreateDirectory(folder);
                await using var arena = new TestArena(false); var frame = await arena.ObserveAsync(folder, CancellationToken.None); var result = await host.Vision.ObserveAsync(frame, Read(), CancellationToken.None);
                await File.WriteAllTextAsync(Path.Combine(folder, "result.json"), Documents.Encode(new { Frame = frame, Prediction = result }));
                response.Text = $"예상: MainMenu / 모델: {result.State}\n{result.ElapsedSeconds:0.00}초\n{result.Error ?? string.Join(", ", result.VisibleText)}\n합성 이미지의 모델 검사이며 게임 인식 성능을 보장하지 않습니다.";
            }, "settings-probe"), response)), Card(Stack(Text("권장 시작 순서", 20, bold: true),
                Text($"1. 'LM Studio 켜기 · 모델 로드'를 누릅니다.\n   ({GameRunSession.LmStudioModelKey}를 위 모델 식별자로 1시간 로드)\n2. 'API 연결 확인'으로 응답을 확인합니다.\n3. 게임 실행 화면에서 '시작 전 점검'을 누릅니다.", 14),
                Text("Qwen은 화면을 시나리오의 상태 하나로 분류하거나, 탐색 단계에서 허용된 행동 하나만 고릅니다. 키 입력과 완료 조건은 시나리오와 조작 프로필이 정합니다.", 14, "#BBBBBB"),
                Text("원격 추론이나 프론티어 모델 대체 경로는 없습니다.", 13, "#CCCCCC"),
                Button("로컬 데이터 폴더 열기", () => OpenPath(host.DataDirectory))))));
    }
}
