using Avalonia.Controls;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using SeungminQA.Pilot.Core;
using System.Security.Cryptography;

namespace SeungminQA.Pilot.Studio;

public partial class MainWindow
{
    private async Task<string?> ChooseFile(string title, string[] patterns)
    {
        var files = await StorageProvider.OpenFilePickerAsync(new FilePickerOpenOptions { Title = title, AllowMultiple = false,
            FileTypeFilter = [new FilePickerFileType(title) { Patterns = patterns }] });
        return files.FirstOrDefault()?.TryGetLocalPath();
    }
    private Control BuildsPage()
    {
        Heading("빌드 라이브러리", "실행 파일이 있는 폴더 전체를 SHA-256으로 지문화합니다. 등록만으로 실행하지 않습니다.");
        var builds = host.Service.Store.List<BuildDefinition>("build");
        var list = Track(new ListBox { ItemsSource = builds, MinHeight = 150, MaxHeight = 240 }, "build-list");
        var detail = Text("대상을 선택하면 경로와 지문이 표시됩니다.", 13);
        list.SelectionChanged += (_, _) => { if (list.SelectedItem is BuildDefinition b) detail.Text = $"{b.Name}\n종류: {b.Kind}\n경로: {b.Executable}\n파일: {b.Files.Length:N0}개\n빌드 지문: {b.ArtifactHash}\n인자: {string.Join(" | ", b.Arguments)}\n로그: {b.LogPath}"; };
        list.SelectedIndex = 0;
        var name = Input("", "build-name", "예: 개발 빌드 0917"); var exe = Input("", "build-exe", "C:\\Builds\\Game\\Game.exe");
        var args = Input("", "build-args", "인자 하나당 한 줄"); args.AcceptsReturn = true; args.Height = 90;
        var log = Input("", "build-log", "선택: Player.log 경로");
        var register = AsyncButton("폴더 검증 · 빌드 등록", async () =>
        {
            if (registration is not null) throw new InvalidOperationException("빌드 등록이 진행 중입니다.");
            registration = new();
            try
            {
                var b = await host.Service.RegisterAsync(Value(name), Value(exe), (args.Text ?? "").Split('\n', StringSplitOptions.RemoveEmptyEntries).Select(x => x.TrimEnd('\r')).ToArray(), Value(log), new Progress<string>(Message), registration.Token);
                Navigate("builds"); Message($"등록 완료: {b.Name} / {b.Files.Length}개 파일. 외부 실행은 후속 단계입니다.");
            }
            finally { registration.Dispose(); registration = null; }
        }, "build-register");
        return Scroll(Columns(Card(Stack(Text("등록된 대상", 19, bold: true), list, detail)), Card(Stack(Text("외부 빌드 추가", 19, bold: true),
            Field("빌드 이름", name), Field("Windows 실행 파일", exe), AsyncButton("실행 파일 찾기", async () => { var p = await ChooseFile("Windows 실행 파일", ["*.exe"]); if (p is not null) exe.Text = p; }),
            Field("실행 인자 · 한 줄에 한 개", args), Field("로그 경로", log), Row(register, Button("등록 취소", () => registration?.Cancel())),
            Text("현재 외부 빌드는 목록과 지문 저장까지만 지원합니다. 실제 게임 입력·캡처가 연결되기 전에는 실행이 차단됩니다.", 13, "#CCCCCC")))));
    }

    private Control ProfilesPage()
    {
        Heading("게임 프로필", "행동 이름과 키를 매핑하고, 이후 화면 탐지에 사용할 ROI 자산을 보관합니다.");
        var existing = host.Service.Store.List<GameProfile>("profile"); var selected = Pick(existing, existing.FirstOrDefault(), "profile-select");
        var name = Input("", "profile-name"); var controls = new StackPanel { Spacing = 9 }; var anchors = new StackPanel { Spacing = 8 };
        var rows = new List<(TextBox Name, ComboBox Key, ComboBox Mode, NumericUpDown Duration)>(); var assets = new List<AnchorDefinition>();
        var id = Documents.Id();
        void AddRow(ControlBinding c)
        {
            var n = Input(c.Name); n.MinWidth = 110; n.Width = 145; var key = Pick(Samples.Keys, c.Key); key.MinWidth = 130; key.Width = 130;
            var mode = Pick(new[] { "tap", "hold" }, c.Mode); mode.MinWidth = 100; mode.Width = 100; var duration = Number(c.DurationMs, 20, 500); duration.Width = 120;
            var row = Row(n, key, mode, duration); var entry = (n, key, mode, duration); rows.Add(entry);
            row.Children.Add(Button("삭제", () => { rows.Remove(entry); controls.Children.Remove(row); })); controls.Children.Add(row);
        }
        void RenderAssets()
        {
            anchors.Children.Clear();
            foreach (var asset in assets.ToArray()) anchors.Children.Add(Row(Text($"{asset.Name} · ROI {asset.X:0.00},{asset.Y:0.00},{asset.Width:0.00},{asset.Height:0.00}", 12), Button("제거", () => { assets.Remove(asset); RenderAssets(); })));
        }
        void Load(GameProfile p) { id = p.Id; name.Text = p.Name; rows.Clear(); controls.Children.Clear(); foreach (var c in p.Controls) AddRow(c); assets.Clear(); assets.AddRange(p.Anchors); RenderAssets(); }
        selected.SelectionChanged += (_, _) => { if (selected.SelectedItem is GameProfile p) Load(p); }; Load(existing.First());
        var anchorName = Input("화면 기준점"); var x = Number(0, 0, 1, step: 0.01m); var y = Number(0, 0, 1, step: 0.01m); var w = Number(1, 0.01m, 1, step: 0.01m); var h = Number(1, 0.01m, 1, step: 0.01m);
        return Scroll(Stack(Card(Stack(Row(selected, Button("복제하여 새 프로필", () => { id = Documents.Id(); name.Text = Value(name) + " 복사"; Message("새 프로필로 저장할 준비가 되었습니다."); }, "profile-clone")), Field("프로필 이름", name),
            Row(new Border { Width = 145, Child = Text("행동 이름", 12, "#AAAAAA") }, new Border { Width = 130, Child = Text("키", 12, "#AAAAAA") }, new Border { Width = 100, Child = Text("방식", 12, "#AAAAAA") }, Text("유지 시간(ms)", 12, "#AAAAAA")), controls, Button("+ 조작 추가", () => AddRow(new("NewAction", "E", "tap", 80))),
            Button("프로필 저장", () => { var p = host.Service.SaveProfile(new(id, 1, Value(name), rows.Select(r => new ControlBinding(Value(r.Name), (string)r.Key.SelectedItem!, (string)r.Mode.SelectedItem!, Int(r.Duration))).ToArray(), assets.ToArray())); var refreshed = host.Service.Store.List<GameProfile>("profile"); selected.ItemsSource = refreshed; selected.SelectedItem = refreshed.First(x => x.Id == p.Id); Message($"저장됨: {p.Name} v{p.Version}. 실행 중인 Run에는 적용하지 않습니다."); }, "profile-save"))),
            Card(Stack(Text("ROI 이미지 자산", 18, bold: true), Text("좌표는 0~1 정규화 값입니다. 현재는 자산 등록만 지원하며 앵커 탐지·좌표 클릭에는 사용하지 않습니다.", 13, "#CCCCCC"),
                Field("기준점 이름", anchorName), Row(Field("X", x), Field("Y", y), Field("너비", w), Field("높이", h)), anchors,
                AsyncButton("이미지 선택 · ROI 추가", async () =>
                {
                    if ((x.Value + w.Value) > 1 || (y.Value + h.Value) > 1) throw new InvalidDataException("ROI가 화면 경계를 벗어납니다.");
                    var path = await ChooseFile("ROI 이미지", ["*.png", "*.jpg", "*.jpeg"]); if (path is null) return;
                    var info = new FileInfo(path); if (info.Length > 20 * 1024 * 1024) throw new InvalidDataException("이미지는 20MiB 이하여야 합니다.");
                    var bytes = await File.ReadAllBytesAsync(path); using var image = new Bitmap(new MemoryStream(bytes));
                    var hash = Convert.ToHexStringLower(SHA256.HashData(bytes)); var folder = Path.Combine(host.DataDirectory, "assets"); Directory.CreateDirectory(folder);
                    var copy = Path.Combine(folder, hash + Path.GetExtension(path).ToLowerInvariant()); if (!File.Exists(copy)) await File.WriteAllBytesAsync(copy, bytes);
                    assets.Add(new(Value(anchorName), copy, hash, (double)x.Value!, (double)y.Value!, (double)w.Value!, (double)h.Value!)); RenderAssets(); Message("ROI를 추가했습니다. 프로필 저장을 눌러 확정하세요.");
                })))));
    }
}
