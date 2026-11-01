using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Media;
using Avalonia.Threading;
using SeungminQA.Pilot.Adapters;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Studio;

public sealed partial class MainWindow : Window
{
    private readonly PilotHost host;
    private readonly ContentControl page = new();
    private readonly TextBlock status = new() { TextWrapping = TextWrapping.Wrap, Foreground = Brush("#AAAAAA"), FontSize = 10 };
    private readonly TextBlock pageTitle = new() { FontSize = 40, FontWeight = FontWeight.Normal, Foreground = Brush("#FFFFFF") };
    private readonly TextBlock location = new() { FontSize = 10, LetterSpacing = 2, Foreground = Brush("#AAAAAA"), Text = "SEUNGMINQA / HOME" };
    private readonly TextBlock pageSubtitle = new() { FontSize = 20, Foreground = Brush("#CCCCCC"), Margin = new(0, 12, 0, 0), TextWrapping = TextWrapping.Wrap };
    private string section = "home";
    public Dictionary<string, Control> Elements { get; } = new();
    public Task<RunResult>? ActiveRun { get; private set; }
    public RunResult? LastResult { get; private set; }
    private RunControl? runControl;
    private CancellationTokenSource? registration;
    private RunProgress? latest;
    private readonly List<StepEvent> liveEvents = [];
    private Avalonia.Media.Imaging.Bitmap? previewBitmap;
    private Image? runImage;
    private TextBlock? runInfo;
    private ListBox? runEvents;
    private bool closeAfterStop;
    public MainWindow(PilotHost host, string? startupNotice = null)
    {
        this.host = host;
        Title = "SeungminQA — Pixel Studio"; Width = 1360; Height = 900; MinWidth = 1080; MinHeight = 720;
        FontFamily = new("avares://SeungminQA/Assets/Fonts#GalmuriMono9"); FontSize = 20; Background = Brush("#191919");
        UseLayoutRounding = true;
        RenderOptions.SetTextRenderingMode(this, TextRenderingMode.Alias);
        var shell = new Grid { ColumnDefinitions = new("246,*"), RowDefinitions = new("*,Auto") };
        var nav = new StackPanel { Spacing = 6, Margin = new(18, 28) };
        nav.Children.Add(Text("S E U N G M I N Q A", 10, "#F4F4F4"));
        nav.Children.Add(Text("게임 테스트", 20, "#FFFFFF"));
        nav.Children.Add(new PixelRule { Margin = new(0, 18, 0, 18) });
        var navIndex = 0;
        foreach (var (key, title) in new[] { ("run", "게임 실행"), ("scenarios", "시나리오"), ("controls", "조작 프로필"), ("history", "실행 기록"), ("settings", "설정 · 모델"), ("demo", "내장 시험 데모") })
        {
            var label = $"{++navIndex:00} {title}";
            var b = Button(label, () => Navigate(key), "nav-" + key); b.Content = label; b.HorizontalAlignment = HorizontalAlignment.Stretch; b.HorizontalContentAlignment = HorizontalAlignment.Left; b.Padding = new(8, 12); b.BorderThickness = new(2, 0, 0, 0); nav.Children.Add(b);
        }
        nav.Children.Add(new PixelRule { Margin = new(0, 18, 0, 18) }); nav.Children.Add(Text("LOCAL MODEL", 10, "#AAAAAA")); nav.Children.Add(Text(CurrentSettings.Model, 10, "#FFFFFF"));
        nav.Children.Add(Text("문서 폴더 qa/targets · profiles · scenarios", 10, "#AAAAAA"));
        var side = new Border { Background = Brush("#171717"), BorderBrush = Brush("#353535"), BorderThickness = new(0, 0, 1, 0), Child = new ScrollViewer { Content = nav } }; shell.Children.Add(side);
        var main = new Grid { RowDefinitions = new("Auto,*"), Margin = new(36, 28, 26, 16) }; Grid.SetColumn(main, 1);
        var commandLine = new Grid { ColumnDefinitions = new("*,Auto"), Margin = new(0, 0, 0, 20) }; commandLine.Children.Add(location);
        var badge = Text("LOCAL", 10, "#AAAAAA"); Grid.SetColumn(badge, 1); commandLine.Children.Add(badge);
        var header = Stack(commandLine, pageTitle, pageSubtitle); header.Spacing = 4; header.Margin = new(0, 0, 0, 28); main.Children.Add(header); Grid.SetRow(page, 1); main.Children.Add(page); shell.Children.Add(main);
        var footer = new Grid { ColumnDefinitions = new("*,Auto"), Margin = new(18, 10) }; footer.Children.Add(status);
        var stop = Button("전체 중단", () => { runControl?.Stop(); gameSession?.Stop(); Message("중단 요청 · 입력 해제와 결과 저장을 기다립니다."); }, "global-stop"); stop.Classes.Add("stop"); Grid.SetColumn(stop, 1); footer.Children.Add(stop);
        var footerBorder = new Border { Background = Brush("#191919"), BorderBrush = Brush("#353535"), BorderThickness = new(0, 1, 0, 0), Child = footer }; Grid.SetRow(footerBorder, 1); Grid.SetColumnSpan(footerBorder, 2); shell.Children.Add(footerBorder);
        var screen = new Grid { RowDefinitions = new("Auto,*"), Background = Brush("#191919") };
        var masthead = Text("S E U N G M I N Q A    /    G A M E   T E S T I N G", 10, "#F4F4F4");
        screen.Children.Add(new Border { Padding = new(24, 14), BorderBrush = Brush("#444444"), BorderThickness = new(0, 0, 0, 1), Child = masthead });
        Grid.SetRow(shell, 1); screen.Children.Add(shell); Content = screen;
        Closing += (_, e) =>
        {
            registration?.Cancel(); gameTimer?.Stop(); if (GameRunning) gameSession?.Stop();
            if (ActiveRun is { IsCompleted: false }) { e.Cancel = true; closeAfterStop = true; runControl?.Stop(); Message("실행을 안전하게 마감한 뒤 창을 닫습니다."); }
            else { previewBitmap?.Dispose(); gameBitmap?.Dispose(); }
        };
        Navigate("run"); Message("준비됨 · 로컬 저장소 " + host.DataDirectory + (startupNotice is null ? "" : " · " + startupNotice));
    }
    // The built-in Test Arena pages stay reachable as one demo group with its own tab row.
    private static readonly (string Key, string Title)[] DemoPages = [("campaign", "캠페인"), ("live", "실행 현황"), ("results", "결과"), ("routes", "DSL 경로"), ("profiles", "프로필"), ("builds", "빌드")];
    public void Navigate(string key)
    {
        if (key == "demo") key = "campaign";
        var demo = DemoPages.Any(p => p.Key == key);
        section = key; runImage = null; runInfo = null; runEvents = null; gameStatusBlock = null; gameStepList = null; gamePreview = null;
        location.Text = (demo ? "DEMO / " : "") + key.ToUpperInvariant();
        var navKey = "nav-" + (demo ? "demo" : key);
        foreach (var entry in Elements.Where(x => x.Key.StartsWith("nav-"))) if (entry.Value is Button b) { var active = entry.Key == navKey; b.Background = Brush(active ? "#292929" : "#171717"); b.Foreground = Brush(active ? "#FFFFFF" : "#C0C0C0"); b.BorderBrush = Brush(active ? "#FFFFFF" : "#171717"); }
        var copy = Elements.Keys.Where(x => !x.StartsWith("nav-") && x != "global-stop").ToArray(); foreach (var id in copy) Elements.Remove(id);
        Control content = key switch { "scenarios" => ScenariosPage(), "controls" => ControlsPage(), "history" => HistoryPage(), "settings" => SettingsPage(), "builds" => BuildsPage(), "profiles" => ProfilesPage(), "routes" => RoutesPage(), "campaign" => CampaignPage(), "live" => LivePage(), "results" => ResultsPage(), _ => RunPage() };
        if (!demo) { page.Content = content; return; }
        var tabs = Row(DemoPages.Select(p => { var b = Button(p.Title, () => Navigate(p.Key), "demo-" + p.Key); if (p.Key == key) b.BorderBrush = Brush("#FFFFFF"); return (Control)b; }).ToArray());
        var bar = Stack(Text("내장 Test Arena 데모 · 실제 게임이 아닌 합성 화면에서 DSL 실행 흐름을 시연합니다.", 12, "#AAAAAA"), tabs); bar.Margin = new(0, 0, 0, 16);
        var shell = new DockPanel(); DockPanel.SetDock(bar, Dock.Top); shell.Children.Add(bar); shell.Children.Add(content); page.Content = shell;
    }
    private void Heading(string title, string subtitle) { pageTitle.Text = title; pageSubtitle.Text = subtitle; }
    private void Message(string text) { status.Text = text; }
    private static IBrush Brush(string value) => new SolidColorBrush(Color.Parse(value));
    private static TextBlock Text(string text, double size = 14, string color = "#F4F4F4", bool bold = false) => new() { Text = text, FontSize = size <= 12 ? 10 : size < 24 ? 20 : size, Foreground = Brush(color), FontWeight = FontWeight.Normal, TextWrapping = TextWrapping.Wrap, LineHeight = size <= 12 ? 18 : size < 24 ? 32 : size * 1.5 };
    private static StackPanel Stack(params Control[] items) { var p = new StackPanel { Spacing = 10 }; foreach (var x in items) p.Children.Add(x); return p; }
    private static WrapPanel Row(params Control[] items) { var p = new WrapPanel { Orientation = Orientation.Horizontal, ItemSpacing = 10, LineSpacing = 10 }; foreach (var x in items) p.Children.Add(x); return p; }
    private static Border Card(Control child) => new() { BorderBrush = Brush("#505050"), BorderThickness = new(0, 1, 0, 0), Padding = new(0, 18, 0, 0), Margin = new(0, 0, 8, 18), Child = child };
    private static ScrollViewer Scroll(Control control) => new() { Content = control, HorizontalScrollBarVisibility = Avalonia.Controls.Primitives.ScrollBarVisibility.Disabled };
    private T Track<T>(T control, string? name) where T : Control { if (name is not null) { control.Name = name; Elements[name] = control; } return control; }
    private Button Button(string text, Action action, string? name = null)
    {
        var b = Track(new Button { Content = text, Padding = new(12, 10), CornerRadius = new(0) }, name);
        b.Click += (_, _) => { try { action(); } catch (Exception ex) { Message(ex.Message); } }; return b;
    }
    private Button AsyncButton(string text, Func<Task> action, string? name = null)
    {
        var b = Track(new Button { Content = text, Padding = new(12, 10), CornerRadius = new(0) }, name);
        b.Click += async (_, _) => { b.IsEnabled = false; try { await action(); } catch (Exception ex) { Message(ex.Message); } finally { b.IsEnabled = true; } }; return b;
    }
    private TextBox Input(string value = "", string? name = null, string? placeholder = null) => Track(new TextBox { Text = value, Watermark = placeholder, MinWidth = 160, Padding = new(10, 8) }, name);
    private NumericUpDown Number(decimal value, decimal min, decimal max, string? name = null, decimal step = 1) => Track(new NumericUpDown { Value = value, Minimum = min, Maximum = max, Increment = step, FormatString = step < 1 ? "0.00" : "0", MinWidth = 100 }, name);
    private ComboBox Pick<T>(IEnumerable<T> values, T? selected, string? name = null)
    { var c = Track(new ComboBox { ItemsSource = values.ToArray(), MinWidth = 160, HorizontalAlignment = HorizontalAlignment.Stretch }, name); c.SelectedItem = selected; if (c.SelectedIndex < 0) c.SelectedIndex = 0; return c; }
    private static Control Field(string title, Control editor) => Stack(Text(title, 12, "#AAAAAA"), editor);
    private static Grid Columns(Control left, Control right, string widths = "*,*") { var g = new Grid { ColumnDefinitions = new(widths) }; left.Margin = new(0, 0, 18, 0); Grid.SetColumn(right, 1); g.Children.Add(left); g.Children.Add(right); return g; }
    private static string Value(TextBox input) => input.Text?.Trim() ?? "";
    private static int Int(NumericUpDown n) => checked((int)(n.Value ?? throw new InvalidDataException("숫자를 입력하세요.")));
    private static void OpenPath(string path) { if (!File.Exists(path) && !Directory.Exists(path)) throw new FileNotFoundException("경로가 없습니다.", path); System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo(path) { UseShellExecute = true }); }
}
