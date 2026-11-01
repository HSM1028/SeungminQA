using Avalonia;
using Avalonia.Controls.ApplicationLifetimes;
using Avalonia.Headless;
using Avalonia.Styling;
using Avalonia.Themes.Fluent;
using Avalonia.Markup.Xaml.Styling;
using SeungminQA.Pilot.Adapters;

namespace SeungminQA.Pilot.Studio;

internal static class Program
{
    private static readonly string LocalData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
    public static string DataDirectory = Path.Combine(LocalData, "SeungminQA", "Pilot");
    // Data folder used before the 2026-10-27 rename. Copied once into DataDirectory, never modified.
    private static readonly string LegacyDataDirectory = Path.Combine(LocalData, "SentinelQA", "Pilot");
    public static string? StartupNotice;
    [STAThread]
    public static int Main(string[] args)
    {
        var dataIndex = Array.IndexOf(args, "--data");
        var customData = dataIndex >= 0 && dataIndex + 1 < args.Length;
        if (customData) DataDirectory = Path.GetFullPath(args[dataIndex + 1]);
        if (args.Contains("--ui-test")) return UiSmoke.Run(DataDirectory);
        if (!customData)
        {
            try { if (LegacyDataMigration.CopyIfNeeded(LegacyDataDirectory, DataDirectory)) StartupNotice = "이전 데이터를 " + LegacyDataDirectory + "에서 복사했습니다 · 원본 유지"; }
            catch (Exception ex)
            {
                // Report beside the data folder, not inside it, so the copy is retried on the next start.
                var parent = Path.GetDirectoryName(DataDirectory)!; Directory.CreateDirectory(parent);
                File.WriteAllText(Path.Combine(parent, "startup-error.txt"), ex.ToString()); return 1;
            }
        }
        try { Build().StartWithClassicDesktopLifetime(args); return 0; }
        catch (Exception ex) { Directory.CreateDirectory(DataDirectory); File.WriteAllText(Path.Combine(DataDirectory, "startup-error.txt"), ex.ToString()); return 1; }
    }
    public static AppBuilder Build() => AppBuilder.Configure<PilotApp>().UsePlatformDetect().LogToTrace();
}
public sealed class PilotApp : Avalonia.Application
{
    private PilotHost? host;
    public override void Initialize()
    {
        RequestedThemeVariant = ThemeVariant.Dark;
        Styles.Add(new FluentTheme());
        Styles.Add(new StyleInclude(new Uri("avares://SeungminQA/")) { Source = new Uri("avares://SeungminQA/TerminalTheme.axaml") });
    }
    public override void OnFrameworkInitializationCompleted()
    {
        if (ApplicationLifetime is IClassicDesktopStyleApplicationLifetime desktop)
        {
            host = new(Program.DataDirectory); desktop.MainWindow = new MainWindow(host, Program.StartupNotice);
            desktop.Exit += (_, _) => host.Dispose();
        }
        base.OnFrameworkInitializationCompleted();
    }
}
