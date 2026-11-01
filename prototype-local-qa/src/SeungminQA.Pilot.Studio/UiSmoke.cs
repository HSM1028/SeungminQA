using Avalonia;
using Avalonia.Controls;
using Avalonia.Headless;
using Avalonia.Interactivity;
using Avalonia.Media;
using Avalonia.Threading;
using SeungminQA.Pilot.Adapters;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Studio;

internal static class UiSmoke
{
    public static int Run(string directory)
    {
        Directory.CreateDirectory(directory); var log = new List<string>();
        try
        {
            AppBuilder.Configure<PilotApp>().UseSkia().UseHeadless(new AvaloniaHeadlessPlatformOptions { UseHeadlessDrawing = false }).SetupWithoutStarting();
            using var host = new PilotHost(directory); var window = new MainWindow(host); window.Show();
            void Pump() { Dispatcher.UIThread.RunJobs(); Thread.Sleep(10); }
            void Until(Func<bool> condition, int seconds = 20) { var deadline = DateTime.UtcNow.AddSeconds(seconds); while (!condition()) { Pump(); if (DateTime.UtcNow > deadline) throw new TimeoutException("UI condition timed out"); } Pump(); }
            void Check(bool ok, string name) { if (!ok) throw new InvalidDataException(name); log.Add("PASS " + name); }
            void Click(string id) { ((Button)window.Elements[id]).RaiseEvent(new RoutedEventArgs(Button.ClickEvent)); Pump(); }
            void Shot(string name) { for (int i = 0; i < 5; i++) Pump(); using var frame = window.CaptureRenderedFrame() ?? throw new InvalidDataException("No rendered frame"); frame.Save(Path.Combine(directory, name + ".png")); }
            Shot("01-run");
            Check(new[] { "run-target", "run-profile", "run-check", "run-start", "run-stop" }.All(window.Elements.ContainsKey) && ((ComboBox)window.Elements["run-scenario"]).ItemCount > 0, "Game run page lists scenarios with check/start/stop");
            Check(((ComboBox)window.Elements["run-party"]).ItemCount >= 2, "Run page offers solo and party runs");
            Check(FontManager.Current.TryGetGlyphTypeface(new Typeface(window.FontFamily), out var glyph) && glyph.FamilyName.StartsWith("GalmuriMono9", StringComparison.Ordinal), "Embedded Galmuri pixel font loaded");
            File.WriteAllText(Path.Combine(directory, "font.txt"), glyph!.FamilyName);
            window.Width = 1080; window.Height = 720; Shot("01-run-compact"); window.Width = 1360; window.Height = 900;
            Click("nav-scenarios"); Check(((ListBox)window.Elements["scenario-steps"]).ItemCount > 0 && ((TextBox)window.Elements["scenario-json"]).Text!.Contains("\"steps\""), "Scenario JSON loads with step summary"); Shot("02-scenarios");
            Click("nav-controls"); Check(window.Elements.ContainsKey("controls-save") && ((TextBox)window.Elements["controls-name"]).Text!.Length > 0, "Control profile editor loads a profile"); Shot("03-controls");
            Click("nav-history"); Check(window.Elements.ContainsKey("history-list"), "Run history visible"); Shot("04-history");
            Click("nav-demo"); Click("demo-builds"); Check(((ListBox)window.Elements["build-list"]).ItemCount == 1, "Built-in target visible"); Shot("05-demo-builds");
            Click("demo-profiles"); Click("profile-clone"); ((TextBox)window.Elements["profile-name"]).Text = "GUI 시험 프로필"; Click("profile-save");
            Check(host.Service.Store.List<GameProfile>("profile").Count == 2, "Profile saved through GUI"); Shot("06-demo-profiles");
            Click("demo-routes"); Click("route-new"); ((TextBox)window.Elements["route-name"]).Text = "GUI 시험 경로"; Click("route-save");
            Check(host.Service.Store.Get<RouteDocument>("route", "GUI 시험 경로") is not null, "Route created through GUI");
            ((TextBox)window.Elements["node-id"]).Text = "renamed-menu"; Click("node-apply"); Click("route-save");
            Check(host.Service.Store.Get<RouteDocument>("route", "GUI 시험 경로")!.Route.Start == "renamed-menu", "Node rename updates start reference"); Shot("07-demo-routes");
            Click("nav-settings"); ((TextBox)window.Elements["settings-endpoint"]).Text = "http://example.com:1234"; Click("settings-save");
            Check(host.Service.Store.Get<PilotSettings>("settings", "default")!.Endpoint == PilotSettings.Default.Endpoint, "Remote inference endpoint rejected");
            Check(window.Elements.ContainsKey("settings-load-model"), "Model load button visible");
            ((TextBox)window.Elements["settings-endpoint"]).Text = PilotSettings.Default.Endpoint; Click("settings-save"); Shot("08-settings");
            Click("nav-demo"); ((ComboBox)window.Elements["campaign-route"]).SelectedItem = ((ComboBox)window.Elements["campaign-route"]).Items.OfType<RouteDocument>().First(r => r.Route.Id == Samples.Route.Route.Id);
            ((NumericUpDown)window.Elements["campaign-repeat"]).Value = 3; ((CheckBox)window.Elements["campaign-video"]).IsChecked = true;
            Click("campaign-check"); Shot("09-demo-campaign"); Click("campaign-start");
            Check(window.ActiveRun is not null, "GUI starts campaign"); Until(() => ((ListBox)window.Elements["live-events"]).ItemCount > 0);
            Click("live-pause"); Shot("10-demo-live-paused"); Click("live-resume");
            Until(() => window.LastResult is not null, 40); Check(window.LastResult!.Passed == 3 && window.LastResult.Failed == 0, "Three GUI repetitions pass");
            Check(window.LastResult.HumanIntervened >= 1, "Pause intervention is recorded"); Check(window.LastResult.VideoPath is not null, "FFmpeg slideshow generated");
            Click("demo-results"); Check(((ListBox)window.Elements["results-list"]).ItemCount == 1, "GUI result is persisted"); Shot("11-demo-results");
            Click("demo-campaign"); ((ComboBox)window.Elements["campaign-route"]).SelectedItem = ((ComboBox)window.Elements["campaign-route"]).Items.OfType<RouteDocument>().First(r => r.Route.Id == Samples.Route.Route.Id);
            ((CheckBox)window.Elements["campaign-fault"]).IsChecked = true; ((CheckBox)window.Elements["campaign-video"]).IsChecked = false; Click("campaign-start");
            Until(() => window.LastResult is not null); Check(window.LastResult!.Failed == 1 && window.LastResult.Passed == 0, "Injected fault produces failed result");
            Click("demo-results"); Shot("12-demo-failure");
            Click("demo-campaign"); ((NumericUpDown)window.Elements["campaign-repeat"]).Value = 100; ((CheckBox)window.Elements["campaign-video"]).IsChecked = false; Click("campaign-start"); Click("global-stop");
            Until(() => window.LastResult is not null); Check(window.LastResult!.Status == "Cancelled", "Global stop finalizes cancelled run");
            window.Close(); File.WriteAllLines(Path.Combine(directory, "ui-checks.txt"), log); Console.WriteLine(string.Join(Environment.NewLine, log)); return 0;
        }
        catch (Exception ex) { log.Add("FAIL " + ex); File.WriteAllLines(Path.Combine(directory, "ui-checks.txt"), log); Console.Error.WriteLine(ex); return 1; }
    }
}
