using System.Security.Cryptography;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;
using SkiaSharp;

namespace SeungminQA.Pilot.Adapters;

public sealed class TestArena(bool injectFault) : ITestTarget
{
    private string state = "MainMenu";
    private int position;
    public bool Holding { get; private set; }
    public int ReleaseCount { get; private set; }
    public async Task ApplyAsync(ControlBinding action, int durationMs, CancellationToken token)
    {
        if (durationMs is < 20 or > 500) throw new InvalidDataException("시험 입력 지속시간 범위 초과");
        Holding = true;
        try
        {
            await Task.Delay(durationMs, token);
            state = action.Key switch
            {
                "Enter" when state == "MainMenu" => injectFault ? "ErrorDialog" : "Gameplay",
                "Escape" when state == "Gameplay" => "PauseMenu",
                "Escape" when state == "PauseMenu" => "Gameplay",
                _ => state
            };
            if (action.Key == "W" && state == "Gameplay") position += durationMs;
        }
        finally { await ReleaseAsync(); }
    }
    public Task ReleaseAsync() { Holding = false; ReleaseCount++; return Task.CompletedTask; }
    public Task<Observation> ObserveAsync(string directory, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        Directory.CreateDirectory(directory);
        var file = Path.Combine(directory, $"frame-{DateTime.UtcNow.Ticks}-{Guid.NewGuid():N}.png");
        using var bitmap = new SKBitmap(960, 540); using var canvas = new SKCanvas(bitmap);
        canvas.Clear(SKColor.Parse("#0c1524"));
        using var paint = new SKPaint { IsAntialias = true, Typeface = SKTypeface.FromFamilyName("Segoe UI") };
        void Text(string value, float x, float y, float size, string color) { paint.Color = SKColor.Parse(color); paint.TextSize = size; canvas.DrawText(value, x, y, paint); }
        Text("SEUNGMINQA / TEST ARENA", 42, 48, 20, "#6ddfc2");
        Text("SYNTHETIC ENVIRONMENT - NO OS INPUT", 42, 78, 13, "#8594aa");
        Text(state == "MainMenu" ? "MAIN MENU" : state == "PauseMenu" ? "PAUSED" : state == "ErrorDialog" ? "ERROR" : "GAMEPLAY", 42, 165, 52, "#f2f6ff");
        if (state == "Gameplay")
        {
            paint.Color = SKColor.Parse("#182f46"); canvas.DrawRect(42, 218, 875, 205, paint);
            paint.Color = SKColor.Parse("#6ddfc2"); canvas.DrawRoundRect(new SKRect(80 + position % 700, 293, 116 + position % 700, 329), 8, 8, paint);
            Text($"Position: {position}     W: move     Esc: pause", 65, 397, 21, "#c2d4e8");
        }
        else
        {
            string[] labels = state switch { "MainMenu" => ["START GAME", "OPTIONS", "EXIT"], "PauseMenu" => ["RESUME", "SETTINGS", "RETURN TO MENU"], _ => ["Connection failed", "Injected test fault", "Retry"] };
            for (int i = 0; i < labels.Length; i++)
            {
                paint.Color = SKColor.Parse(i == 0 ? "#254655" : "#19293d"); canvas.DrawRoundRect(new SKRect(42, 215 + i * 66, 500, 267 + i * 66), 9, 9, paint);
                Text(labels[i], 62, 250 + i * 66, 23, i == 0 ? "#7bebcd" : "#c0cadd");
            }
        }
        Text("QA evidence: built-in semantic harness, not game capture", 42, 508, 16, "#879bb5");
        using var image = SKImage.FromBitmap(bitmap); using var encoded = image.Encode(SKEncodedImageFormat.Png, 100);
        var bytes = encoded.ToArray(); File.WriteAllBytes(file, bytes);
        return Task.FromResult(new Observation(state, position, DateTimeOffset.UtcNow, file, Convert.ToHexStringLower(SHA256.HashData(bytes))));
    }
    public async ValueTask DisposeAsync() => await ReleaseAsync();
}
