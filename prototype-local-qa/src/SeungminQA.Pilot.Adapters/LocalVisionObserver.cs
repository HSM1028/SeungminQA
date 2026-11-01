using System.Diagnostics;
using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using SeungminQA.Pilot.Application;
using SeungminQA.Pilot.Core;

namespace SeungminQA.Pilot.Adapters;

public sealed class LocalVisionObserver : IVisionObserver, IDisposable
{
    private readonly HttpClient http = new(new HttpClientHandler { AllowAutoRedirect = false, UseProxy = false }) { Timeout = Timeout.InfiniteTimeSpan };
    public async Task<string> CheckAsync(PilotSettings settings, CancellationToken token)
    {
        Validation.Require(Validation.Settings(settings));
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(token); deadline.CancelAfter(TimeSpan.FromSeconds(5));
        using var response = await http.GetAsync(settings.Endpoint.TrimEnd('/') + "/api/v1/models", deadline.Token);
        response.EnsureSuccessStatusCode();
        return "로컬 API 응답 정상 · 이미지 인식은 별도 시험이 필요합니다.";
    }
    public async Task<VisionResult> ObserveAsync(Observation frame, PilotSettings settings, CancellationToken token)
    {
        Validation.Require(Validation.Settings(settings));
        var watch = Stopwatch.StartNew();
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(token); deadline.CancelAfter(TimeSpan.FromSeconds(settings.ModelTimeoutSeconds));
        try
        {
            var body = new
            {
                model = settings.Model,
                input = new object[]
                {
                    new { type = "text", content = "Classify the attached game screen. Return only JSON with exactly screenState and visibleText. screenState is MainMenu, Loading, Gameplay, PauseMenu, ErrorDialog, or Unknown. visibleText is an array of strings. PAUSED/RESUME indicates PauseMenu. No markdown or actions." },
                    new { type = "image", data_url = "data:image/png;base64," + Convert.ToBase64String(await File.ReadAllBytesAsync(frame.FramePath, deadline.Token)) }
                },
                reasoning = "off", temperature = 0, max_output_tokens = 200, context_length = 8192, store = false, stream = false
            };
            using var response = await http.PostAsJsonAsync(settings.Endpoint.TrimEnd('/') + "/api/v1/chat", body, deadline.Token);
            response.EnsureSuccessStatusCode();
            var raw = await response.Content.ReadAsStringAsync(deadline.Token);
            if (raw.Length > 65536) throw new InvalidDataException("모델 응답이 너무 큽니다.");
            using var json = JsonDocument.Parse(raw);
            string content = string.Concat(json.RootElement.GetProperty("output").EnumerateArray().Where(x => x.GetProperty("type").GetString() == "message").Select(x => x.GetProperty("content").GetString()));
            using var result = JsonDocument.Parse(content); var root = result.RootElement;
            if (root.EnumerateObject().Select(x => x.Name).Order().SequenceEqual(new[] { "screenState", "visibleText" }.Order()) == false) throw new InvalidDataException("모델 JSON 필드가 맞지 않습니다.");
            var state = root.GetProperty("screenState").GetString();
            if (state is null || !Samples.States.Contains(state)) throw new InvalidDataException("모델이 지원하지 않는 상태를 반환했습니다.");
            var text = root.GetProperty("visibleText").EnumerateArray().Select(x => x.GetString() ?? throw new InvalidDataException("문구 형식 오류")).ToArray();
            token.ThrowIfCancellationRequested();
            return new(state, text, watch.Elapsed.TotalSeconds, null);
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested) { return new("Unknown", [], watch.Elapsed.TotalSeconds, "모델 응답 기한 초과"); }
        catch (Exception ex) when (ex is HttpRequestException or JsonException or InvalidDataException or InvalidOperationException or KeyNotFoundException)
        { return new("Unknown", [], watch.Elapsed.TotalSeconds, ex.Message); }
    }
    public void Dispose() => http.Dispose();
}
