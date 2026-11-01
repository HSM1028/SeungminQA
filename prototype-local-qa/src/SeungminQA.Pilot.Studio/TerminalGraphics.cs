using Avalonia;
using Avalonia.Controls;
using Avalonia.Media;

namespace SeungminQA.Pilot.Studio;

internal sealed class PixelRule : Control
{
    private static readonly IBrush Ink = new SolidColorBrush(Color.Parse("#626262"));
    public PixelRule() { Height = 1; IsHitTestVisible = false; }
    public override void Render(DrawingContext context)
    {
        for (var x = 0; x < Bounds.Width; x += 8)
            context.FillRectangle(Ink, new Rect(x, 0, Math.Min(5, Bounds.Width - x), 1));
    }
}
