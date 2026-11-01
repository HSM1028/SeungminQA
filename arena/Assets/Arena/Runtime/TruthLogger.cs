using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading;
using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 정답 로그 쓰기. 메인 스레드는 줄을 큐에 넣기만 하고, 쓰기·flush(1초마다)는 별도 스레드가 한다.
    /// 시각은 Stopwatch(QueryPerformanceCounter) 눈금이다.
    /// </summary>
    public sealed class TruthLogger : IDisposable
    {
        readonly BlockingCollection<string> queue = new BlockingCollection<string>();
        readonly Thread writerThread;
        readonly StreamWriter writer;
        readonly long startQpc;

        public string Path { get; }
        public long Frequency => Stopwatch.Frequency;

        public TruthLogger(string path)
        {
            Path = System.IO.Path.GetFullPath(path);
            string dir = System.IO.Path.GetDirectoryName(Path);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            writer = new StreamWriter(Path, false, new UTF8Encoding(false));
            startQpc = Stopwatch.GetTimestamp();
            writerThread = new Thread(WriteLoop) { IsBackground = true, Name = "ArenaTruthLogger" };
            writerThread.Start();
        }

        public long Now() => Stopwatch.GetTimestamp();

        public double Seconds(long qpc) => (qpc - startQpc) / (double)Stopwatch.Frequency;

        public void Write(string line)
        {
            if (!queue.IsAddingCompleted) queue.Add(line);
        }

        public void Dispose()
        {
            if (queue.IsAddingCompleted) return;
            queue.CompleteAdding();
            writerThread.Join(2000);
            writer.Dispose();
        }

        void WriteLoop()
        {
            var flushTimer = Stopwatch.StartNew();
            try
            {
                while (!queue.IsCompleted)
                {
                    if (queue.TryTake(out string line, 200)) writer.WriteLine(line);
                    if (flushTimer.ElapsedMilliseconds >= 1000)
                    {
                        writer.Flush();
                        flushTimer.Restart();
                    }
                }
                writer.Flush();
            }
            catch (Exception e)
            {
                UnityEngine.Debug.LogWarning("[Arena] truth log write failed: " + e.Message);
            }
        }
    }

    /// <summary>정답 로그용 최소 JSON 조각 생성. 숫자는 항상 불변 문화권.</summary>
    public static class Json
    {
        public static string Num(double value) => value.ToString("0.####", CultureInfo.InvariantCulture);

        public static string Int(long value) => value.ToString(CultureInfo.InvariantCulture);

        public static string Bool(bool value) => value ? "true" : "false";

        public static string Vec(Vector3 v) => "[" + Num(v.x) + "," + Num(v.y) + "," + Num(v.z) + "]";

        public static string Str(string value)
        {
            if (value == null) return "null";
            var sb = new StringBuilder(value.Length + 2);
            sb.Append('"');
            foreach (char c in value)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                        else sb.Append(c);
                        break;
                }
            }
            sb.Append('"');
            return sb.ToString();
        }
    }
}
