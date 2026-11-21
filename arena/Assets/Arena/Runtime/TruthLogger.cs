using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 정답 로그의 시계. 기본은 kernel32 QueryPerformanceCounter 원시 값(에이전트의 perf_counter_ns와 같은 눈금)이다.
    /// P/Invoke가 안 되는 플랫폼은 Stopwatch(프로세스 시작 기준 값)로 떨어지고 이름이 "stopwatch"가 된다.
    /// </summary>
    public sealed class TruthClock
    {
        public const string RawName = "qpc_raw";
        public const string StopwatchName = "stopwatch";

        readonly Func<long> source;

        public string Name { get; }
        public long Frequency { get; }

        public TruthClock(string name, long frequency, Func<long> source)
        {
            Name = name;
            Frequency = frequency;
            this.source = source;
        }

        public long Now() => source();

        /// <summary>머리의 시계 필드. 앞뒤 쉼표 없는 JSON 속성 목록이다.</summary>
        public string HeaderFields() => "\"qpc_freq\":" + Json.Int(Frequency) + ",\"clock\":" + Json.Str(Name);

        [DllImport("kernel32.dll")]
        static extern bool QueryPerformanceCounter(out long value);

        [DllImport("kernel32.dll")]
        static extern bool QueryPerformanceFrequency(out long frequency);

        /// <summary>원시 QPC 값을 읽는다. 호출이 안 되면 false.</summary>
        public static bool TryReadRaw(out long counter, out long frequency)
        {
            counter = frequency = 0;
            try
            {
                return QueryPerformanceFrequency(out frequency) && frequency > 0 && QueryPerformanceCounter(out counter);
            }
            catch (Exception)
            {
                // DllNotFoundException, EntryPointNotFoundException 등: Windows가 아니다.
                return false;
            }
        }

        public static TruthClock FromStopwatch() => new TruthClock(StopwatchName, Stopwatch.Frequency, Stopwatch.GetTimestamp);

        /// <summary>원시 QPC를 쓸 수 있으면 그 시계, 아니면 Stopwatch 시계.</summary>
        public static TruthClock Detect()
        {
            if (!TryReadRaw(out _, out long frequency)) return FromStopwatch();
            return new TruthClock(RawName, frequency, () =>
            {
                QueryPerformanceCounter(out long value);
                return value;
            });
        }
    }

    /// <summary>
    /// 정답 로그 쓰기. 메인 스레드는 줄을 큐에 넣기만 하고, 쓰기·flush(1초마다)는 별도 스레드가 한다.
    /// 시각은 TruthClock 눈금이다.
    /// </summary>
    public sealed class TruthLogger : IDisposable
    {
        readonly BlockingCollection<string> queue = new BlockingCollection<string>();
        readonly Thread writerThread;
        readonly StreamWriter writer;
        readonly long startQpc;

        public string Path { get; }
        public TruthClock Clock { get; }
        public long Frequency => Clock.Frequency;

        public TruthLogger(string path) : this(path, TruthClock.Detect()) { }

        public TruthLogger(string path, TruthClock clock)
        {
            Clock = clock;
            Path = System.IO.Path.GetFullPath(path);
            string dir = System.IO.Path.GetDirectoryName(Path);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            writer = new StreamWriter(Path, false, new UTF8Encoding(false));
            startQpc = Clock.Now();
            writerThread = new Thread(WriteLoop) { IsBackground = true, Name = "ArenaTruthLogger" };
            writerThread.Start();
        }

        public long Now() => Clock.Now();

        public double Seconds(long qpc) => (qpc - startQpc) / (double)Clock.Frequency;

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
