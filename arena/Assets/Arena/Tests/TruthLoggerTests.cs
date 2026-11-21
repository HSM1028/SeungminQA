using System.Collections.Generic;
using NUnit.Framework;

namespace SeungminQA.Arena.Tests
{
    public sealed class TruthLoggerTests
    {
        static bool[] Keys(params int[] downIndexes)
        {
            var keys = new bool[InputTracker.KeyNames.Length];
            foreach (int i in downIndexes) keys[i] = true;
            return keys;
        }

        [Test]
        public void RawQpc_IsMonotonicAndFrequencyPositive()
        {
            if (!TruthClock.TryReadRaw(out long first, out long frequency))
                Assert.Ignore("QueryPerformanceCounter를 쓸 수 없는 플랫폼");
            Assert.Greater(frequency, 0L);
            long previous = first;
            for (int i = 0; i < 1000; i++)
            {
                TruthClock.TryReadRaw(out long now, out _);
                Assert.GreaterOrEqual(now, previous);
                previous = now;
            }
        }

        [Test]
        public void Detect_UsesRawClockWhenAvailable()
        {
            TruthClock clock = TruthClock.Detect();
            Assert.Greater(clock.Frequency, 0L);
            if (TruthClock.TryReadRaw(out _, out _)) Assert.AreEqual(TruthClock.RawName, clock.Name);
            else Assert.AreEqual(TruthClock.StopwatchName, clock.Name);
            long a = clock.Now();
            long b = clock.Now();
            Assert.GreaterOrEqual(b, a);
        }

        [Test]
        public void HeaderFields_IncludeFrequencyAndClock()
        {
            var raw = new TruthClock(TruthClock.RawName, 10000000, () => 0);
            Assert.AreEqual("\"qpc_freq\":10000000,\"clock\":\"qpc_raw\"", raw.HeaderFields());
            Assert.AreEqual("\"qpc_freq\":10000000,\"clock\":\"stopwatch\"",
                new TruthClock(TruthClock.StopwatchName, 10000000, () => 0).HeaderFields());
        }

        [Test]
        public void StopwatchClock_IsNamedStopwatch()
        {
            TruthClock clock = TruthClock.FromStopwatch();
            Assert.AreEqual(TruthClock.StopwatchName, clock.Name);
            StringAssert.Contains("\"clock\":\"stopwatch\"", clock.HeaderFields());
        }

        [Test]
        public void InputDetail_Format()
        {
            Assert.AreEqual("\"key\":\"w\",\"down\":true", InputTracker.KeyDetail("w", true));
            Assert.AreEqual("\"key\":\"escape\",\"down\":false", InputTracker.KeyDetail("escape", false));
            Assert.AreEqual("\"mouse\":[12,-3.5]", InputTracker.MouseDetail(12f, -3.5f));
        }

        [Test]
        public void Tracker_EmitsKeyTransitionsOnly()
        {
            var tracker = new InputTracker();
            var emitted = new List<string>();
            tracker.Sample(0, 10000000, Keys(0), 0f, 0f, emitted.Add);
            tracker.Sample(1, 10000000, Keys(0), 0f, 0f, emitted.Add);
            tracker.Sample(2, 10000000, Keys(), 0f, 0f, emitted.Add);
            CollectionAssert.AreEqual(new[] { "\"key\":\"w\",\"down\":true", "\"key\":\"w\",\"down\":false" }, emitted);
        }

        [Test]
        public void Tracker_ThrottlesMouseAndSkipsZero()
        {
            const long freq = 10000000;
            var tracker = new InputTracker();
            var emitted = new List<string>();
            tracker.Sample(0, freq, Keys(), 0f, 0f, emitted.Add);
            Assert.IsEmpty(emitted);
            tracker.Sample(1, freq, Keys(), 2f, 1f, emitted.Add);
            Assert.AreEqual(1, emitted.Count);
            tracker.Sample(freq / 20, freq, Keys(), 3f, 0f, emitted.Add);  // 0.05초 뒤: 모으기만 한다
            Assert.AreEqual(1, emitted.Count);
            tracker.Sample(freq / 5, freq, Keys(), 1f, -1f, emitted.Add);  // 0.2초 뒤: 모은 4,-1을 낸다
            Assert.AreEqual(2, emitted.Count);
            Assert.AreEqual("\"mouse\":[4,-1]", emitted[1]);
        }
    }
}
