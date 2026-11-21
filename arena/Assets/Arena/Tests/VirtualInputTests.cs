using System.Collections.Generic;
using System.Text;
using NUnit.Framework;

namespace SeungminQA.Arena.Tests
{
    public sealed class VirtualInputTests
    {
        static VirtualMessage Parse(string line)
        {
            Assert.IsTrue(VirtualMessage.TryParse(line, out VirtualMessage m, out string error), error);
            return m;
        }

        static void ParseFails(string line)
        {
            Assert.IsFalse(VirtualMessage.TryParse(line, out _, out string error), line);
            Assert.IsNotEmpty(error);
        }

        // ── 메시지 파싱 ──

        [Test]
        public void Parse_Hello()
        {
            VirtualMessage m = Parse("{\"type\":\"hello\",\"v\":0,\"session\":\"s1\",\"agent\":\"a\",\"token\":\"Abcd1234\"}");
            Assert.AreEqual(VirtualMessageType.Hello, m.Type);
            Assert.AreEqual(0, m.Version);
            Assert.AreEqual("s1", m.Session);
            Assert.AreEqual("a", m.Agent);
            Assert.AreEqual("Abcd1234", m.Token);
        }

        [Test]
        public void Parse_Key()
        {
            VirtualMessage m = Parse("{\"type\":\"key\",\"key\":\"w\",\"down\":true,\"seq\":7,\"t_ns\":123456789012345678}");
            Assert.AreEqual(VirtualMessageType.Key, m.Type);
            Assert.AreEqual("w", m.Key);
            Assert.IsTrue(m.Down);
            Assert.AreEqual(7L, m.Seq);
            Assert.AreEqual(123456789012345678L, m.TNs);
            Assert.IsFalse(Parse("{\"type\":\"key\",\"key\":\"w\",\"down\":false,\"seq\":8}").Down);
        }

        [Test]
        public void Parse_Move()
        {
            VirtualMessage m = Parse("{\"type\":\"move\",\"dx\":12.5,\"dy\":-3,\"seq\":2,\"t_ns\":5}");
            Assert.AreEqual(VirtualMessageType.Move, m.Type);
            Assert.AreEqual(12.5, m.Dx);
            Assert.AreEqual(-3.0, m.Dy);
            Assert.AreEqual(2L, m.Seq);
        }

        [Test]
        public void Parse_Point()
        {
            VirtualMessage m = Parse("{\"type\":\"point\",\"x\":0.25,\"y\":1,\"seq\":3,\"t_ns\":5}");
            Assert.AreEqual(VirtualMessageType.Point, m.Type);
            Assert.AreEqual(0.25, m.X);
            Assert.AreEqual(1.0, m.Y);
        }

        [Test]
        public void Parse_ReleaseAllHeartbeatBye()
        {
            VirtualMessage release = Parse("{\"type\":\"release_all\",\"seq\":9,\"t_ns\":1}");
            Assert.AreEqual(VirtualMessageType.ReleaseAll, release.Type);
            Assert.AreEqual(9L, release.Seq);
            VirtualMessage beat = Parse("{\"type\":\"heartbeat\",\"t_ns\":42}");
            Assert.AreEqual(VirtualMessageType.Heartbeat, beat.Type);
            Assert.AreEqual(42L, beat.TNs);
            VirtualMessage bye = Parse("{\"type\":\"bye\",\"reason\":\"done\"}");
            Assert.AreEqual(VirtualMessageType.Bye, bye.Type);
            Assert.AreEqual("done", bye.Reason);
        }

        [Test]
        public void Parse_ToleratesWhitespaceEscapesAndUnknownFields()
        {
            VirtualMessage m = Parse("  { \"type\" : \"key\" , \"key\":\"a\\u0062\", \"down\":true, \"seq\":1, \"extra\":null }  ");
            Assert.AreEqual("ab", m.Key);
        }

        [Test]
        public void Parse_BadJson_Fails()
        {
            ParseFails("");
            ParseFails("not json");
            ParseFails("{");
            ParseFails("{\"type\":\"key\"");
            ParseFails("{\"type\":\"key\",}");
            ParseFails("{\"type\" \"key\"}");
            ParseFails("[1,2]");
            ParseFails("{\"type\":\"key\"} trailing");
            ParseFails("{\"type\":\"key\",\"key\":\"w\",\"down\":tru,\"seq\":1}");
            ParseFails("{\"type\":\"key\",\"key\":\"w\",\"down\":true,\"seq\":1e}");
            ParseFails("{\"type\":\"key\",\"key\":\"w\\q\",\"down\":true,\"seq\":1}");
        }

        [Test]
        public void Parse_NestedValues_Fail()
        {
            ParseFails("{\"type\":\"key\",\"key\":[\"w\"],\"down\":true,\"seq\":1}");
            ParseFails("{\"type\":\"key\",\"key\":{\"a\":1},\"down\":true,\"seq\":1}");
        }

        [Test]
        public void Parse_UnknownTypeMissingOrWrongField_Fails()
        {
            ParseFails("{\"type\":\"fly\"}");
            ParseFails("{\"seq\":1}");
            ParseFails("{\"type\":5}");
            ParseFails("{\"type\":\"key\",\"down\":true,\"seq\":1}");
            ParseFails("{\"type\":\"key\",\"key\":\"w\",\"seq\":1}");
            ParseFails("{\"type\":\"key\",\"key\":\"w\",\"down\":\"yes\",\"seq\":1}");
            ParseFails("{\"type\":\"key\",\"key\":\"w\",\"down\":true}");
            ParseFails("{\"type\":\"key\",\"key\":\"w\",\"down\":true,\"seq\":1.5}");
            ParseFails("{\"type\":\"move\",\"dx\":\"1\",\"dy\":2,\"seq\":1}");
            ParseFails("{\"type\":\"hello\",\"token\":\"Abcd1234\"}");
            ParseFails("{\"type\":\"hello\",\"v\":0}");
        }

        [Test]
        public void Parse_LongLine_Fails()
        {
            string padding = new string('x', VirtualProtocol.MaxLineBytes);
            ParseFails("{\"type\":\"bye\",\"reason\":\"" + padding + "\"}");
        }

        [Test]
        public void Parse_NeverThrows_OnGarbage()
        {
            string[] garbage = { "\0", "{\"", "{\"a\":\"\\u12", "{\"a\":\"\\uZZZZ\"}", "{\"type\":\"key\",\"seq\":99999999999999999999}", "\u0001{}" };
            foreach (string line in garbage)
                Assert.DoesNotThrow(() => VirtualMessage.TryParse(line, out _, out _), line);
        }

        // ── 줄 나누기 ──

        [Test]
        public void LineBuffer_SplitsLinesAcrossChunks()
        {
            var buffer = new LineBuffer();
            var lines = new List<string>();
            byte[] first = Encoding.UTF8.GetBytes("{\"a\":1}\n{\"b\"");
            byte[] second = Encoding.UTF8.GetBytes(":2}\r\n\n{\"c\":3}\n");
            Assert.IsTrue(buffer.Feed(first, first.Length, lines));
            CollectionAssert.AreEqual(new[] { "{\"a\":1}" }, lines);
            Assert.IsTrue(buffer.Feed(second, second.Length, lines));
            CollectionAssert.AreEqual(new[] { "{\"a\":1}", "{\"b\":2}", "{\"c\":3}" }, lines);
        }

        [Test]
        public void LineBuffer_RejectsLongLine()
        {
            var buffer = new LineBuffer(16);
            var lines = new List<string>();
            byte[] ok = Encoding.UTF8.GetBytes(new string('a', 16) + "\n");
            Assert.IsTrue(buffer.Feed(ok, ok.Length, lines));
            byte[] tooLong = Encoding.UTF8.GetBytes(new string('a', 17));
            Assert.IsFalse(buffer.Feed(tooLong, tooLong.Length, lines));
        }

        // ── 키 이름 표 ──

        [Test]
        public void KeyTable_KnownKeys()
        {
            string[] names =
            {
                "a", "z", "0", "9", "space", "escape", "enter", "tab", "shift", "ctrl",
                "up", "down", "left", "right", "mouse_left", "mouse_right", "mouse_middle",
            };
            foreach (string name in names)
            {
                Assert.IsTrue(VirtualKeyTable.TryParse(name, out VirtualKeyCode code), name);
                Assert.AreEqual(name, VirtualKeyTable.NameOf(code));
            }
            Assert.IsTrue(VirtualKeyTable.TryParse("w", out VirtualKeyCode w));
            Assert.AreEqual(VirtualKeyCode.W, w);
            Assert.IsTrue(VirtualKeyTable.TryParse("shift", out VirtualKeyCode shift));
            Assert.AreEqual(VirtualKeyCode.LeftShift, shift);
        }

        [Test]
        public void KeyTable_UnknownKeys()
        {
            foreach (string name in new[] { "", "W", "f1", "super", "Space", "mouse_back", "ww" })
                Assert.IsFalse(VirtualKeyTable.TryParse(name, out _), name);
            Assert.IsFalse(VirtualKeyTable.TryParse(null, out _));
        }

        [Test]
        public void KeyTable_MouseButtonsAreSeparate()
        {
            VirtualKeyTable.TryParse("mouse_left", out VirtualKeyCode left);
            VirtualKeyTable.TryParse("mouse_right", out VirtualKeyCode right);
            VirtualKeyTable.TryParse("mouse_middle", out VirtualKeyCode middle);
            VirtualKeyTable.TryParse("e", out VirtualKeyCode e);
            VirtualKeyTable.TryParse("right", out VirtualKeyCode arrow);
            Assert.IsTrue(VirtualKeyTable.IsMouse(left));
            Assert.IsTrue(VirtualKeyTable.IsMouse(right));
            Assert.IsTrue(VirtualKeyTable.IsMouse(middle));
            Assert.IsFalse(VirtualKeyTable.IsMouse(e));
            Assert.IsFalse(VirtualKeyTable.IsMouse(arrow));
        }

        [Test]
        public void KeyTable_NamesCoverEveryCodeOnce()
        {
            var seen = new HashSet<string>(VirtualKeyTable.Names);
            Assert.AreEqual(System.Enum.GetValues(typeof(VirtualKeyCode)).Length, VirtualKeyTable.Names.Count);
            Assert.AreEqual(VirtualKeyTable.Names.Count, seen.Count);
            Assert.IsTrue(seen.Contains("w"));
            Assert.IsFalse(seen.Contains(null));
        }

        // ── 응답 줄 ──

        [Test]
        public void Replies_Format()
        {
            Assert.AreEqual("{\"type\":\"ready\",\"v\":0,\"game\":\"Arena\",\"pid\":42,\"build\":\"Arena 1 / Unity 6\",\"keys\":[\"a\",\"b\"]}",
                VirtualReplies.Ready("Arena", 42, "Arena 1 / Unity 6", new[] { "a", "b" }));
            Assert.AreEqual("{\"type\":\"ack\",\"seq\":5,\"frame\":120,\"t_ns\":1234567890}", VirtualReplies.Ack(5, 120, 1234567890));
            Assert.AreEqual("{\"type\":\"nack\",\"seq\":6,\"reason\":\"unknown_key\"}", VirtualReplies.Nack(6, VirtualProtocol.UnknownKey));
            Assert.AreEqual("{\"type\":\"released\",\"keys\":[\"w\",\"mouse_left\"],\"reason\":\"heartbeat_lost\"}",
                VirtualReplies.Released(new[] { "w", "mouse_left" }, VirtualProtocol.HeartbeatLost));
            Assert.AreEqual("{\"type\":\"released\",\"keys\":[],\"reason\":\"release_all\"}",
                VirtualReplies.Released(new string[0], VirtualProtocol.ReleaseAll));
            Assert.AreEqual("{\"type\":\"error\",\"reason\":\"busy\"}", VirtualReplies.Error(VirtualProtocol.Busy));
        }

        [Test]
        public void Replies_AreSingleLinesAndParseAsFlatJson()
        {
            string ready = VirtualReplies.Ready("A\"B", 1, "b\nc", new[] { "a" });
            Assert.IsFalse(ready.Contains("\n"));
            string ack = VirtualReplies.Ack(1, 2, 3);
            Assert.IsTrue(VirtualJson.TryParseObject(ack, out var fields));
            Assert.AreEqual("ack", fields["type"].Text);
            Assert.AreEqual("3", fields["t_ns"].Text);
        }

        // ── 눌린 키 집합 ──

        [Test]
        public void KeyState_PressReleaseReportsChange()
        {
            var state = new VirtualKeyState();
            Assert.IsTrue(state.Set(VirtualKeyCode.W, true));
            Assert.IsFalse(state.Set(VirtualKeyCode.W, true));
            Assert.IsTrue(state.IsDown(VirtualKeyCode.W));
            Assert.AreEqual(1, state.Count);
            Assert.IsFalse(state.Set(VirtualKeyCode.A, false));
            Assert.IsTrue(state.Set(VirtualKeyCode.W, false));
            Assert.AreEqual(0, state.Count);
        }

        [Test]
        public void KeyState_ReleaseAll_ReturnsNamesInCodeOrderAndClears()
        {
            var state = new VirtualKeyState();
            state.Set(VirtualKeyCode.MouseLeft, true);
            state.Set(VirtualKeyCode.D, true);
            state.Set(VirtualKeyCode.W, true);
            List<string> released = state.ReleaseAll();
            CollectionAssert.AreEqual(new[] { "d", "w", "mouse_left" }, released);
            Assert.AreEqual(0, state.Count);
            Assert.IsEmpty(state.ReleaseAll());
        }

        // ── 하트비트 ──

        [Test]
        public void Heartbeat_ExpiresOnceAfterTimeoutAndRearmsOnTouch()
        {
            const long Freq = 10000000; // 10 MHz
            var monitor = new HeartbeatMonitor(Freq);
            Assert.IsFalse(monitor.TryExpire(10 * Freq), "건 적이 없으면 만료되지 않는다");
            monitor.Touch(1000);
            Assert.IsFalse(monitor.TryExpire(1000 + Freq * 299 / 1000));
            Assert.IsTrue(monitor.TryExpire(1000 + Freq * 300 / 1000));
            Assert.IsFalse(monitor.TryExpire(1000 + Freq), "한 번만 알린다");
            monitor.Touch(5 * Freq);
            Assert.IsFalse(monitor.TryExpire(5 * Freq + Freq / 10));
            Assert.IsTrue(monitor.TryExpire(5 * Freq + Freq / 2));
        }

        [Test]
        public void Heartbeat_StopDisarms()
        {
            var monitor = new HeartbeatMonitor(1000);
            monitor.Touch(0);
            monitor.Stop();
            Assert.IsFalse(monitor.TryExpire(100000));
        }

        // ── hello 검증 ──

        [Test]
        public void Hello_Accepts()
        {
            VirtualMessage m = Parse("{\"type\":\"hello\",\"v\":0,\"token\":\"Abcd1234\"}");
            Assert.IsNull(VirtualHello.Check(m, "Abcd1234"));
        }

        [Test]
        public void Hello_RejectsWrongToken()
        {
            VirtualMessage m = Parse("{\"type\":\"hello\",\"v\":0,\"token\":\"Abcd1234\"}");
            Assert.AreEqual(VirtualProtocol.BadToken, VirtualHello.Check(m, "Abcd1235"));
            Assert.AreEqual(VirtualProtocol.BadToken, VirtualHello.Check(m, "Abcd12345"));
            Assert.AreEqual(VirtualProtocol.BadToken, VirtualHello.Check(m, null));
        }

        [Test]
        public void Hello_RejectsWrongVersion()
        {
            VirtualMessage m = Parse("{\"type\":\"hello\",\"v\":1,\"token\":\"Abcd1234\"}");
            Assert.AreEqual(VirtualProtocol.BadVersion, VirtualHello.Check(m, "Abcd1234"));
        }

        [Test]
        public void Hello_RejectsNonHelloFirstMessage()
        {
            VirtualMessage m = Parse("{\"type\":\"heartbeat\",\"t_ns\":1}");
            Assert.AreEqual(VirtualProtocol.BadMessage, VirtualHello.Check(m, "Abcd1234"));
        }

        // ── 시계 ──

        [Test]
        public void Clock_ToNanoseconds()
        {
            Assert.AreEqual(100L, VirtualClock.ToNanoseconds(1, 10000000));
            Assert.AreEqual(1000000000L, VirtualClock.ToNanoseconds(10000000, 10000000));
            Assert.AreEqual(1500000000L, VirtualClock.ToNanoseconds(15000000, 10000000));
            Assert.AreEqual(0L, VirtualClock.ToNanoseconds(5, 0));
        }

        [Test]
        public void Clock_ToNanoseconds_DoesNotOverflowOnLargeUptime()
        {
            // 부팅 후 30일: 10 MHz에서 약 2.6e13 틱. 단순 곱은 long을 넘는다.
            long ticks = 30L * 24 * 3600 * 10000000;
            Assert.AreEqual(ticks * 100, VirtualClock.ToNanoseconds(ticks, 10000000));
        }
    }
}
