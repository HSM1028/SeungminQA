using NUnit.Framework;

namespace SeungminQA.Arena.Tests
{
    public sealed class ArenaArgsTests
    {
        const string DefaultTruth = "default.jsonl";

        static ArenaArgs Parse(params string[] argv)
        {
            Assert.IsTrue(ArenaArgs.TryParse(argv, DefaultTruth, out ArenaArgs args, out string error), error);
            return args;
        }

        static string Fail(params string[] argv)
        {
            Assert.IsFalse(ArenaArgs.TryParse(argv, DefaultTruth, out _, out string error));
            Assert.IsNotEmpty(error);
            return error;
        }

        [Test]
        public void Defaults_IgnoreUnityArguments()
        {
            ArenaArgs args = Parse("Arena.exe", "-batchmode", "-logFile", "x.log", "-screen-width", "800");
            Assert.AreEqual(1, args.Seed);
            Assert.IsEmpty(args.Bugs);
            Assert.AreEqual(DefaultTruth, args.TruthPath);
            Assert.AreEqual(1280, args.Width);
            Assert.AreEqual(720, args.Height);
            Assert.IsFalse(args.Autopilot);
            Assert.Less(args.QuitAfterSeconds, 0f);
        }

        [Test]
        public void ParsesAllArenaFlags()
        {
            ArenaArgs args = Parse("-seed", "42", "-bugs", "b04, B08", "-truth", "t.jsonl", "-window", "1600x900",
                "-autopilot", "-autopilot-bugs", "-quit-after", "12.5");
            Assert.AreEqual(42, args.Seed);
            CollectionAssert.AreEqual(new[] { "B04", "B08" }, args.Bugs);
            Assert.IsTrue(args.BugEnabled("B08"));
            Assert.IsFalse(args.BugEnabled("B01"));
            Assert.AreEqual("t.jsonl", args.TruthPath);
            Assert.AreEqual(1600, args.Width);
            Assert.AreEqual(900, args.Height);
            Assert.IsTrue(args.Autopilot);
            Assert.IsTrue(args.AutopilotBugs);
            Assert.AreEqual(12.5f, args.QuitAfterSeconds);
        }

        [Test]
        public void UnknownBug_Fails() => StringAssert.Contains("B99", Fail("-bugs", "B01,B99"));

        [Test]
        public void DuplicateBug_Fails() => Fail("-bugs", "B01,b01");

        [Test]
        public void DuplicateFlag_Fails() => StringAssert.Contains("-seed", Fail("-seed", "1", "-seed", "2"));

        [Test]
        public void MissingValue_Fails() => Fail("-seed");

        [Test]
        public void NegativeOrTextSeed_Fails()
        {
            Fail("-seed", "-3");
            Fail("-seed", "abc");
        }

        [Test]
        public void BadWindow_Fails()
        {
            Fail("-window", "1280-720");
            Fail("-window", "100x100");
            Fail("-window", "1280x720x1");
        }

        [Test]
        public void BadQuitAfter_Fails()
        {
            Fail("-quit-after", "0");
            Fail("-quit-after", "soon");
        }

        [Test]
        public void AutopilotBugsWithoutAutopilot_Fails() => Fail("-autopilot-bugs");

        [Test]
        public void QaInput_DefaultsToOff()
        {
            ArenaArgs args = Parse("-seed", "3");
            Assert.IsFalse(args.QaInputEnabled);
            Assert.AreEqual(0, args.QaInputPort);
            Assert.IsNull(args.QaInputToken);
        }

        [Test]
        public void QaInput_ParsesPortAndToken()
        {
            ArenaArgs args = Parse("-qa-input-port", "40123", "-qa-input-token", "Abcd1234");
            Assert.IsTrue(args.QaInputEnabled);
            Assert.AreEqual(40123, args.QaInputPort);
            Assert.AreEqual("Abcd1234", args.QaInputToken);
        }

        [Test]
        public void QaInput_AcceptsRangeEdges()
        {
            Assert.AreEqual(1024, Parse("-qa-input-port", "1024", "-qa-input-token", "abcdefgh").QaInputPort);
            Assert.AreEqual(65535, Parse("-qa-input-port", "65535", "-qa-input-token", new string('a', 64)).QaInputPort);
        }

        [Test]
        public void QaInput_BadPort_Fails()
        {
            Fail("-qa-input-port", "1023", "-qa-input-token", "abcdefgh");
            Fail("-qa-input-port", "65536", "-qa-input-token", "abcdefgh");
            Fail("-qa-input-port", "-1", "-qa-input-token", "abcdefgh");
            Fail("-qa-input-port", "http", "-qa-input-token", "abcdefgh");
        }

        [Test]
        public void QaInput_BadToken_Fails()
        {
            Fail("-qa-input-port", "40123", "-qa-input-token", "abc1234");
            Fail("-qa-input-port", "40123", "-qa-input-token", new string('a', 65));
            Fail("-qa-input-port", "40123", "-qa-input-token", "abcd-1234");
            Fail("-qa-input-port", "40123", "-qa-input-token", "abcd 1234");
        }

        [Test]
        public void QaInput_OnlyOneOfPair_Fails()
        {
            StringAssert.Contains("together", Fail("-qa-input-port", "40123"));
            StringAssert.Contains("together", Fail("-qa-input-token", "abcdefgh"));
        }

        [Test]
        public void QaInput_WithAutopilot_Fails() =>
            StringAssert.Contains("-autopilot", Fail("-qa-input-port", "40123", "-qa-input-token", "abcdefgh", "-autopilot"));

        [Test]
        public void QaInput_DuplicateOrMissingValue_Fails()
        {
            Fail("-qa-input-port", "40123", "-qa-input-port", "40124", "-qa-input-token", "abcdefgh");
            Fail("-qa-input-port", "40123", "-qa-input-token");
        }
    }
}
