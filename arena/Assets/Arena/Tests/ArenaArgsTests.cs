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
    }
}
