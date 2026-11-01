using System;
using System.Collections.Generic;
using System.Globalization;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 아레나 실행 인자. Unity 자체 인자는 무시하고, 아레나 인자만 엄격하게 검증한다.
    /// 잘못된 값을 기본값으로 바꾸지 않고 오류로 돌려준다.
    /// </summary>
    public sealed class ArenaArgs
    {
        public static readonly string[] KnownBugs = { "B01", "B04", "B07", "B08" };

        public int Seed { get; private set; } = 1;
        public IReadOnlyList<string> Bugs { get; private set; } = Array.Empty<string>();
        public string TruthPath { get; private set; }
        public int Width { get; private set; } = 1280;
        public int Height { get; private set; } = 720;
        public bool Autopilot { get; private set; }
        public bool AutopilotBugs { get; private set; }
        public float QuitAfterSeconds { get; private set; } = -1f;

        public bool BugEnabled(string id)
        {
            foreach (string bug in Bugs)
                if (bug == id) return true;
            return false;
        }

        public static bool TryParse(IList<string> argv, string defaultTruthPath, out ArenaArgs result, out string error)
        {
            result = new ArenaArgs { TruthPath = defaultTruthPath };
            error = null;
            var seen = new HashSet<string>();
            for (int i = 0; i < argv.Count; i++)
            {
                string flag = argv[i];
                switch (flag)
                {
                    case "-seed":
                    case "-bugs":
                    case "-truth":
                    case "-window":
                    case "-quit-after":
                        if (!seen.Add(flag)) { error = "duplicate argument " + flag; return false; }
                        if (i + 1 >= argv.Count) { error = "missing value for " + flag; return false; }
                        if (!result.Apply(flag, argv[++i], out error)) return false;
                        break;
                    case "-autopilot":
                    case "-autopilot-bugs":
                        if (!seen.Add(flag)) { error = "duplicate argument " + flag; return false; }
                        if (flag == "-autopilot") result.Autopilot = true;
                        else result.AutopilotBugs = true;
                        break;
                }
            }
            if (result.AutopilotBugs && !result.Autopilot)
            {
                error = "-autopilot-bugs requires -autopilot";
                return false;
            }
            return true;
        }

        bool Apply(string flag, string value, out string error)
        {
            error = null;
            switch (flag)
            {
                case "-seed":
                    if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int seed))
                    {
                        error = "invalid -seed " + value;
                        return false;
                    }
                    Seed = seed;
                    return true;
                case "-bugs":
                    var bugs = new List<string>();
                    foreach (string raw in value.Split(','))
                    {
                        string bug = raw.Trim().ToUpperInvariant();
                        if (Array.IndexOf(KnownBugs, bug) < 0) { error = "unknown bug " + raw; return false; }
                        if (bugs.Contains(bug)) { error = "duplicate bug " + bug; return false; }
                        bugs.Add(bug);
                    }
                    Bugs = bugs;
                    return true;
                case "-truth":
                    if (string.IsNullOrWhiteSpace(value)) { error = "empty -truth"; return false; }
                    TruthPath = value;
                    return true;
                case "-window":
                    string[] parts = value.Split('x', 'X');
                    if (parts.Length != 2
                        || !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int w)
                        || !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int h)
                        || w < 320 || w > 3840 || h < 240 || h > 2160)
                    {
                        error = "invalid -window " + value;
                        return false;
                    }
                    Width = w;
                    Height = h;
                    return true;
                case "-quit-after":
                    if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float seconds) || seconds <= 0f)
                    {
                        error = "invalid -quit-after " + value;
                        return false;
                    }
                    QuitAfterSeconds = seconds;
                    return true;
            }
            error = "unhandled argument " + flag;
            return false;
        }
    }
}
