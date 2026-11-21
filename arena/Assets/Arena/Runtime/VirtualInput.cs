using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.InputSystem.LowLevel;

namespace SeungminQA.Arena
{
    // ───────── 순수 부분: Unity 없이 시험한다 ─────────

    /// <summary>프로토콜 상수. 사양서 prototype-local-qa/docs/VIRTUAL_INPUT_PROTOCOL.md.</summary>
    public static class VirtualProtocol
    {
        public const int Version = 0;
        public const int MaxLineBytes = 4096;
        public const int HeartbeatTimeoutMs = 300;
        public const int HelloTimeoutMs = 3000;

        public const string BadToken = "bad_token";
        public const string BadVersion = "bad_version";
        public const string BadMessage = "bad_message";
        public const string Busy = "busy";
        public const string UnknownKey = "unknown_key";
        public const string HeartbeatLost = "heartbeat_lost";
        public const string Disconnect = "disconnect";
        public const string ReleaseAll = "release_all";
    }

    /// <summary>원시 QPC 값을 나노초로 바꾼다. ticks * 1e9가 long을 넘지 않게 몫과 나머지로 나눈다.</summary>
    public static class VirtualClock
    {
        public static long ToNanoseconds(long ticks, long frequency)
        {
            if (frequency <= 0) return 0;
            const long Billion = 1000000000L;
            return (ticks / frequency) * Billion + (ticks % frequency) * Billion / frequency;
        }
    }

    public enum VirtualKeyCode
    {
        A, B, C, D, E, F, G, H, I, J, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y, Z,
        Digit0, Digit1, Digit2, Digit3, Digit4, Digit5, Digit6, Digit7, Digit8, Digit9,
        Space, Escape, Enter, Tab, LeftShift, LeftCtrl,
        UpArrow, DownArrow, LeftArrow, RightArrow,
        MouseLeft, MouseRight, MouseMiddle,
    }

    /// <summary>사양서의 키 이름 표. 마우스 버튼도 같은 표에 있고 IsMouse로 가른다.</summary>
    public static class VirtualKeyTable
    {
        static readonly Dictionary<string, VirtualKeyCode> byName = new Dictionary<string, VirtualKeyCode>();
        static readonly string[] nameByCode;

        static VirtualKeyTable()
        {
            for (int i = 0; i < 26; i++) byName[((char)('a' + i)).ToString()] = VirtualKeyCode.A + i;
            for (int i = 0; i < 10; i++) byName[((char)('0' + i)).ToString()] = VirtualKeyCode.Digit0 + i;
            byName["space"] = VirtualKeyCode.Space;
            byName["escape"] = VirtualKeyCode.Escape;
            byName["enter"] = VirtualKeyCode.Enter;
            byName["tab"] = VirtualKeyCode.Tab;
            byName["shift"] = VirtualKeyCode.LeftShift;
            byName["ctrl"] = VirtualKeyCode.LeftCtrl;
            byName["up"] = VirtualKeyCode.UpArrow;
            byName["down"] = VirtualKeyCode.DownArrow;
            byName["left"] = VirtualKeyCode.LeftArrow;
            byName["right"] = VirtualKeyCode.RightArrow;
            byName["mouse_left"] = VirtualKeyCode.MouseLeft;
            byName["mouse_right"] = VirtualKeyCode.MouseRight;
            byName["mouse_middle"] = VirtualKeyCode.MouseMiddle;
            nameByCode = new string[Enum.GetValues(typeof(VirtualKeyCode)).Length];
            foreach (var pair in byName) nameByCode[(int)pair.Value] = pair.Key;
        }

        /// <summary>ready.keys에 싣는 이름 목록(코드 순서).</summary>
        public static IReadOnlyList<string> Names => nameByCode;

        public static bool TryParse(string name, out VirtualKeyCode code)
        {
            if (name != null) return byName.TryGetValue(name, out code);
            code = default;
            return false;
        }

        public static string NameOf(VirtualKeyCode code) => nameByCode[(int)code];

        public static bool IsMouse(VirtualKeyCode code) => code >= VirtualKeyCode.MouseLeft;
    }

    /// <summary>눌린 키와 마우스 버튼의 집합. 이름은 코드 순서로 돌려준다.</summary>
    public sealed class VirtualKeyState
    {
        readonly SortedSet<VirtualKeyCode> down = new SortedSet<VirtualKeyCode>();

        public int Count => down.Count;
        public IEnumerable<VirtualKeyCode> Codes => down;
        public bool IsDown(VirtualKeyCode code) => down.Contains(code);

        /// <summary>상태가 바뀌었으면 true. 이미 그 상태면 false.</summary>
        public bool Set(VirtualKeyCode code, bool isDown) => isDown ? down.Add(code) : down.Remove(code);

        /// <summary>전부 떼고, 뗀 키 이름을 돌려준다.</summary>
        public List<string> ReleaseAll()
        {
            var names = new List<string>(down.Count);
            foreach (VirtualKeyCode code in down) names.Add(VirtualKeyTable.NameOf(code));
            down.Clear();
            return names;
        }
    }

    /// <summary>어떤 메시지도 timeout 동안 없으면 한 번만 만료를 알린다. 다음 메시지(Touch)가 다시 건다.</summary>
    public sealed class HeartbeatMonitor
    {
        readonly long timeoutTicks;
        long last;
        bool armed;

        public HeartbeatMonitor(long frequency, int timeoutMs = VirtualProtocol.HeartbeatTimeoutMs)
        {
            timeoutTicks = frequency * timeoutMs / 1000;
        }

        public void Touch(long now)
        {
            last = now;
            armed = true;
        }

        public void Stop() => armed = false;

        public bool TryExpire(long now)
        {
            if (!armed || now - last < timeoutTicks) return false;
            armed = false;
            return true;
        }
    }

    /// <summary>바이트를 모아 한 줄(\n 끝, \r 제거) 단위로 자른다. 줄이 한도를 넘으면 false.</summary>
    public sealed class LineBuffer
    {
        readonly int maxBytes;
        readonly List<byte> current = new List<byte>();

        public LineBuffer(int maxBytes = VirtualProtocol.MaxLineBytes) => this.maxBytes = maxBytes;

        public bool Feed(byte[] data, int count, List<string> lines)
        {
            for (int i = 0; i < count; i++)
            {
                byte b = data[i];
                if (b == (byte)'\n')
                {
                    if (current.Count > 0 && current[current.Count - 1] == (byte)'\r') current.RemoveAt(current.Count - 1);
                    if (current.Count > 0) lines.Add(Encoding.UTF8.GetString(current.ToArray()));
                    current.Clear();
                    continue;
                }
                if (current.Count >= maxBytes) return false;
                current.Add(b);
            }
            return true;
        }
    }

    /// <summary>한 줄짜리 평평한 JSON 객체를 읽는 최소 파서. 중첩 객체·배열은 실패로 본다.</summary>
    public static class VirtualJson
    {
        public readonly struct Value
        {
            /// <summary>'s' 문자열, 'n' 숫자, 'b' 불리언, 'z' null.</summary>
            public readonly char Kind;
            public readonly string Text;

            public Value(char kind, string text)
            {
                Kind = kind;
                Text = text;
            }
        }

        public static bool TryParseObject(string line, out Dictionary<string, Value> fields)
        {
            fields = null;
            if (line == null || line.Length > VirtualProtocol.MaxLineBytes) return false;
            var result = new Dictionary<string, Value>();
            int i = 0;
            SkipSpace(line, ref i);
            if (i >= line.Length || line[i] != '{') return false;
            i++;
            SkipSpace(line, ref i);
            if (i < line.Length && line[i] == '}')
            {
                i++;
            }
            else
            {
                while (true)
                {
                    SkipSpace(line, ref i);
                    if (!ReadString(line, ref i, out string key)) return false;
                    SkipSpace(line, ref i);
                    if (i >= line.Length || line[i] != ':') return false;
                    i++;
                    SkipSpace(line, ref i);
                    if (!ReadValue(line, ref i, out Value value)) return false;
                    result[key] = value;
                    SkipSpace(line, ref i);
                    if (i >= line.Length) return false;
                    if (line[i] == ',') { i++; continue; }
                    if (line[i] == '}') { i++; break; }
                    return false;
                }
            }
            SkipSpace(line, ref i);
            if (i != line.Length) return false;
            fields = result;
            return true;
        }

        static void SkipSpace(string s, ref int i)
        {
            while (i < s.Length && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
        }

        static bool ReadValue(string s, ref int i, out Value value)
        {
            value = default;
            if (i >= s.Length) return false;
            char c = s[i];
            if (c == '"')
            {
                if (!ReadString(s, ref i, out string text)) return false;
                value = new Value('s', text);
                return true;
            }
            if (Literal(s, ref i, "true")) { value = new Value('b', "true"); return true; }
            if (Literal(s, ref i, "false")) { value = new Value('b', "false"); return true; }
            if (Literal(s, ref i, "null")) { value = new Value('z', null); return true; }
            int start = i;
            while (i < s.Length && (char.IsDigit(s[i]) || s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) i++;
            if (i == start) return false;
            string number = s.Substring(start, i - start);
            if (!double.TryParse(number, NumberStyles.Float, CultureInfo.InvariantCulture, out double d)
                || double.IsNaN(d) || double.IsInfinity(d)) return false;
            value = new Value('n', number);
            return true;
        }

        static bool Literal(string s, ref int i, string word)
        {
            if (string.CompareOrdinal(s, i, word, 0, word.Length) != 0) return false;
            i += word.Length;
            return true;
        }

        static bool ReadString(string s, ref int i, out string text)
        {
            text = null;
            if (i >= s.Length || s[i] != '"') return false;
            i++;
            var sb = new StringBuilder();
            while (i < s.Length)
            {
                char c = s[i++];
                if (c == '"') { text = sb.ToString(); return true; }
                if (c < 0x20) return false;
                if (c != '\\') { sb.Append(c); continue; }
                if (i >= s.Length) return false;
                char e = s[i++];
                switch (e)
                {
                    case '"': sb.Append('"'); break;
                    case '\\': sb.Append('\\'); break;
                    case '/': sb.Append('/'); break;
                    case 'b': sb.Append('\b'); break;
                    case 'f': sb.Append('\f'); break;
                    case 'n': sb.Append('\n'); break;
                    case 'r': sb.Append('\r'); break;
                    case 't': sb.Append('\t'); break;
                    case 'u':
                        if (i + 4 > s.Length
                            || !int.TryParse(s.Substring(i, 4), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out int code))
                            return false;
                        sb.Append((char)code);
                        i += 4;
                        break;
                    default: return false;
                }
            }
            return false;
        }
    }

    public enum VirtualMessageType { Hello, Key, Move, Point, ReleaseAll, Heartbeat, Bye }

    /// <summary>에이전트가 보낸 한 줄. 쓰지 않는 필드는 기본값이다.</summary>
    public struct VirtualMessage
    {
        public VirtualMessageType Type;
        public int Version;
        public string Session;
        public string Agent;
        public string Token;
        public string Key;
        public bool Down;
        public long Seq;
        public long TNs;
        public double Dx, Dy, X, Y;
        public string Reason;

        /// <summary>한 줄을 읽는다. 형식이 틀리면 false와 이유를 돌려준다(예외를 던지지 않는다).</summary>
        public static bool TryParse(string line, out VirtualMessage message, out string error)
        {
            message = default;
            error = null;
            if (!VirtualJson.TryParseObject(line, out var fields))
            {
                error = "invalid json";
                return false;
            }
            var reader = new FieldReader(fields);
            string type = reader.Str("type", true);
            if (reader.Error != null) { error = reader.Error; return false; }
            var m = new VirtualMessage();
            switch (type)
            {
                case "hello":
                    m.Type = VirtualMessageType.Hello;
                    m.Version = (int)reader.Int("v", true, int.MinValue, int.MaxValue);
                    m.Session = reader.Str("session", false);
                    m.Agent = reader.Str("agent", false);
                    m.Token = reader.Str("token", true);
                    break;
                case "key":
                    m.Type = VirtualMessageType.Key;
                    m.Key = reader.Str("key", true);
                    m.Down = reader.Bool("down", true);
                    m.Seq = reader.Int("seq", true);
                    m.TNs = reader.Int("t_ns", false);
                    break;
                case "move":
                    m.Type = VirtualMessageType.Move;
                    m.Dx = reader.Num("dx", true);
                    m.Dy = reader.Num("dy", true);
                    m.Seq = reader.Int("seq", true);
                    m.TNs = reader.Int("t_ns", false);
                    break;
                case "point":
                    m.Type = VirtualMessageType.Point;
                    m.X = reader.Num("x", true);
                    m.Y = reader.Num("y", true);
                    m.Seq = reader.Int("seq", true);
                    m.TNs = reader.Int("t_ns", false);
                    break;
                case "release_all":
                    m.Type = VirtualMessageType.ReleaseAll;
                    m.Seq = reader.Int("seq", true);
                    m.TNs = reader.Int("t_ns", false);
                    break;
                case "heartbeat":
                    m.Type = VirtualMessageType.Heartbeat;
                    m.TNs = reader.Int("t_ns", false);
                    break;
                case "bye":
                    m.Type = VirtualMessageType.Bye;
                    m.Reason = reader.Str("reason", false);
                    break;
                default:
                    error = "unknown type";
                    return false;
            }
            if (reader.Error != null) { error = reader.Error; return false; }
            message = m;
            return true;
        }

        sealed class FieldReader
        {
            readonly Dictionary<string, VirtualJson.Value> fields;
            public string Error;

            public FieldReader(Dictionary<string, VirtualJson.Value> fields) => this.fields = fields;

            bool Find(string name, bool required, char kind, out VirtualJson.Value value)
            {
                if (!fields.TryGetValue(name, out value) || value.Kind == 'z')
                {
                    if (required && Error == null) Error = "missing " + name;
                    return false;
                }
                if (value.Kind != kind)
                {
                    if (Error == null) Error = "bad " + name;
                    return false;
                }
                return true;
            }

            public string Str(string name, bool required) => Find(name, required, 's', out var v) ? v.Text : "";

            public bool Bool(string name, bool required) => Find(name, required, 'b', out var v) && v.Text == "true";

            public double Num(string name, bool required) =>
                Find(name, required, 'n', out var v) ? double.Parse(v.Text, NumberStyles.Float, CultureInfo.InvariantCulture) : 0.0;

            public long Int(string name, bool required, long min = long.MinValue, long max = long.MaxValue)
            {
                if (!Find(name, required, 'n', out var v)) return 0;
                if (!long.TryParse(v.Text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long n) || n < min || n > max)
                {
                    if (Error == null) Error = "bad " + name;
                    return 0;
                }
                return n;
            }
        }
    }

    /// <summary>첫 메시지(hello) 검증.</summary>
    public static class VirtualHello
    {
        /// <summary>받아들이면 null, 아니면 error의 reason.</summary>
        public static string Check(VirtualMessage message, string expectedToken)
        {
            if (message.Type != VirtualMessageType.Hello) return VirtualProtocol.BadMessage;
            if (!TokenEquals(message.Token, expectedToken)) return VirtualProtocol.BadToken;
            if (message.Version != VirtualProtocol.Version) return VirtualProtocol.BadVersion;
            return null;
        }

        static bool TokenEquals(string a, string b)
        {
            if (a == null || b == null || a.Length != b.Length) return false;
            int diff = 0;
            for (int i = 0; i < a.Length; i++) diff |= a[i] ^ b[i];
            return diff == 0;
        }
    }

    /// <summary>게임이 에이전트에게 보내는 응답 줄(개행 제외).</summary>
    public static class VirtualReplies
    {
        public static string Ready(string game, int pid, string build, IReadOnlyList<string> keys)
        {
            var sb = new StringBuilder(512);
            sb.Append("{\"type\":\"ready\",\"v\":").Append(VirtualProtocol.Version)
                .Append(",\"game\":").Append(Json.Str(game))
                .Append(",\"pid\":").Append(Json.Int(pid))
                .Append(",\"build\":").Append(Json.Str(build))
                .Append(",\"keys\":").Append(StringArray(keys)).Append('}');
            return sb.ToString();
        }

        public static string Ack(long seq, long frame, long tNs) =>
            "{\"type\":\"ack\",\"seq\":" + Json.Int(seq) + ",\"frame\":" + Json.Int(frame) + ",\"t_ns\":" + Json.Int(tNs) + "}";

        public static string Nack(long seq, string reason) =>
            "{\"type\":\"nack\",\"seq\":" + Json.Int(seq) + ",\"reason\":" + Json.Str(reason) + "}";

        public static string Released(IReadOnlyList<string> keys, string reason) =>
            "{\"type\":\"released\",\"keys\":" + StringArray(keys) + ",\"reason\":" + Json.Str(reason) + "}";

        public static string Error(string reason) => "{\"type\":\"error\",\"reason\":" + Json.Str(reason) + "}";

        static string StringArray(IReadOnlyList<string> items)
        {
            var sb = new StringBuilder("[");
            for (int i = 0; i < items.Count; i++) sb.Append(i > 0 ? "," : "").Append(Json.Str(items[i]));
            return sb.Append(']').ToString();
        }
    }

    // ───────── 네트워크: 루프백 TCP, 백그라운드 스레드 ─────────

    /// <summary>
    /// 127.0.0.1:port 수신기. 한 번에 클라이언트 하나. 받은 메시지는 큐로 메인 스레드에 넘기고,
    /// 보내기(Send)는 메인 스레드에서 짧은 쓰기 제한 시간으로 한다.
    /// </summary>
    public sealed class VirtualInputServer : IDisposable
    {
        public enum EventKind { Connected, Disconnected, Message }

        public readonly struct Event
        {
            public readonly EventKind Kind;
            public readonly VirtualMessage Message;

            public Event(EventKind kind, VirtualMessage message)
            {
                Kind = kind;
                Message = message;
            }
        }

        sealed class Connection
        {
            public TcpClient Client;
            public NetworkStream Stream;
            public readonly object SendLock = new object();
            public volatile bool Accepted;
            public volatile bool Closed;
        }

        static readonly UTF8Encoding Utf8 = new UTF8Encoding(false);
        const int WriteTimeoutMs = 200;

        readonly TcpListener listener;
        readonly string token;
        readonly string game;
        readonly string build;
        readonly int pid;
        readonly IReadOnlyList<string> keyNames;
        readonly ConcurrentQueue<Event> inbound = new ConcurrentQueue<Event>();
        readonly object stateLock = new object();
        Connection current;
        volatile bool stopping;
        Thread acceptThread;

        public VirtualInputServer(int port, string token, string game, int pid, string build, IReadOnlyList<string> keyNames)
        {
            listener = new TcpListener(IPAddress.Loopback, port);
            this.token = token;
            this.game = game;
            this.pid = pid;
            this.build = build;
            this.keyNames = keyNames;
        }

        /// <summary>포트를 열지 못하면 예외.</summary>
        public void Start()
        {
            listener.Start();
            acceptThread = new Thread(AcceptLoop) { IsBackground = true, Name = "ArenaVirtualInputAccept" };
            acceptThread.Start();
        }

        public bool TryDequeue(out Event ev) => inbound.TryDequeue(out ev);

        /// <summary>연결돼 있고 hello를 통과한 클라이언트에게 한 줄을 보낸다. 없으면 버린다.</summary>
        public void Send(string line)
        {
            Connection c;
            lock (stateLock) c = current;
            if (c != null && c.Accepted) Write(c, line);
        }

        public void Dispose()
        {
            if (stopping) return;
            stopping = true;
            try { listener.Stop(); }
            catch (Exception e) { Debug.LogWarning("[Arena] virtual input listener stop failed: " + e.Message); }
            Connection c;
            lock (stateLock) c = current;
            if (c != null) Close(c);
            if (acceptThread != null && acceptThread.IsAlive) acceptThread.Join(500);
        }

        void AcceptLoop()
        {
            while (!stopping)
            {
                TcpClient client = null;
                try
                {
                    client = listener.AcceptTcpClient();
                    HandleAccepted(client);
                }
                catch (Exception e)
                {
                    if (stopping) return;
                    Debug.LogWarning("[Arena] virtual input accept failed: " + e.Message);
                    if (client != null) { try { client.Close(); } catch (Exception) { } }
                    Thread.Sleep(100);
                }
            }
        }

        void HandleAccepted(TcpClient client)
        {
            client.NoDelay = true;
            Connection conn = null;
            lock (stateLock)
            {
                if (current == null)
                {
                    conn = new Connection { Client = client, Stream = client.GetStream() };
                    conn.Stream.WriteTimeout = WriteTimeoutMs;
                    current = conn;
                }
            }
            if (conn == null)
            {
                // 이미 연결이 있다. busy를 알리고 닫는다.
                try
                {
                    client.GetStream().WriteTimeout = WriteTimeoutMs;
                    byte[] bytes = Utf8.GetBytes(VirtualReplies.Error(VirtualProtocol.Busy) + "\n");
                    client.GetStream().Write(bytes, 0, bytes.Length);
                }
                catch (Exception e)
                {
                    Debug.LogWarning("[Arena] virtual input busy reply failed: " + e.Message);
                }
                finally
                {
                    client.Close();
                }
                return;
            }
            var thread = new Thread(() => ReadLoop(conn)) { IsBackground = true, Name = "ArenaVirtualInputRead" };
            thread.Start();
        }

        void ReadLoop(Connection conn)
        {
            try
            {
                conn.Stream.ReadTimeout = VirtualProtocol.HelloTimeoutMs;
                var lineBuffer = new LineBuffer();
                var buffer = new byte[1024];
                var lines = new List<string>();
                bool open = true;
                while (open && !stopping)
                {
                    int n = conn.Stream.Read(buffer, 0, buffer.Length);
                    if (n <= 0) break;
                    lines.Clear();
                    if (!lineBuffer.Feed(buffer, n, lines))
                    {
                        Write(conn, VirtualReplies.Error(VirtualProtocol.BadMessage));
                        break;
                    }
                    foreach (string line in lines)
                    {
                        if (!Process(conn, line)) { open = false; break; }
                    }
                }
            }
            catch (Exception e)
            {
                if (!stopping)
                {
                    Debug.LogWarning("[Arena] virtual input connection failed: " + e.Message);
                    if (!conn.Accepted) Write(conn, VirtualReplies.Error(VirtualProtocol.BadMessage));
                }
            }
            finally
            {
                Close(conn);
                lock (stateLock)
                {
                    // 다음 연결의 Connected보다 먼저 큐에 들어가게 current를 비우기 전에 넣는다.
                    if (conn.Accepted) inbound.Enqueue(new Event(EventKind.Disconnected, default));
                    if (current == conn) current = null;
                }
            }
        }

        /// <summary>한 줄을 처리한다. 연결을 닫아야 하면 false.</summary>
        bool Process(Connection conn, string line)
        {
            if (!VirtualMessage.TryParse(line, out VirtualMessage message, out string why))
            {
                Debug.LogWarning("[Arena] virtual input bad message: " + why);
                Write(conn, VirtualReplies.Error(VirtualProtocol.BadMessage));
                return false;
            }
            if (!conn.Accepted)
            {
                string reason = VirtualHello.Check(message, token);
                if (reason != null)
                {
                    Write(conn, VirtualReplies.Error(reason));
                    return false;
                }
                conn.Stream.ReadTimeout = Timeout.Infinite;
                Write(conn, VirtualReplies.Ready(game, pid, build, keyNames));
                conn.Accepted = true;
                inbound.Enqueue(new Event(EventKind.Connected, default));
                return true;
            }
            switch (message.Type)
            {
                case VirtualMessageType.Hello:
                    Write(conn, VirtualReplies.Error(VirtualProtocol.BadMessage));
                    return false;
                case VirtualMessageType.Bye:
                    return false;
                default:
                    inbound.Enqueue(new Event(EventKind.Message, message));
                    return true;
            }
        }

        void Write(Connection conn, string line)
        {
            try
            {
                lock (conn.SendLock)
                {
                    if (conn.Closed) return;
                    byte[] bytes = Utf8.GetBytes(line + "\n");
                    conn.Stream.Write(bytes, 0, bytes.Length);
                }
            }
            catch (Exception e)
            {
                if (!stopping) Debug.LogWarning("[Arena] virtual input send failed: " + e.Message);
                Close(conn);
            }
        }

        void Close(Connection conn)
        {
            conn.Closed = true;
            try { conn.Client.Close(); }
            catch (Exception) { /* 이미 닫힘 */ }
        }
    }

    // ───────── 메인 스레드: Input System 가상 장치에 입력을 넣는다 ─────────

    /// <summary>
    /// 가상 키보드·마우스를 Input System에 추가하고 수신기가 받은 입력을 거기에 넣는다.
    /// 게임 코드는 Keyboard.current·Mouse.current를 그대로 읽는다. 진짜 장치는 꺼서 섞이지 않게 한다.
    /// Update 순서를 앞에 둬서 ack가 같은 프레임의 게임 코드보다 먼저 나간다.
    /// </summary>
    [DefaultExecutionOrder(-10000)]
    public sealed class VirtualInput : MonoBehaviour
    {
        VirtualInputServer server;
        TruthClock clock;
        HeartbeatMonitor heartbeat;
        Keyboard keyboard;
        Mouse mouse;
        InputSettings originalSettings;
        InputSettings patchedSettings;
        MouseState mouseState;
        bool connected;
        bool shutDown;
        readonly VirtualKeyState keys = new VirtualKeyState();
        readonly List<long> pendingAcks = new List<long>();
        readonly List<InputDevice> disabledDevices = new List<InputDevice>();
        readonly List<InputDevice> pendingDisable = new List<InputDevice>();

        /// <summary>수신기를 켠다. 포트를 열지 못하거나 장치를 만들지 못하면 false.</summary>
        public bool Begin(int port, string token, string build, TruthClock truthClock, out string error)
        {
            error = null;
            clock = truthClock;
            heartbeat = new HeartbeatMonitor(clock.Frequency);
            try
            {
                server = new VirtualInputServer(port, token, Application.productName,
                    System.Diagnostics.Process.GetCurrentProcess().Id, build, VirtualKeyTable.Names);
                server.Start();
            }
            catch (Exception e)
            {
                server = null;
                error = "virtual input cannot listen on 127.0.0.1:" + port + " (" + e.Message + ")";
                return false;
            }
            try
            {
                Application.runInBackground = true;
                ApplyFocusSettings();
                keyboard = InputSystem.AddDevice<Keyboard>("QA Virtual Keyboard");
                mouse = InputSystem.AddDevice<Mouse>("QA Virtual Mouse");
                mouseState.position = new Vector2(Screen.width * 0.5f, Screen.height * 0.5f);
                InputSystem.onDeviceChange += OnDeviceChange;
                foreach (InputDevice device in new List<InputDevice>(InputSystem.devices)) DisableIfReal(device);
                keyboard.MakeCurrent();
                mouse.MakeCurrent();
            }
            catch (Exception e)
            {
                error = "virtual input device setup failed (" + e.Message + ")";
                Shutdown();
                return false;
            }
            return true;
        }

        // 창이 전경이 아니어도 장치를 끄거나 입력을 버리지 않게 한다. 에셋은 건드리지 않고 복제본으로 바꾼다.
        void ApplyFocusSettings()
        {
            originalSettings = InputSystem.settings;
            patchedSettings = Instantiate(originalSettings);
            patchedSettings.backgroundBehavior = InputSettings.BackgroundBehavior.IgnoreFocus;
            patchedSettings.editorInputBehaviorInPlayMode = InputSettings.EditorInputBehaviorInPlayMode.AllDeviceInputAlwaysGoesToGameView;
            InputSystem.settings = patchedSettings;
        }

        void OnDeviceChange(InputDevice device, InputDeviceChange change)
        {
            // 나중에 꽂힌 진짜 키보드·마우스도 막는다. 콜백 안에서 바꾸지 않고 다음 Update에서 처리한다.
            if (change == InputDeviceChange.Added || change == InputDeviceChange.Reconnected) pendingDisable.Add(device);
        }

        void DisableIfReal(InputDevice device)
        {
            if (device == keyboard || device == mouse) return;
            if (!(device is Keyboard) && !(device is Mouse)) return;
            if (!device.native || !device.added || !device.enabled) return;
            InputSystem.DisableDevice(device);
            disabledDevices.Add(device);
            keyboard.MakeCurrent();
            mouse.MakeCurrent();
        }

        void Update()
        {
            if (server == null || shutDown) return;
            long now = clock.Now();
            FlushAcks(now);
            foreach (InputDevice device in pendingDisable) DisableIfReal(device);
            pendingDisable.Clear();

            bool gotMessage = false;
            while (server.TryDequeue(out VirtualInputServer.Event ev))
            {
                switch (ev.Kind)
                {
                    case VirtualInputServer.EventKind.Connected:
                        connected = true;
                        heartbeat.Touch(now);
                        break;
                    case VirtualInputServer.EventKind.Disconnected:
                        connected = false;
                        heartbeat.Stop();
                        pendingAcks.Clear();
                        ReleaseAll(VirtualProtocol.Disconnect, false, false);
                        break;
                    case VirtualInputServer.EventKind.Message:
                        gotMessage = true;
                        heartbeat.Touch(now);
                        Apply(ev.Message);
                        break;
                }
            }
            if (!gotMessage && connected && heartbeat.TryExpire(now))
                ReleaseAll(VirtualProtocol.HeartbeatLost, true, false);
        }

        // 입력은 다음 Input System 갱신(다음 프레임 맨 앞)에 장치에 반영된다. 그때 ack를 보내야 프레임·시각이 맞는다.
        void FlushAcks(long now)
        {
            if (pendingAcks.Count == 0) return;
            long ns = VirtualClock.ToNanoseconds(now, clock.Frequency);
            foreach (long seq in pendingAcks) server.Send(VirtualReplies.Ack(seq, Time.frameCount, ns));
            pendingAcks.Clear();
        }

        void Apply(VirtualMessage m)
        {
            switch (m.Type)
            {
                case VirtualMessageType.Key:
                    if (!VirtualKeyTable.TryParse(m.Key, out VirtualKeyCode code))
                    {
                        server.Send(VirtualReplies.Nack(m.Seq, VirtualProtocol.UnknownKey));
                        return;
                    }
                    if (keys.Set(code, m.Down))
                    {
                        if (VirtualKeyTable.IsMouse(code))
                        {
                            mouseState.WithButton(ToMouseButton(code), m.Down);
                            QueueMouse();
                        }
                        else
                        {
                            QueueKeyboard();
                        }
                    }
                    pendingAcks.Add(m.Seq);
                    break;
                case VirtualMessageType.Move:
                    // 프로토콜 dy는 아래가 양수(OS 마우스). Input System의 mouse.delta는 위가 양수이고
                    // PlayerController가 pitchDelta = -delta.y로 읽으므로(PlayerController.cs:126) 부호를 뒤집어 넣는다.
                    mouseState.delta = new Vector2((float)m.Dx, (float)-m.Dy);
                    QueueMouse();
                    mouseState.delta = default;
                    pendingAcks.Add(m.Seq);
                    break;
                case VirtualMessageType.Point:
                    mouseState.position = new Vector2(
                        Mathf.Clamp01((float)m.X) * Screen.width, Mathf.Clamp01((float)m.Y) * Screen.height);
                    QueueMouse();
                    pendingAcks.Add(m.Seq);
                    break;
                case VirtualMessageType.ReleaseAll:
                    ReleaseAll(VirtualProtocol.ReleaseAll, true, true);
                    pendingAcks.Add(m.Seq);
                    break;
            }
        }

        void ReleaseAll(string reason, bool notify, bool always)
        {
            List<string> released = keys.ReleaseAll();
            if (released.Count > 0 && keyboard != null && mouse != null)
            {
                mouseState.buttons = 0;
                QueueKeyboard();
                QueueMouse();
            }
            if (notify && (always || released.Count > 0)) server.Send(VirtualReplies.Released(released, reason));
        }

        void QueueKeyboard()
        {
            var pressed = new List<Key>();
            foreach (VirtualKeyCode code in keys.Codes)
                if (!VirtualKeyTable.IsMouse(code) && Enum.TryParse(code.ToString(), out Key key)) pressed.Add(key);
            InputSystem.QueueStateEvent(keyboard, new KeyboardState(pressed.ToArray()));
        }

        void QueueMouse() => InputSystem.QueueStateEvent(mouse, mouseState);

        static MouseButton ToMouseButton(VirtualKeyCode code)
        {
            switch (code)
            {
                case VirtualKeyCode.MouseRight: return MouseButton.Right;
                case VirtualKeyCode.MouseMiddle: return MouseButton.Middle;
                default: return MouseButton.Left;
            }
        }

        void OnDestroy() => Shutdown();

        void OnApplicationQuit() => Shutdown();

        void Shutdown()
        {
            if (shutDown) return;
            shutDown = true;
            try
            {
                server?.Dispose();
                if (keyboard == null && mouse == null && patchedSettings == null) return;
                InputSystem.onDeviceChange -= OnDeviceChange;
                foreach (InputDevice device in disabledDevices)
                    if (device.added) InputSystem.EnableDevice(device);
                if (keyboard != null && keyboard.added) InputSystem.RemoveDevice(keyboard);
                if (mouse != null && mouse.added) InputSystem.RemoveDevice(mouse);
                if (originalSettings != null) InputSystem.settings = originalSettings;
                if (patchedSettings != null) Destroy(patchedSettings);
            }
            catch (Exception e)
            {
                Debug.LogWarning("[Arena] virtual input shutdown failed: " + e.Message);
            }
        }
    }
}
