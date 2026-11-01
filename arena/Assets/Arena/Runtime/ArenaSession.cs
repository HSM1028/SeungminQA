using System;
using System.Text;
using System.Threading;
using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 한 판의 상태와 정답 로그. 위치 기반 판정(출구, B01 구덩이, B04 정지 구역)도 여기서 한다.
    /// 물리 트리거 대신 좌표로 판정해 결과가 프레임 순서에 흔들리지 않게 한다.
    /// </summary>
    public sealed class ArenaSession
    {
        public const double PoseIntervalSeconds = 0.2;
        public const int StallMilliseconds = 800;

        readonly TruthLogger log;
        readonly Bounds exitZone;
        readonly Bounds b04Zone;
        readonly Bounds b01Zone;
        readonly bool b04Active;
        readonly bool b01Active;
        long lastPoseQpc = long.MinValue;
        bool inB04;
        bool inB01;
        bool ended;

        public MapLayout Map { get; }
        public ArenaArgs Args { get; }
        public bool TerminalOn { get; private set; }
        public bool Complete { get; private set; }

        public ArenaSession(MapLayout map, ArenaArgs args, TruthLogger log)
        {
            Map = map;
            Args = args;
            this.log = log;
            exitZone = new Bounds(ArenaGeometry.ExitPoint(map) + Vector3.up * 1.5f, new Vector3(2f, 4f, 2f));
            b04Active = args.BugEnabled("B04") && map.B04CellId >= 0;
            if (map.B04CellId >= 0)
                b04Zone = new Bounds(ArenaGeometry.Center(map, map.B04CellId) + Vector3.up * 1.5f,
                    new Vector3(ArenaGeometry.InnerHalf * 2f, 4f, ArenaGeometry.InnerHalf * 2f));
            b01Active = args.BugEnabled("B01") && map.B01CellId >= 0;
            if (map.B01CellId >= 0)
            {
                Vector3 normal = ArenaGeometry.Dir(map.B01Side);
                Vector3 size = map.B01Side % 2 == 0
                    ? new Vector3(ArenaGeometry.PitHalfLength * 2f, 0.8f, ArenaGeometry.InnerHalf - ArenaGeometry.PitInner)
                    : new Vector3(ArenaGeometry.InnerHalf - ArenaGeometry.PitInner, 0.8f, ArenaGeometry.PitHalfLength * 2f);
                b01Zone = new Bounds(ArenaGeometry.PitCenter(map) + Vector3.down * (ArenaGeometry.PitDepth - 0.3f), size);
            }
        }

        public void WriteHeader(string build)
        {
            var sb = new StringBuilder(4096);
            sb.Append("{\"type\":\"header\",\"version\":1,\"seed\":").Append(Json.Int(Map.Seed));
            sb.Append(",\"bugs\":[");
            for (int i = 0; i < Args.Bugs.Count; i++) sb.Append(i > 0 ? "," : "").Append(Json.Str(Args.Bugs[i]));
            sb.Append("],\"map_hash\":").Append(Json.Str(Map.Hash));
            sb.Append(",\"start\":").Append(Json.Int(Map.StartId));
            sb.Append(",\"terminal\":{\"room\":").Append(Json.Int(Map.TerminalId))
                .Append(",\"pos\":").Append(Json.Vec(ArenaGeometry.TerminalPosition(Map))).Append('}');
            sb.Append(",\"exit\":{\"room\":").Append(Json.Int(Map.ExitId))
                .Append(",\"pos\":").Append(Json.Vec(ArenaGeometry.ExitPoint(Map))).Append('}');
            sb.Append(",\"rooms\":[");
            for (int i = 0; i < Map.Cells.Count; i++)
            {
                Cell c = Map.Cells[i];
                if (i > 0) sb.Append(',');
                sb.Append("{\"id\":").Append(Json.Int(c.Id))
                    .Append(",\"module\":").Append(Json.Str(c.Kind.ToString().ToLowerInvariant()))
                    .Append(",\"cell\":[").Append(Json.Int(c.X)).Append(',').Append(Json.Int(c.Z)).Append(']')
                    .Append(",\"rot\":0,\"style\":").Append(Json.Int(c.Style))
                    .Append(",\"center\":").Append(Json.Vec(ArenaGeometry.Center(Map, c.Id)))
                    .Append(",\"size\":[").Append(Json.Num(MapLayout.CellSize)).Append(',').Append(Json.Num(MapLayout.CellSize)).Append("]}");
            }
            sb.Append("],\"doors\":[");
            for (int i = 0; i < Map.Connections.Count; i++)
            {
                Connection conn = Map.Connections[i];
                if (i > 0) sb.Append(',');
                bool stuck = conn.Id == Map.B08ConnectionId && Args.BugEnabled("B08");
                sb.Append("{\"id\":").Append(Json.Int(conn.Id))
                    .Append(",\"a\":").Append(Json.Int(conn.A)).Append(",\"b\":").Append(Json.Int(conn.B))
                    .Append(",\"pos\":").Append(Json.Vec(ArenaGeometry.EdgePoint(Map, conn)))
                    .Append(",\"door\":").Append(Json.Bool(conn.HasDoor))
                    .Append(",\"bug\":").Append(stuck ? Json.Str("B08") : "null").Append('}');
            }
            var optimal = ArenaGeometry.OptimalPath(Map);
            sb.Append("],\"optimal_path\":[");
            for (int i = 0; i < optimal.Count; i++) sb.Append(i > 0 ? "," : "").Append(Json.Vec(optimal[i]));
            sb.Append("],\"optimal_length\":").Append(Json.Num(ArenaGeometry.FlatLength(optimal)));
            sb.Append(",\"placements\":{\"B01\":");
            sb.Append(Map.B01CellId >= 0 ? "{\"room\":" + Json.Int(Map.B01CellId) + ",\"side\":" + Json.Int(Map.B01Side) + "}" : "null");
            sb.Append(",\"B04\":{\"room\":").Append(Json.Int(Map.B04CellId)).Append('}');
            sb.Append(",\"B07\":").Append(Map.B07CellId >= 0 ? "{\"room\":" + Json.Int(Map.B07CellId) + "}" : "null");
            sb.Append(",\"B08\":{\"door\":").Append(Json.Int(Map.B08ConnectionId)).Append("}}");
            sb.Append(",\"build\":").Append(Json.Str(build));
            sb.Append(",\"qpc_freq\":").Append(Json.Int(log.Frequency));
            sb.Append(",\"utc_start\":").Append(Json.Str(DateTime.UtcNow.ToString("o")));
            sb.Append('}');
            log.Write(sb.ToString());

            foreach (string bug in Args.Bugs)
                if (!Placed(bug)) LogEvent("bug_unplaced", "\"bug\":" + Json.Str(bug));
        }

        bool Placed(string bug)
        {
            switch (bug)
            {
                case "B01": return Map.B01CellId >= 0;
                case "B04": return Map.B04CellId >= 0;
                case "B07": return Map.B07CellId >= 0;
                case "B08": return Map.B08ConnectionId >= 0;
                default: return false;
            }
        }

        /// <summary>좌표가 속한 칸. 벽·문틀 위에 있으면 null.</summary>
        public int? CellAt(Vector3 position)
        {
            int x = Mathf.RoundToInt(position.x / MapLayout.CellSize);
            int z = Mathf.RoundToInt(position.z / MapLayout.CellSize);
            int id = Map.Find(x, z);
            if (id < 0) return null;
            Vector3 local = position - ArenaGeometry.Center(Map, id);
            if (Mathf.Abs(local.x) > ArenaGeometry.InnerHalf || Mathf.Abs(local.z) > ArenaGeometry.InnerHalf) return null;
            return id;
        }

        public void Tick(Vector3 position, float yaw)
        {
            bool inside = b04Active && b04Zone.Contains(position);
            if (inside && !inB04)
            {
                // B04: 구역에 들어설 때마다 메인 스레드를 멈춘다. 기록이 먼저다.
                LogBug("B04", "\"ms\":" + Json.Int(StallMilliseconds));
                Thread.Sleep(StallMilliseconds);
            }
            inB04 = inside;

            inside = b01Active && b01Zone.Contains(position);
            if (inside && !inB01) LogBug("B01", "\"room\":" + Json.Int(Map.B01CellId));
            inB01 = inside;

            if (TerminalOn && !Complete && exitZone.Contains(position))
            {
                Complete = true;
                LogEvent("task_complete", null);
            }

            long now = log.Now();
            if (lastPoseQpc == long.MinValue || now - lastPoseQpc >= (long)(log.Frequency * PoseIntervalSeconds))
            {
                lastPoseQpc = now;
                int? room = CellAt(position);
                log.Write("{\"type\":\"pose\",\"qpc\":" + Json.Int(now)
                    + ",\"utc\":" + Json.Str(DateTime.UtcNow.ToString("o"))
                    + ",\"frame\":" + Json.Int(Time.frameCount)
                    + ",\"t\":" + Json.Num(log.Seconds(now))
                    + ",\"pos\":" + Json.Vec(position)
                    + ",\"yaw\":" + Json.Num(Mathf.Repeat(yaw, 360f))
                    + ",\"room\":" + (room.HasValue ? Json.Int(room.Value) : "null")
                    + ",\"task\":{\"terminal_on\":" + Json.Bool(TerminalOn) + ",\"complete\":" + Json.Bool(Complete) + "}}");
            }
        }

        public void ActivateTerminal()
        {
            if (TerminalOn) return;
            TerminalOn = true;
            LogEvent("terminal_on", null);
        }

        public void LogInteract(string target, string extra) =>
            LogEvent("interact", "\"target\":" + Json.Str(target) + (extra != null ? "," + extra : ""));

        public void LogBug(string id, string extra) =>
            LogEvent("bug_trigger", "\"bug\":" + Json.Str(id) + (extra != null ? "," + extra : ""));

        /// <summary>detail은 중괄호 없는 JSON 속성 목록이다.</summary>
        public void LogEvent(string name, string detail)
        {
            if (ended) return;
            long now = log.Now();
            log.Write("{\"type\":\"event\",\"qpc\":" + Json.Int(now) + ",\"t\":" + Json.Num(log.Seconds(now))
                + ",\"name\":" + Json.Str(name) + ",\"detail\":{" + (detail ?? "") + "}}");
        }

        public void End()
        {
            if (ended) return;
            LogEvent("session_end", null);
            ended = true;
        }
    }
}
