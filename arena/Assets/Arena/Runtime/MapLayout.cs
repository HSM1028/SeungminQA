using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace SeungminQA.Arena
{
    public enum ModuleKind { Start, Room, Corridor, Junction }

    public enum PropKind { Landmark, Crate }

    public sealed class Prop
    {
        public PropKind Kind;
        public float LocalX;
        public float LocalZ;
    }

    public sealed class Cell
    {
        public int Id;
        public int X;
        public int Z;
        public ModuleKind Kind = ModuleKind.Room;
        public int Style;
        /// <summary>열린 면. 0 북(+Z), 1 동(+X), 2 남(-Z), 3 서(-X).</summary>
        public readonly bool[] Open = new bool[4];
        public readonly List<Prop> Props = new List<Prop>();

        public int OpenCount
        {
            get
            {
                int n = 0;
                foreach (bool open in Open)
                    if (open) n++;
                return n;
            }
        }
    }

    public sealed class Connection
    {
        public int Id;
        public int A;
        public int B;
        public int DirFromA;
        public bool HasDoor;
    }

    /// <summary>
    /// 시드 하나로 정해지는 맵 배치. Unity에 의존하지 않는다.
    /// 버그 위치는 켜고 끄는 것과 무관하게 항상 계산한다. 같은 시드면 버그 설정이 달라도 같은 맵이다.
    /// </summary>
    public sealed class MapLayout
    {
        public const float CellSize = 12f;
        public const int MinCells = 8;
        public const int MaxCells = 14;
        public const int GridLimit = 6;
        public const float CrateLocalX = 3f;
        public const float CrateLocalZ = -2f;

        static readonly int[] Dx = { 0, 1, 0, -1 };
        static readonly int[] Dz = { 1, 0, -1, 0 };
        static readonly float[,] Corners = { { 4.5f, 4.5f }, { -4.5f, 4.5f }, { 4.5f, -4.5f }, { -4.5f, -4.5f } };

        readonly Dictionary<int, int> byGrid = new Dictionary<int, int>();
        readonly List<List<Connection>> adjacency = new List<List<Connection>>();

        public int Seed { get; private set; }
        public List<Cell> Cells { get; } = new List<Cell>();
        public List<Connection> Connections { get; } = new List<Connection>();
        public int StartId { get; private set; }
        public int TerminalId { get; private set; }
        /// <summary>단말기가 붙은 닫힌 면. 닫힌 면이 없으면 -1(모서리 배치).</summary>
        public int TerminalSide { get; private set; } = -1;
        public int ExitId { get; private set; }
        public List<int> PathToTerminal { get; private set; }
        public int B01CellId { get; private set; } = -1;
        public int B01Side { get; private set; } = -1;
        public int B04CellId { get; private set; } = -1;
        public int B07CellId { get; private set; } = -1;
        public int B07PropIndex { get; private set; } = -1;
        public int B08ConnectionId { get; private set; } = -1;
        public string Hash { get; private set; }

        public static int DirX(int dir) => Dx[dir];
        public static int DirZ(int dir) => Dz[dir];
        public static int Opposite(int dir) => (dir + 2) % 4;

        public static MapLayout Generate(int seed)
        {
            var map = new MapLayout { Seed = seed };
            var rng = new Random(seed);

            // 시작 방은 모든 시드에서 같다: (0,0), 북쪽 한 면만 열림.
            map.StartId = map.AddCell(0, 0).Id;
            map.Cells[map.StartId].Kind = ModuleKind.Start;
            map.Connect(map.StartId, map.AddCell(0, 1).Id, 0);

            int target = rng.Next(MinCells, MaxCells + 1);
            while (map.Cells.Count < target)
            {
                var candidates = new List<(int cell, int dir)>();
                foreach (Cell c in map.Cells)
                {
                    if (c.Id == map.StartId) continue;
                    for (int d = 0; d < 4; d++)
                    {
                        int nx = c.X + Dx[d], nz = c.Z + Dz[d];
                        if (Math.Abs(nx) > GridLimit || Math.Abs(nz) > GridLimit || map.Find(nx, nz) >= 0) continue;
                        candidates.Add((c.Id, d));
                    }
                }
                if (candidates.Count == 0) break;
                var pick = candidates[rng.Next(candidates.Count)];
                Cell from = map.Cells[pick.cell];
                map.Connect(from.Id, map.AddCell(from.X + Dx[pick.dir], from.Z + Dz[pick.dir]).Id, pick.dir);
            }

            // 순환 연결 1~2개. 시작 방은 제외한다.
            int loops = rng.Next(1, 3);
            var loopCandidates = new List<(int a, int b, int dir)>();
            foreach (Cell c in map.Cells)
            {
                if (c.Id == map.StartId) continue;
                for (int d = 0; d < 2; d++)
                {
                    int other = map.Find(c.X + Dx[d], c.Z + Dz[d]);
                    if (other < 0 || other == map.StartId || c.Open[d]) continue;
                    loopCandidates.Add((c.Id, other, d));
                }
            }
            for (int i = 0; i < loops && loopCandidates.Count > 0; i++)
            {
                int k = rng.Next(loopCandidates.Count);
                var loop = loopCandidates[k];
                loopCandidates.RemoveAt(k);
                map.Connect(loop.a, loop.b, loop.dir);
            }

            int[] fromStart = map.Distances(map.StartId);
            map.TerminalId = ArgMax(fromStart, map.StartId, -1);
            int[] fromTerminal = map.Distances(map.TerminalId);
            map.ExitId = ArgMax(fromTerminal, map.StartId, map.TerminalId);

            foreach (Cell c in map.Cells)
            {
                if (c.Id == map.StartId) continue;
                if (c.Id == map.TerminalId || c.Id == map.ExitId) { c.Kind = ModuleKind.Room; continue; }
                bool straight = c.OpenCount == 2 && ((c.Open[0] && c.Open[2]) || (c.Open[1] && c.Open[3]));
                if (straight) c.Kind = rng.NextDouble() < 0.6 ? ModuleKind.Corridor : ModuleKind.Room;
                else if (c.OpenCount >= 3) c.Kind = rng.NextDouble() < 0.5 ? ModuleKind.Junction : ModuleKind.Room;
                else c.Kind = ModuleKind.Room;
            }
            foreach (Cell c in map.Cells)
                c.Style = c.Kind == ModuleKind.Start ? 0 : rng.Next(c.Kind == ModuleKind.Room ? 3 : 2);
            foreach (Connection conn in map.Connections)
                conn.HasDoor = conn.A != map.StartId && rng.NextDouble() < 0.3;

            Cell terminal = map.Cells[map.TerminalId];
            for (int d = 0; d < 4 && map.TerminalSide < 0; d++)
                if (!terminal.Open[d]) map.TerminalSide = d;

            map.Cells[map.StartId].Props.Add(new Prop { Kind = PropKind.Landmark, LocalX = 4.5f, LocalZ = 4.5f });
            foreach (Cell c in map.Cells)
            {
                if (c.Kind != ModuleKind.Room) continue;
                int count = rng.Next(0, 3);
                var order = new List<int> { 0, 1, 2, 3 };
                for (int i = 0; i < count; i++)
                {
                    int k = rng.Next(order.Count);
                    c.Props.Add(new Prop { Kind = PropKind.Landmark, LocalX = Corners[order[k], 0], LocalZ = Corners[order[k], 1] });
                    order.RemoveAt(k);
                }
                if (c.Id != map.TerminalId && c.Id != map.ExitId && rng.NextDouble() < 0.4)
                    c.Props.Add(new Prop { Kind = PropKind.Crate, LocalX = CrateLocalX, LocalZ = CrateLocalZ });
            }
            map.EnsureOneCrate();

            map.PathToTerminal = map.CellPath(map.StartId, map.TerminalId, null);
            map.PlaceBugs(rng);
            map.Hash = map.ComputeHash();
            return map;
        }

        public int Find(int x, int z) => byGrid.TryGetValue(Key(x, z), out int id) ? id : -1;

        public IReadOnlyList<Connection> ConnectionsOf(int cell) => adjacency[cell];

        public static int Other(Connection conn, int cell) => conn.A == cell ? conn.B : conn.A;

        public Connection ConnectionBetween(int a, int b)
        {
            foreach (Connection conn in adjacency[a])
                if (Other(conn, a) == b) return conn;
            return null;
        }

        /// <summary>BFS 최단 칸 경로. 막힌 연결은 건너뛴다. 길이 없으면 null.</summary>
        public List<int> CellPath(int from, int to, ICollection<int> blockedConnections)
        {
            var parent = new int[Cells.Count];
            for (int i = 0; i < parent.Length; i++) parent[i] = -2;
            var queue = new Queue<int>();
            parent[from] = -1;
            queue.Enqueue(from);
            while (queue.Count > 0)
            {
                int cell = queue.Dequeue();
                if (cell == to) break;
                foreach (Connection conn in adjacency[cell])
                {
                    if (blockedConnections != null && blockedConnections.Contains(conn.Id)) continue;
                    int next = Other(conn, cell);
                    if (parent[next] != -2) continue;
                    parent[next] = cell;
                    queue.Enqueue(next);
                }
            }
            if (parent[to] == -2) return null;
            var path = new List<int>();
            for (int c = to; c != -1; c = parent[c]) path.Add(c);
            path.Reverse();
            return path;
        }

        public int[] Distances(int from)
        {
            var dist = new int[Cells.Count];
            for (int i = 0; i < dist.Length; i++) dist[i] = -1;
            var queue = new Queue<int>();
            dist[from] = 0;
            queue.Enqueue(from);
            while (queue.Count > 0)
            {
                int cell = queue.Dequeue();
                foreach (Connection conn in adjacency[cell])
                {
                    int next = Other(conn, cell);
                    if (dist[next] >= 0) continue;
                    dist[next] = dist[cell] + 1;
                    queue.Enqueue(next);
                }
            }
            return dist;
        }

        static int Key(int x, int z) => (x + 100) * 1000 + (z + 100);

        static int ArgMax(int[] values, int excludeA, int excludeB)
        {
            int best = -1;
            for (int i = 0; i < values.Length; i++)
            {
                if (i == excludeA || i == excludeB) continue;
                if (best < 0 || values[i] > values[best]) best = i;
            }
            return best;
        }

        Cell AddCell(int x, int z)
        {
            var cell = new Cell { Id = Cells.Count, X = x, Z = z };
            Cells.Add(cell);
            adjacency.Add(new List<Connection>());
            byGrid[Key(x, z)] = cell.Id;
            return cell;
        }

        void Connect(int a, int b, int dir)
        {
            Cells[a].Open[dir] = true;
            Cells[b].Open[Opposite(dir)] = true;
            var conn = new Connection { Id = Connections.Count, A = a, B = b, DirFromA = dir };
            Connections.Add(conn);
            adjacency[a].Add(conn);
            adjacency[b].Add(conn);
        }

        void EnsureOneCrate()
        {
            foreach (Cell c in Cells)
                foreach (Prop p in c.Props)
                    if (p.Kind == PropKind.Crate) return;
            foreach (Cell c in Cells)
            {
                if (c.Kind != ModuleKind.Room || c.Id == TerminalId || c.Id == ExitId) continue;
                c.Props.Add(new Prop { Kind = PropKind.Crate, LocalX = CrateLocalX, LocalZ = CrateLocalZ });
                return;
            }
        }

        void PlaceBugs(Random rng)
        {
            var onPath = new HashSet<int>(PathToTerminal);

            // B04: 단말기 가는 최단 경로의 중간 칸. 복도가 있으면 복도.
            var interior = PathToTerminal.GetRange(1, PathToTerminal.Count - 2);
            var corridors = interior.FindAll(id => Cells[id].Kind == ModuleKind.Corridor);
            var pool = corridors.Count > 0 ? corridors : interior;
            B04CellId = pool[rng.Next(pool.Count)];

            // B08: 시작 방 출구를 뺀 최단 경로 위 연결 하나. 이 연결에는 항상 문이 있다.
            int edge = 1 + rng.Next(PathToTerminal.Count - 2);
            Connection stuck = ConnectionBetween(PathToTerminal[edge], PathToTerminal[edge + 1]);
            stuck.HasDoor = true;
            B08ConnectionId = stuck.Id;

            // B07: 경로에 붙은 곁방의 상자를 우선한다.
            var crates = new List<(int cell, int prop)>();
            var nearPath = new List<(int cell, int prop)>();
            foreach (Cell c in Cells)
            {
                for (int i = 0; i < c.Props.Count; i++)
                {
                    if (c.Props[i].Kind != PropKind.Crate) continue;
                    crates.Add((c.Id, i));
                    if (onPath.Contains(c.Id)) continue;
                    foreach (Connection conn in adjacency[c.Id])
                    {
                        if (!onPath.Contains(Other(conn, c.Id))) continue;
                        nearPath.Add((c.Id, i));
                        break;
                    }
                }
            }
            var cratePool = nearPath.Count > 0 ? nearPath : crates;
            if (cratePool.Count > 0)
            {
                var crate = cratePool[rng.Next(cratePool.Count)];
                B07CellId = crate.cell;
                B07PropIndex = crate.prop;
            }

            // B01: 시작·단말기·출구가 아닌 방의 닫힌 벽 쪽.
            var pits = new List<(int cell, int side)>();
            foreach (Cell c in Cells)
            {
                if (c.Kind != ModuleKind.Room || c.Id == TerminalId || c.Id == ExitId) continue;
                for (int d = 0; d < 4; d++)
                    if (!c.Open[d]) pits.Add((c.Id, d));
            }
            if (pits.Count > 0)
            {
                var pit = pits[rng.Next(pits.Count)];
                B01CellId = pit.cell;
                B01Side = pit.side;
            }
        }

        string ComputeHash()
        {
            var sb = new StringBuilder();
            var inv = CultureInfo.InvariantCulture;
            foreach (Cell c in Cells)
            {
                sb.Append("c").Append(c.Id).Append(',').Append(c.X).Append(',').Append(c.Z).Append(',')
                    .Append((int)c.Kind).Append(',').Append(c.Style).Append(',');
                foreach (bool open in c.Open) sb.Append(open ? '1' : '0');
                foreach (Prop p in c.Props)
                    sb.Append(";p").Append((int)p.Kind).Append(',').Append(p.LocalX.ToString("0.###", inv))
                        .Append(',').Append(p.LocalZ.ToString("0.###", inv));
                sb.Append('\n');
            }
            foreach (Connection conn in Connections)
                sb.Append("k").Append(conn.Id).Append(',').Append(conn.A).Append(',').Append(conn.B)
                    .Append(',').Append(conn.DirFromA).Append(',').Append(conn.HasDoor ? 1 : 0).Append('\n');
            sb.Append("t").Append(TerminalId).Append(',').Append(TerminalSide).Append(";e").Append(ExitId)
                .Append(";b").Append(B01CellId).Append(',').Append(B01Side).Append(',').Append(B04CellId)
                .Append(',').Append(B07CellId).Append(',').Append(B07PropIndex).Append(',').Append(B08ConnectionId);
            using (var sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(Encoding.UTF8.GetBytes(sb.ToString()));
                var hex = new StringBuilder(digest.Length * 2);
                foreach (byte b in digest) hex.Append(b.ToString("x2", inv));
                return hex.ToString();
            }
        }
    }
}
