using System.Collections.Generic;
using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>맵 배치를 월드 좌표로 바꾸는 규칙. 빌더·자동 주행·정답 로그가 같은 값을 쓴다.</summary>
    public static class ArenaGeometry
    {
        public const float WallThickness = 0.3f;
        public const float WallHeight = 3.5f;
        public const float DoorWidth = 2.4f;
        public const float DoorHeight = 3.0f;
        /// <summary>칸 중심에서 안쪽 벽면까지 거리.</summary>
        public const float InnerHalf = 5.7f;
        public const float TerminalDepth = 0.6f;
        public const float TerminalHeight = 1.4f;
        public const float PitDepth = 1.5f;
        public const float PitInner = 4.5f;
        public const float PitHalfLength = 1.5f;

        public static Vector3 Dir(int dir) => new Vector3(MapLayout.DirX(dir), 0f, MapLayout.DirZ(dir));

        public static float DirYaw(int dir) => dir * 90f;

        public static Vector3 Center(MapLayout map, int cell) =>
            new Vector3(map.Cells[cell].X * MapLayout.CellSize, 0f, map.Cells[cell].Z * MapLayout.CellSize);

        public static Vector3 EdgePoint(MapLayout map, Connection conn) =>
            Center(map, conn.A) + Dir(conn.DirFromA) * (MapLayout.CellSize / 2f);

        public static Vector3 PropPosition(MapLayout map, int cell, Prop prop) =>
            Center(map, cell) + new Vector3(prop.LocalX, 0f, prop.LocalZ);

        public static Vector3 TerminalPosition(MapLayout map)
        {
            Vector3 center = Center(map, map.TerminalId);
            if (map.TerminalSide < 0) return center + new Vector3(3.5f, 0f, 3.5f);
            return center + Dir(map.TerminalSide) * (InnerHalf - TerminalDepth / 2f);
        }

        public static Vector3 TerminalApproach(MapLayout map)
        {
            Vector3 center = Center(map, map.TerminalId);
            if (map.TerminalSide < 0) return center + new Vector3(2.4f, 0f, 2.4f);
            return center + Dir(map.TerminalSide) * (InnerHalf - TerminalDepth - 1.0f);
        }

        public static Vector3 ExitPoint(MapLayout map) => Center(map, map.ExitId);

        public static Vector3 CratePosition(MapLayout map) =>
            PropPosition(map, map.B07CellId, map.Cells[map.B07CellId].Props[map.B07PropIndex]);

        public static Vector3 CrateApproach(MapLayout map) => CratePosition(map) + new Vector3(-1.3f, 0f, 0f);

        public static Vector3 PitCenter(MapLayout map) =>
            Center(map, map.B01CellId) + Dir(map.B01Side) * ((PitInner + InnerHalf) / 2f);

        public static Vector3 PitApproach(MapLayout map) => Center(map, map.B01CellId) + Dir(map.B01Side) * 3.5f;

        /// <summary>칸 경로를 지나는 점: 각 연결의 문 위치와 다음 칸 중심. 첫 칸 중심은 넣지 않는다.</summary>
        public static List<Vector3> Route(MapLayout map, List<int> cells)
        {
            var points = new List<Vector3>();
            for (int i = 0; i + 1 < cells.Count; i++)
            {
                points.Add(EdgePoint(map, map.ConnectionBetween(cells[i], cells[i + 1])));
                points.Add(Center(map, cells[i + 1]));
            }
            return points;
        }

        /// <summary>시작 → 단말기 앞 → 출구의 기준 경로(버그 무시). SPL 분모로 쓴다.</summary>
        public static List<Vector3> OptimalPath(MapLayout map)
        {
            var points = new List<Vector3> { Center(map, map.StartId) };
            points.AddRange(Route(map, map.CellPath(map.StartId, map.TerminalId, null)));
            points.Add(TerminalApproach(map));
            points.Add(Center(map, map.TerminalId));
            points.AddRange(Route(map, map.CellPath(map.TerminalId, map.ExitId, null)));
            return points;
        }

        public static float FlatLength(List<Vector3> points)
        {
            float length = 0f;
            for (int i = 1; i < points.Count; i++)
            {
                Vector3 d = points[i] - points[i - 1];
                d.y = 0f;
                length += d.magnitude;
            }
            return length;
        }
    }
}
