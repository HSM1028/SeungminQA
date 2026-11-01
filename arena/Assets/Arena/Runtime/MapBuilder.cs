using System.Collections.Generic;
using UnityEngine;

namespace SeungminQA.Arena
{
    public sealed class BuiltArena
    {
        public readonly Dictionary<int, DoorBehaviour> Doors = new Dictionary<int, DoorBehaviour>();
        public TerminalBehaviour Terminal;
    }

    /// <summary>맵 배치를 기본 도형으로 짓는다. 칸마다 북쪽 기준으로 짓고 면 방향만큼 돌린다.</summary>
    public static class MapBuilder
    {
        const float Half = MapLayout.CellSize / 2f;
        /// <summary>벽 안쪽 면이 InnerHalf(5.7)에 오도록 둔 벽 중심. 이웃 칸 벽과 칸 경계에서 맞닿는다.</summary>
        const float WallCenter = Half - ArenaGeometry.WallThickness / 2f;

        public static BuiltArena Build(MapLayout map, ArenaPalette palette, ArenaSession session, Transform root)
        {
            var built = new BuiltArena();
            foreach (Cell cell in map.Cells)
            {
                var cellRoot = new GameObject("Cell" + cell.Id + "_" + cell.Kind).transform;
                cellRoot.SetParent(root, false);
                cellRoot.localPosition = ArenaGeometry.Center(map, cell.Id);
                BuildFloor(map, session, cell, palette, cellRoot);
                for (int d = 0; d < 4; d++) BuildWall(cell, d, palette.Wall(cell), cellRoot);
                if (cell.Kind == ModuleKind.Corridor) BuildCorridor(cell, palette.Wall(cell), cellRoot);
                if (cell.Kind == ModuleKind.Junction) BuildJunction(palette.Wall(cell), cellRoot);
                BuildProps(map, session, cell, palette, cellRoot);
                if (cell.Id == map.TerminalId) built.Terminal = BuildTerminal(map, session, palette, cellRoot);
                if (cell.Id == map.ExitId)
                    Box("Exit", cellRoot, new Vector3(0f, 0.025f, 0f), new Vector3(2f, 0.05f, 2f), palette.Exit, false);
            }
            foreach (Connection conn in map.Connections)
            {
                if (!conn.HasDoor) continue;
                bool stuck = conn.Id == map.B08ConnectionId && session.Args.BugEnabled("B08");
                Vector3 size = conn.DirFromA % 2 == 0
                    ? new Vector3(ArenaGeometry.DoorWidth, ArenaGeometry.DoorHeight, 0.2f)
                    : new Vector3(0.2f, ArenaGeometry.DoorHeight, ArenaGeometry.DoorWidth);
                var door = Box("Door" + conn.Id, root, ArenaGeometry.EdgePoint(map, conn) + Vector3.up * (ArenaGeometry.DoorHeight / 2f),
                    size, palette.Door, true).AddComponent<DoorBehaviour>();
                door.Init(session, conn.Id, stuck);
                built.Doors[conn.Id] = door;
            }
            return built;
        }

        static void BuildFloor(MapLayout map, ArenaSession session, Cell cell, ArenaPalette palette, Transform cellRoot)
        {
            Material floor = palette.Floor(cell);
            if (cell.Id != map.B01CellId)
            {
                Box("Floor", cellRoot, new Vector3(0f, -0.1f, 0f), new Vector3(MapLayout.CellSize, 0.2f, MapLayout.CellSize), floor, true);
                return;
            }
            // B01 칸: 닫힌 벽 옆에 구덩이를 두고, 덮개 판은 버그가 켜지면 충돌체가 없다.
            var frame = Frame(cellRoot, map.B01Side);
            float pitLength = ArenaGeometry.PitHalfLength * 2f;
            float stripDepth = Half - ArenaGeometry.PitInner;
            float stripCenter = (ArenaGeometry.PitInner + Half) / 2f;
            float sideWidth = Half - ArenaGeometry.PitHalfLength;
            Box("FloorMain", frame, new Vector3(0f, -0.1f, (ArenaGeometry.PitInner - Half) / 2f),
                new Vector3(MapLayout.CellSize, 0.2f, ArenaGeometry.PitInner + Half), floor, true);
            Box("FloorLeft", frame, new Vector3(-(ArenaGeometry.PitHalfLength + sideWidth / 2f), -0.1f, stripCenter),
                new Vector3(sideWidth, 0.2f, stripDepth), floor, true);
            Box("FloorRight", frame, new Vector3(ArenaGeometry.PitHalfLength + sideWidth / 2f, -0.1f, stripCenter),
                new Vector3(sideWidth, 0.2f, stripDepth), floor, true);
            Box("PitCover", frame, new Vector3(0f, -0.1f, stripCenter), new Vector3(pitLength, 0.2f, stripDepth), floor,
                !session.Args.BugEnabled("B01"));
            float depth = ArenaGeometry.PitDepth;
            Box("PitBottom", frame, new Vector3(0f, -depth - 0.1f, stripCenter), new Vector3(pitLength, 0.2f, stripDepth), palette.Pit, true);
            Box("PitFront", frame, new Vector3(0f, -depth / 2f, ArenaGeometry.PitInner - 0.05f), new Vector3(pitLength, depth, 0.1f), palette.Pit, true);
            Box("PitBack", frame, new Vector3(0f, -depth / 2f, Half + 0.05f), new Vector3(pitLength, depth, 0.1f), palette.Pit, true);
            Box("PitLeft", frame, new Vector3(-ArenaGeometry.PitHalfLength - 0.05f, -depth / 2f, stripCenter), new Vector3(0.1f, depth, stripDepth), palette.Pit, true);
            Box("PitRight", frame, new Vector3(ArenaGeometry.PitHalfLength + 0.05f, -depth / 2f, stripCenter), new Vector3(0.1f, depth, stripDepth), palette.Pit, true);
        }

        static void BuildWall(Cell cell, int side, Material wall, Transform cellRoot)
        {
            var frame = Frame(cellRoot, side);
            float h = ArenaGeometry.WallHeight;
            float t = ArenaGeometry.WallThickness;
            if (!cell.Open[side])
            {
                Box("Wall", frame, new Vector3(0f, h / 2f, WallCenter), new Vector3(MapLayout.CellSize, h, t), wall, true);
                return;
            }
            float segment = (MapLayout.CellSize - ArenaGeometry.DoorWidth) / 2f;
            float offset = ArenaGeometry.DoorWidth / 2f + segment / 2f;
            Box("WallL", frame, new Vector3(-offset, h / 2f, WallCenter), new Vector3(segment, h, t), wall, true);
            Box("WallR", frame, new Vector3(offset, h / 2f, WallCenter), new Vector3(segment, h, t), wall, true);
            float lintel = h - ArenaGeometry.DoorHeight;
            Box("Lintel", frame, new Vector3(0f, ArenaGeometry.DoorHeight + lintel / 2f, WallCenter),
                new Vector3(ArenaGeometry.DoorWidth, lintel, t), wall, true);
        }

        static void BuildCorridor(Cell cell, Material wall, Transform cellRoot)
        {
            var frame = Frame(cellRoot, cell.Open[0] ? 0 : 1);
            float length = ArenaGeometry.InnerHalf * 2f;
            Box("InnerL", frame, new Vector3(-2.15f, ArenaGeometry.WallHeight / 2f, 0f), new Vector3(0.3f, ArenaGeometry.WallHeight, length), wall, true);
            Box("InnerR", frame, new Vector3(2.15f, ArenaGeometry.WallHeight / 2f, 0f), new Vector3(0.3f, ArenaGeometry.WallHeight, length), wall, true);
        }

        static void BuildJunction(Material wall, Transform cellRoot)
        {
            const float c = 3.85f;
            var size = new Vector3(3.7f, ArenaGeometry.WallHeight, 3.7f);
            float y = ArenaGeometry.WallHeight / 2f;
            Box("BlockNE", cellRoot, new Vector3(c, y, c), size, wall, true);
            Box("BlockNW", cellRoot, new Vector3(-c, y, c), size, wall, true);
            Box("BlockSE", cellRoot, new Vector3(c, y, -c), size, wall, true);
            Box("BlockSW", cellRoot, new Vector3(-c, y, -c), size, wall, true);
        }

        static void BuildProps(MapLayout map, ArenaSession session, Cell cell, ArenaPalette palette, Transform cellRoot)
        {
            for (int i = 0; i < cell.Props.Count; i++)
            {
                Prop prop = cell.Props[i];
                if (prop.Kind == PropKind.Landmark)
                {
                    var pillar = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
                    pillar.name = "Landmark";
                    pillar.transform.SetParent(cellRoot, false);
                    pillar.transform.localPosition = new Vector3(prop.LocalX, 1.5f, prop.LocalZ);
                    pillar.transform.localScale = new Vector3(1f, 1.5f, 1f);
                    pillar.GetComponent<Renderer>().sharedMaterial = palette.Landmark;
                    continue;
                }
                bool throwing = cell.Id == map.B07CellId && i == map.B07PropIndex && session.Args.BugEnabled("B07");
                Box("Crate", cellRoot, new Vector3(prop.LocalX, 0.5f, prop.LocalZ), Vector3.one, palette.Crate, true)
                    .AddComponent<CrateBehaviour>().Init(session, cell.Id, throwing);
            }
        }

        static TerminalBehaviour BuildTerminal(MapLayout map, ArenaSession session, ArenaPalette palette, Transform cellRoot)
        {
            Vector3 local = ArenaGeometry.TerminalPosition(map) - ArenaGeometry.Center(map, map.TerminalId);
            var holder = new GameObject("TerminalFrame").transform;
            holder.SetParent(cellRoot, false);
            holder.localPosition = local;
            holder.localRotation = Quaternion.Euler(0f, ArenaGeometry.DirYaw(Mathf.Max(0, map.TerminalSide)), 0f);
            var body = Box("Terminal", holder, new Vector3(0f, ArenaGeometry.TerminalHeight / 2f, 0f),
                new Vector3(1.2f, ArenaGeometry.TerminalHeight, ArenaGeometry.TerminalDepth), palette.Terminal, true);
            Box("Screen", holder, new Vector3(0f, 1.0f, -ArenaGeometry.TerminalDepth / 2f - 0.01f), new Vector3(0.9f, 0.5f, 0.02f), palette.TerminalScreen, false);
            var terminal = body.AddComponent<TerminalBehaviour>();
            terminal.Init(session);
            return terminal;
        }

        static Transform Frame(Transform cellRoot, int side)
        {
            var frame = new GameObject("Side" + side).transform;
            frame.SetParent(cellRoot, false);
            frame.localRotation = Quaternion.Euler(0f, ArenaGeometry.DirYaw(side), 0f);
            return frame;
        }

        static GameObject Box(string name, Transform parent, Vector3 localPosition, Vector3 size, Material material, bool collider)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
            go.name = name;
            go.transform.SetParent(parent, false);
            go.transform.localPosition = localPosition;
            go.transform.localScale = size;
            go.GetComponent<Renderer>().sharedMaterial = material;
            if (!collider) Object.DestroyImmediate(go.GetComponent<Collider>());
            return go;
        }
    }
}
