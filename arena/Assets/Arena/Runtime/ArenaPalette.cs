using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>모듈별 재질 묶음. 같은 묶음이 여러 방에 반복되도록 일부러 수를 적게 둔다.</summary>
    [CreateAssetMenu(menuName = "Arena/Palette")]
    public sealed class ArenaPalette : ScriptableObject
    {
        public Material[] RoomFloor = new Material[3];
        public Material[] RoomWall = new Material[3];
        public Material[] CorridorFloor = new Material[2];
        public Material[] CorridorWall = new Material[2];
        public Material[] JunctionFloor = new Material[2];
        public Material[] JunctionWall = new Material[2];
        public Material StartFloor;
        public Material StartWall;
        public Material Landmark;
        public Material Door;
        public Material Terminal;
        public Material TerminalScreen;
        public Material Exit;
        public Material Crate;
        public Material Pit;

        public Material Floor(Cell cell)
        {
            switch (cell.Kind)
            {
                case ModuleKind.Start: return StartFloor;
                case ModuleKind.Corridor: return CorridorFloor[cell.Style];
                case ModuleKind.Junction: return JunctionFloor[cell.Style];
                default: return RoomFloor[cell.Style];
            }
        }

        public Material Wall(Cell cell)
        {
            switch (cell.Kind)
            {
                case ModuleKind.Start: return StartWall;
                case ModuleKind.Corridor: return CorridorWall[cell.Style];
                case ModuleKind.Junction: return JunctionWall[cell.Style];
                default: return RoomWall[cell.Style];
            }
        }
    }
}
