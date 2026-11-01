using System.Collections.Generic;
using NUnit.Framework;
using UnityEngine;

namespace SeungminQA.Arena.Tests
{
    public sealed class MapLayoutTests
    {
        const int SeedCount = 200;

        static IEnumerable<MapLayout> Maps()
        {
            for (int seed = 0; seed < SeedCount; seed++) yield return MapLayout.Generate(seed);
        }

        [Test]
        public void SameSeed_SameHash()
        {
            Assert.AreEqual(MapLayout.Generate(7).Hash, MapLayout.Generate(7).Hash);
            Assert.AreEqual(64, MapLayout.Generate(7).Hash.Length);
        }

        [Test]
        public void HundredSeeds_DistinctHashes()
        {
            var hashes = new HashSet<string>();
            for (int seed = 0; seed < 100; seed++) Assert.IsTrue(hashes.Add(MapLayout.Generate(seed).Hash), "seed " + seed);
        }

        [Test]
        public void CellCount_InRange()
        {
            foreach (MapLayout map in Maps())
                Assert.That(map.Cells.Count, Is.InRange(MapLayout.MinCells, MapLayout.MaxCells), "seed " + map.Seed);
        }

        [Test]
        public void StartCell_IsFixed()
        {
            foreach (MapLayout map in Maps())
            {
                Cell start = map.Cells[map.StartId];
                Assert.AreEqual(0, start.X);
                Assert.AreEqual(0, start.Z);
                Assert.AreEqual(ModuleKind.Start, start.Kind);
                Assert.AreEqual(0, start.Style);
                CollectionAssert.AreEqual(new[] { true, false, false, false }, start.Open, "seed " + map.Seed);
                Assert.AreEqual(1, start.Props.Count);
            }
        }

        [Test]
        public void Task_IsReachable_WithoutBugs()
        {
            foreach (MapLayout map in Maps())
            {
                Assert.AreNotEqual(map.StartId, map.TerminalId);
                Assert.AreNotEqual(map.TerminalId, map.ExitId);
                Assert.AreNotEqual(map.StartId, map.ExitId);
                Assert.IsNotNull(map.CellPath(map.StartId, map.TerminalId, null), "seed " + map.Seed);
                Assert.IsNotNull(map.CellPath(map.TerminalId, map.ExitId, null), "seed " + map.Seed);
                Assert.AreEqual(ModuleKind.Room, map.Cells[map.TerminalId].Kind);
                Assert.AreEqual(ModuleKind.Room, map.Cells[map.ExitId].Kind);
            }
        }

        [Test]
        public void Connections_MatchOpenSides()
        {
            foreach (MapLayout map in Maps())
            {
                int open = 0;
                foreach (Cell c in map.Cells) open += c.OpenCount;
                Assert.AreEqual(map.Connections.Count * 2, open, "seed " + map.Seed);
                foreach (Connection conn in map.Connections)
                {
                    Cell a = map.Cells[conn.A], b = map.Cells[conn.B];
                    Assert.AreEqual(a.X + MapLayout.DirX(conn.DirFromA), b.X);
                    Assert.AreEqual(a.Z + MapLayout.DirZ(conn.DirFromA), b.Z);
                }
            }
        }

        [Test]
        public void B04_IsInsideShortestPath()
        {
            foreach (MapLayout map in Maps())
            {
                List<int> path = map.PathToTerminal;
                int index = path.IndexOf(map.B04CellId);
                Assert.That(index, Is.InRange(1, path.Count - 2), "seed " + map.Seed);
            }
        }

        [Test]
        public void B08_IsDoorOnShortestPath_AfterStartRoom()
        {
            foreach (MapLayout map in Maps())
            {
                Connection door = map.Connections[map.B08ConnectionId];
                Assert.IsTrue(door.HasDoor);
                Assert.AreNotEqual(map.StartId, door.A);
                Assert.AreNotEqual(map.StartId, door.B);
                List<int> path = map.PathToTerminal;
                int ia = path.IndexOf(door.A), ib = path.IndexOf(door.B);
                Assert.IsTrue(ia >= 0 && ib >= 0 && Mathf.Abs(ia - ib) == 1, "seed " + map.Seed);
            }
        }

        [Test]
        public void B07_PointsAtCrate()
        {
            int placed = 0;
            foreach (MapLayout map in Maps())
            {
                if (map.B07CellId < 0) continue;
                placed++;
                Assert.AreEqual(PropKind.Crate, map.Cells[map.B07CellId].Props[map.B07PropIndex].Kind);
            }
            Assert.Greater(placed, SeedCount * 9 / 10);
        }

        [Test]
        public void B01_IsClosedSideOfOrdinaryRoom()
        {
            foreach (MapLayout map in Maps())
            {
                if (map.B01CellId < 0) continue;
                Cell cell = map.Cells[map.B01CellId];
                Assert.AreEqual(ModuleKind.Room, cell.Kind);
                Assert.IsFalse(cell.Open[map.B01Side]);
                Assert.AreNotEqual(map.TerminalId, cell.Id);
                Assert.AreNotEqual(map.ExitId, cell.Id);
            }
        }

        [Test]
        public void OptimalPath_StartsAtStart_AndHasLength()
        {
            foreach (MapLayout map in Maps())
            {
                List<Vector3> path = ArenaGeometry.OptimalPath(map);
                Assert.AreEqual(ArenaGeometry.Center(map, map.StartId), path[0]);
                Assert.AreEqual(ArenaGeometry.ExitPoint(map), path[path.Count - 1]);
                Assert.Greater(ArenaGeometry.FlatLength(path), MapLayout.CellSize);
            }
        }
    }
}
