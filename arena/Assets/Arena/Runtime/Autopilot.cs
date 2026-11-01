using System.Collections.Generic;
using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 엔진 정보로 최단 경로를 걷는 스크립트 구동기. 채점기 검증과 버그 탐지 실험용이며 연구 대상 에이전트가 아니다.
    /// 막힌 문은 두 번 눌러 보고 안 열리면 그 연결을 막힘으로 두고 다시 경로를 찾는다.
    /// </summary>
    [DefaultExecutionOrder(-10)]
    public sealed class Autopilot : MonoBehaviour
    {
        enum Goal { Crate, Terminal, Exit, Pit }

        sealed class Step
        {
            public Vector3 Point;
            public int DoorConnection = -1;
        }

        const float ArriveRadius = 0.35f;
        const float DoorStopDistance = 1.6f;
        const float TurnRate = 240f;
        const float StuckSeconds = 6f;

        MapLayout map;
        ArenaSession session;
        BuiltArena built;
        PlayerController player;
        readonly Queue<Goal> goals = new Queue<Goal>();
        readonly HashSet<int> blocked = new HashSet<int>();
        Goal? goal;
        List<Step> steps;
        int stepIndex;
        int lastCell;
        float doorWait = -1f;
        int doorPresses;
        float actionTimer;
        bool actionDone;
        Vector3 progressAnchor;
        float progressTimer;

        public bool Finished { get; private set; }

        public void Init(MapLayout map, ArenaSession session, BuiltArena built, PlayerController player, bool visitBugs)
        {
            this.map = map;
            this.session = session;
            this.built = built;
            this.player = player;
            lastCell = map.StartId;
            if (visitBugs && session.Args.BugEnabled("B07") && map.B07CellId >= 0) goals.Enqueue(Goal.Crate);
            goals.Enqueue(Goal.Terminal);
            goals.Enqueue(Goal.Exit);
            if (visitBugs && session.Args.BugEnabled("B01") && map.B01CellId >= 0) goals.Enqueue(Goal.Pit);
            progressAnchor = player.transform.position;
        }

        void Update()
        {
            player.CmdMove = Vector2.zero;
            player.CmdYawDelta = 0f;
            player.CmdPitchDelta = 0f;
            player.CmdInteractPressed = false;
            player.CmdInteractHeld = false;
            if (Finished) return;

            Vector3 position = player.transform.position;
            int? cell = session.CellAt(position);
            if (cell.HasValue) lastCell = cell.Value;

            if (goal == null)
            {
                if (goals.Count == 0) { Stop("autopilot_done"); return; }
                goal = goals.Dequeue();
                steps = null;
                actionTimer = 0f;
                actionDone = false;
            }
            if (steps == null && !Plan()) return;
            if (Watchdog(position)) return;

            if (stepIndex < steps.Count) FollowStep(position);
            else DoGoalAction();
        }

        bool Plan()
        {
            int target = TargetCell(goal.Value);
            List<int> cells = map.CellPath(lastCell, target, blocked);
            if (cells == null)
            {
                Stop("autopilot_blocked");
                return false;
            }
            steps = new List<Step> { new Step { Point = ArenaGeometry.Center(map, lastCell) } };
            for (int i = 0; i + 1 < cells.Count; i++)
            {
                Connection conn = map.ConnectionBetween(cells[i], cells[i + 1]);
                steps.Add(new Step { Point = ArenaGeometry.EdgePoint(map, conn), DoorConnection = conn.HasDoor ? conn.Id : -1 });
                steps.Add(new Step { Point = ArenaGeometry.Center(map, cells[i + 1]) });
            }
            switch (goal.Value)
            {
                case Goal.Crate: steps.Add(new Step { Point = ArenaGeometry.CrateApproach(map) }); break;
                case Goal.Terminal: steps.Add(new Step { Point = ArenaGeometry.TerminalApproach(map) }); break;
                case Goal.Pit:
                    steps.Add(new Step { Point = ArenaGeometry.PitApproach(map) });
                    steps.Add(new Step { Point = ArenaGeometry.PitCenter(map) });
                    break;
            }
            stepIndex = 0;
            doorWait = -1f;
            doorPresses = 0;
            return true;
        }

        int TargetCell(Goal g)
        {
            switch (g)
            {
                case Goal.Crate: return map.B07CellId;
                case Goal.Terminal: return map.TerminalId;
                case Goal.Pit: return map.B01CellId;
                default: return map.ExitId;
            }
        }

        void FollowStep(Vector3 position)
        {
            Step step = steps[stepIndex];
            if (step.DoorConnection >= 0 && built.Doors.TryGetValue(step.DoorConnection, out DoorBehaviour door) && !door.IsOpen
                && Flat(position, step.Point) <= DoorStopDistance)
            {
                HandleDoor(door, step);
                return;
            }
            // 닫힌 문 앞이 아니면 문 처리 기록을 비운다. 앞 문의 누름 횟수가 다음 문으로 넘어가면
            // 누르지도 않고 막힘으로 판정한다(2026-11-02 게이트 실패 원인).
            doorWait = -1f;
            doorPresses = 0;
            if (Steer(position, step.Point)) stepIndex++;
        }

        void HandleDoor(DoorBehaviour door, Step step)
        {
            if (!Aim(step.Point + Vector3.up * PlayerController.EyeHeight)) return;
            if (doorWait < 0f)
            {
                player.CmdInteractPressed = true;
                doorPresses++;
                doorWait = 0f;
                return;
            }
            doorWait += Time.deltaTime;
            if (doorWait < 0.6f) return;
            if (doorPresses < 2)
            {
                doorWait = -1f;
                return;
            }
            blocked.Add(door.ConnectionId);
            session.LogEvent("autopilot_replan", "\"door\":" + Json.Int(door.ConnectionId));
            steps = null;
        }

        void DoGoalAction()
        {
            switch (goal.Value)
            {
                case Goal.Crate:
                    if (!Aim(ArenaGeometry.CratePosition(map) + Vector3.up * 0.5f)) return;
                    if (!actionDone)
                    {
                        player.CmdInteractPressed = true;
                        actionDone = true;
                        return;
                    }
                    NextGoal();
                    return;
                case Goal.Terminal:
                    if (session.TerminalOn) { NextGoal(); return; }
                    if (!Aim(ArenaGeometry.TerminalPosition(map) + Vector3.up * 1.0f)) return;
                    player.CmdInteractHeld = true;
                    actionTimer += Time.deltaTime;
                    if (actionTimer > 4f) Stop("autopilot_terminal_failed");
                    return;
                case Goal.Exit:
                    if (session.Complete) { NextGoal(); return; }
                    actionTimer += Time.deltaTime;
                    if (actionTimer > 2f) Stop("autopilot_exit_failed");
                    return;
                case Goal.Pit:
                    // 구덩이 가장자리에 걸치면 떨어지지 않는다. 벽 쪽으로 계속 밀어 실제로 빠질 때까지 간다.
                    if (player.transform.position.y < -0.8f) { NextGoal(); return; }
                    Vector3 deep = ArenaGeometry.Center(map, map.B01CellId) + ArenaGeometry.Dir(map.B01Side) * 5.3f;
                    if (Steer(player.transform.position, deep)) player.CmdMove = new Vector2(0f, 1f);
                    actionTimer += Time.deltaTime;
                    if (actionTimer > 4f) Stop("autopilot_pit_failed");
                    return;
                default:
                    NextGoal();
                    return;
            }
        }

        void NextGoal()
        {
            goal = null;
            steps = null;
        }

        bool Watchdog(Vector3 position)
        {
            if (Flat(position, progressAnchor) > 0.3f || doorWait >= 0f || stepIndex >= steps.Count)
            {
                progressAnchor = position;
                progressTimer = 0f;
                return false;
            }
            progressTimer += Time.deltaTime;
            if (progressTimer < StuckSeconds) return false;
            Stop("autopilot_stuck");
            return true;
        }

        bool Steer(Vector3 position, Vector3 target)
        {
            Vector3 to = target - position;
            to.y = 0f;
            if (to.magnitude < ArriveRadius) return true;
            float error = Mathf.DeltaAngle(player.Yaw, Mathf.Atan2(to.x, to.z) * Mathf.Rad2Deg);
            float limit = TurnRate * Time.deltaTime;
            player.CmdYawDelta = Mathf.Clamp(error, -limit, limit);
            player.CmdPitchDelta = Mathf.Clamp(-player.Pitch, -limit, limit);
            if (Mathf.Abs(error) < 25f) player.CmdMove = new Vector2(0f, 1f);
            return false;
        }

        /// <summary>눈에서 목표점을 보도록 시점을 돌린다. 오차가 3도 안이면 true.</summary>
        bool Aim(Vector3 point)
        {
            Vector3 to = point - player.EyePosition;
            float flat = new Vector2(to.x, to.z).magnitude;
            float yawError = Mathf.DeltaAngle(player.Yaw, Mathf.Atan2(to.x, to.z) * Mathf.Rad2Deg);
            float pitchError = Mathf.Atan2(-to.y, flat) * Mathf.Rad2Deg - player.Pitch;
            float limit = TurnRate * Time.deltaTime;
            player.CmdYawDelta = Mathf.Clamp(yawError, -limit, limit);
            player.CmdPitchDelta = Mathf.Clamp(pitchError, -limit, limit);
            return Mathf.Abs(yawError) < 3f && Mathf.Abs(pitchError) < 3f;
        }

        void Stop(string reason)
        {
            Finished = true;
            session.LogEvent(reason, goal.HasValue ? "\"goal\":" + Json.Str(goal.Value.ToString().ToLowerInvariant()) : null);
        }

        static float Flat(Vector3 a, Vector3 b)
        {
            Vector3 d = a - b;
            d.y = 0f;
            return d.magnitude;
        }
    }
}
