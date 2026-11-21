using System;
using System.IO;
using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 시작 순서: 인자 → 맵 배치 → 정답 로그 머리 → 짓기 → 플레이어 → (자동 주행).
    /// 의존성은 여기서 만들어 넘긴다. 전역 정적 상태를 두지 않는다.
    /// </summary>
    public sealed class ArenaBootstrap : MonoBehaviour
    {
        [SerializeField] ArenaPalette palette;

        ArenaSession session;
        TruthLogger logger;
        PlayerController player;
        Autopilot autopilot;
        VirtualInput virtualInput;
        float quitAt = -1f;
        bool autopilotQuitScheduled;
        bool ended;

        void Awake()
        {
            Application.targetFrameRate = 60;
            QualitySettings.vSyncCount = 0;
            Application.runInBackground = true;
            var hud = gameObject.AddComponent<ArenaHud>();
            string defaultTruth = Path.Combine(Path.GetTempPath(), "arena-truth.jsonl");

            string error = null;
            if (palette == null) error = "palette asset is not assigned";
            if (error != null || !ArenaArgs.TryParse(Environment.GetCommandLineArgs(), defaultTruth, out ArenaArgs args, out error))
            {
                logger = new TruthLogger(defaultTruth);
                long now = logger.Now();
                logger.Write("{\"type\":\"event\",\"qpc\":" + Json.Int(now) + ",\"t\":0,\"name\":\"arg_error\",\"detail\":{\"message\":"
                    + Json.Str(error) + "}}");
                hud.ShowError(error);
                quitAt = Time.realtimeSinceStartup + 5f;
                return;
            }

            Screen.SetResolution(args.Width, args.Height, FullScreenMode.Windowed);
            MapLayout map = MapLayout.Generate(args.Seed);
            logger = new TruthLogger(args.TruthPath);
            session = new ArenaSession(map, args, logger);
            string build = Application.productName + " " + Application.version + " / Unity " + Application.unityVersion;
            session.WriteHeader(build);
            BuiltArena built = MapBuilder.Build(map, palette, session, transform);

            var playerObject = new GameObject("Player");
            playerObject.transform.position = ArenaGeometry.Center(map, map.StartId) + Vector3.up * 0.05f;
            var body = playerObject.AddComponent<CharacterController>();
            body.height = 1.8f;
            body.radius = 0.35f;
            body.center = new Vector3(0f, 0.9f, 0f);
            body.stepOffset = 0.3f;
            player = playerObject.AddComponent<PlayerController>();
            player.Init(0f);
            hud.Bind(session, player);

            if (args.Autopilot)
            {
                player.ExternalControl = true;
                autopilot = playerObject.AddComponent<Autopilot>();
                autopilot.Init(map, session, built, player, args.AutopilotBugs);
            }
            if (args.QuitAfterSeconds > 0f) quitAt = Time.realtimeSinceStartup + args.QuitAfterSeconds;

            if (args.QaInputEnabled)
            {
                // 가상 입력 수신기. 정답 로그 머리는 ArenaSession 소유라 사건으로 남긴다.
                virtualInput = gameObject.AddComponent<VirtualInput>();
                if (virtualInput.Begin(args.QaInputPort, args.QaInputToken, build, logger.Clock, out string inputError))
                {
                    session.LogEvent("qa_input", "\"mode\":\"virtual\",\"port\":" + Json.Int(args.QaInputPort));
                }
                else
                {
                    session.LogEvent("qa_input_error", "\"message\":" + Json.Str(inputError));
                    hud.ShowError(inputError);
                    quitAt = Time.realtimeSinceStartup + 5f;
                }
            }
        }

        void Update()
        {
            if (session != null) session.Tick(player.transform.position, player.Yaw);
            if (autopilot != null && autopilot.Finished && !autopilotQuitScheduled)
            {
                // -quit-after가 있어도 자동 주행이 끝나면 1초 뒤 먼저 끝낸다.
                autopilotQuitScheduled = true;
                float soon = Time.realtimeSinceStartup + 1f;
                quitAt = quitAt > 0f ? Mathf.Min(quitAt, soon) : soon;
            }
            if (quitAt > 0f && Time.realtimeSinceStartup >= quitAt) Quit();
        }

        void OnApplicationQuit() => EndSession();

        void Quit()
        {
            EndSession();
#if UNITY_EDITOR
            UnityEditor.EditorApplication.isPlaying = false;
#else
            Application.Quit();
#endif
        }

        void EndSession()
        {
            if (ended) return;
            ended = true;
            session?.End();
            logger?.Dispose();
        }
    }
}
