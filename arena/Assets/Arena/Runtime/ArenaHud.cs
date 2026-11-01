using UnityEngine;

namespace SeungminQA.Arena
{
    /// <summary>조준점, 상호작용 안내, 과제 문구 한 줄. OCR이 읽기 쉽도록 어두운 바탕에 흰 글자.</summary>
    public sealed class ArenaHud : MonoBehaviour
    {
        ArenaSession session;
        PlayerController player;
        string error;
        GUIStyle text;
        GUIStyle cross;

        public void Bind(ArenaSession session, PlayerController player)
        {
            this.session = session;
            this.player = player;
        }

        public void ShowError(string message) => error = message;

        void OnGUI()
        {
            if (text == null)
            {
                text = new GUIStyle(GUI.skin.box) { fontSize = 22, alignment = TextAnchor.MiddleCenter };
                text.normal.textColor = Color.white;
                cross = new GUIStyle(GUI.skin.label) { fontSize = 26, alignment = TextAnchor.MiddleCenter };
                cross.normal.textColor = Color.white;
            }
            if (error != null)
            {
                GUI.Box(new Rect(20, 20, Screen.width - 40, 120), "Arena argument error\n" + error, text);
                return;
            }
            if (session == null || player == null) return;

            float cx = Screen.width / 2f, cy = Screen.height / 2f;
            GUI.Label(new Rect(cx - 15, cy - 15, 30, 30), "+", cross);
            string task = session.Complete ? "Complete" : session.TerminalOn ? "Go to the exit" : "Find the terminal";
            GUI.Box(new Rect(16, 16, 280, 40), task, text);
            var focus = player.Focus;
            if (focus == null || string.IsNullOrEmpty(focus.Prompt)) return;
            string prompt = focus.RequiresHold && player.HoldProgress > 0f
                ? focus.Prompt + " " + Mathf.RoundToInt(player.HoldProgress * 100f) + "%"
                : focus.Prompt;
            GUI.Box(new Rect(cx - 110, cy + 40, 220, 40), prompt, text);
        }
    }
}
