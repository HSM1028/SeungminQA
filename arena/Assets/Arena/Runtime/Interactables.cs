using System;
using UnityEngine;

namespace SeungminQA.Arena
{
    public interface IInteractable
    {
        /// <summary>화면 안내 문구. 빈 문자열이면 안내하지 않는다.</summary>
        string Prompt { get; }
        bool RequiresHold { get; }
        void Interact();
    }

    public sealed class TerminalBehaviour : MonoBehaviour, IInteractable
    {
        ArenaSession session;

        public void Init(ArenaSession session) => this.session = session;

        public string Prompt => session.TerminalOn ? "Terminal ON" : "Hold E";
        public bool RequiresHold => !session.TerminalOn;

        public void Interact()
        {
            session.LogInteract("terminal", null);
            session.ActivateTerminal();
        }
    }

    public sealed class DoorBehaviour : MonoBehaviour, IInteractable
    {
        ArenaSession session;
        bool stuck;

        public int ConnectionId { get; private set; }
        public bool IsOpen { get; private set; }

        public void Init(ArenaSession session, int connectionId, bool stuck)
        {
            this.session = session;
            ConnectionId = connectionId;
            this.stuck = stuck;
        }

        public string Prompt => IsOpen ? "" : "Press E";
        public bool RequiresHold => false;

        public void Interact()
        {
            if (IsOpen) return;
            session.LogInteract("door", "\"door\":" + Json.Int(ConnectionId));
            if (stuck)
            {
                // B08: 문이 열리지 않는다.
                session.LogBug("B08", "\"door\":" + Json.Int(ConnectionId));
                return;
            }
            IsOpen = true;
            GetComponent<Collider>().enabled = false;
            GetComponent<Renderer>().enabled = false;
        }
    }

    public sealed class CrateBehaviour : MonoBehaviour, IInteractable
    {
        ArenaSession session;
        int cellId;
        bool throwing;

        public void Init(ArenaSession session, int cellId, bool throwing)
        {
            this.session = session;
            this.cellId = cellId;
            this.throwing = throwing;
        }

        public string Prompt => "Press E";
        public bool RequiresHold => false;

        public void Interact()
        {
            session.LogInteract("crate", "\"room\":" + Json.Int(cellId));
            if (!throwing) return;
            // B07: 처리되지 않은 예외. Unity가 Player.log에 남긴다.
            session.LogBug("B07", "\"room\":" + Json.Int(cellId));
            throw new InvalidOperationException("Crate inspection failed: inventory slot was null (arena B07)");
        }
    }
}
