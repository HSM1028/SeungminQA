using UnityEngine;
using UnityEngine.InputSystem;

namespace SeungminQA.Arena
{
    /// <summary>
    /// 1인칭 이동·시점·상호작용. 사람·에이전트는 키보드·마우스(OS 입력)로, 자동 주행은 Cmd 값으로 조작한다.
    /// 이동 속도와 시점 감도는 고정값이며 게임 카드에 그대로 적는다.
    /// </summary>
    [RequireComponent(typeof(CharacterController))]
    public sealed class PlayerController : MonoBehaviour
    {
        public const float MoveSpeed = 4f;
        public const float DegreesPerMouseUnit = 0.1f;
        public const float InteractRange = 2f;
        public const float HoldSeconds = 1f;
        public const float EyeHeight = 1.6f;
        const float MaxStep = 0.1f;

        CharacterController body;
        Transform eye;
        float pitch;
        float verticalSpeed;
        float holdTimer;

        public bool ExternalControl;
        public Vector2 CmdMove;
        public float CmdYawDelta;
        public float CmdPitchDelta;
        public bool CmdInteractPressed;
        public bool CmdInteractHeld;

        public float Yaw { get; private set; }
        public float Pitch => pitch;
        public IInteractable Focus { get; private set; }
        public float HoldProgress => Mathf.Clamp01(holdTimer / HoldSeconds);
        public Vector3 EyePosition => eye.position;

        public void Init(float startYaw)
        {
            body = GetComponent<CharacterController>();
            Yaw = startYaw;
            transform.rotation = Quaternion.Euler(0f, Yaw, 0f);
            var cameraObject = new GameObject("Eye");
            eye = cameraObject.transform;
            eye.SetParent(transform, false);
            eye.localPosition = new Vector3(0f, EyeHeight, 0f);
            var cam = cameraObject.AddComponent<Camera>();
            cam.fieldOfView = 75f;
            cam.nearClipPlane = 0.05f;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.55f, 0.62f, 0.7f);
        }

        void Update()
        {
            // 정지 버그 등으로 한 프레임이 길어져도 한 번에 너무 멀리 움직이지 않게 자른다.
            float dt = Mathf.Min(Time.deltaTime, MaxStep);
            Vector2 move;
            float yawDelta, pitchDelta;
            bool pressed, held;
            if (ExternalControl)
            {
                move = CmdMove;
                yawDelta = CmdYawDelta;
                pitchDelta = CmdPitchDelta;
                pressed = CmdInteractPressed;
                held = CmdInteractHeld;
            }
            else
            {
                ReadDevices(out move, out yawDelta, out pitchDelta, out pressed, out held);
            }

            Yaw += yawDelta;
            pitch = Mathf.Clamp(pitch + pitchDelta, -80f, 80f);
            transform.rotation = Quaternion.Euler(0f, Yaw, 0f);
            eye.localRotation = Quaternion.Euler(pitch, 0f, 0f);

            Vector3 planar = transform.right * move.x + transform.forward * move.y;
            if (planar.sqrMagnitude > 1f) planar.Normalize();
            verticalSpeed = body.isGrounded ? -1f : verticalSpeed - 9.81f * dt;
            body.Move((planar * MoveSpeed + Vector3.up * verticalSpeed) * dt);

            UpdateFocus();
            if (Focus == null)
            {
                holdTimer = 0f;
                return;
            }
            if (Focus.RequiresHold)
            {
                holdTimer = held ? holdTimer + Time.deltaTime : 0f;
                if (holdTimer >= HoldSeconds)
                {
                    holdTimer = 0f;
                    Focus.Interact();
                }
            }
            else if (pressed)
            {
                Focus.Interact();
            }
        }

        void ReadDevices(out Vector2 move, out float yawDelta, out float pitchDelta, out bool pressed, out bool held)
        {
            move = Vector2.zero;
            yawDelta = pitchDelta = 0f;
            pressed = held = false;
            var keyboard = Keyboard.current;
            var mouse = Mouse.current;
            if (keyboard != null)
            {
                if (keyboard.wKey.isPressed) move.y += 1f;
                if (keyboard.sKey.isPressed) move.y -= 1f;
                if (keyboard.dKey.isPressed) move.x += 1f;
                if (keyboard.aKey.isPressed) move.x -= 1f;
                pressed = keyboard.eKey.wasPressedThisFrame;
                held = keyboard.eKey.isPressed;
            }
            if (mouse != null)
            {
                Vector2 delta = mouse.delta.ReadValue();
                yawDelta = delta.x * DegreesPerMouseUnit;
                pitchDelta = -delta.y * DegreesPerMouseUnit;
            }
            if (Application.isFocused)
            {
                Cursor.lockState = CursorLockMode.Locked;
                Cursor.visible = false;
            }
        }

        void UpdateFocus()
        {
            Focus = null;
            if (Physics.Raycast(eye.position, eye.forward, out RaycastHit hit, InteractRange))
                Focus = hit.collider.GetComponentInParent<IInteractable>();
        }
    }
}
