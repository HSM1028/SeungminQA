using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace SeungminQA.Arena.Editor
{
    /// <summary>
    /// 재질·팔레트·씬·플레이어 설정을 코드로 만든다. 여러 번 실행해도 같은 결과가 나온다.
    /// 배치 실행: -executeMethod SeungminQA.Arena.Editor.ArenaProjectSetup.Setup
    /// </summary>
    public static class ArenaProjectSetup
    {
        public const string ScenePath = "Assets/Arena/Scenes/Arena.unity";
        const string MaterialDir = "Assets/Arena/Materials";
        const string PalettePath = "Assets/Arena/Settings/ArenaPalette.asset";

        [MenuItem("Arena/Setup Project")]
        public static void Setup()
        {
            EnsureFolder("Assets/Arena", "Materials");
            EnsureFolder("Assets/Arena", "Scenes");
            EnsureFolder("Assets/Arena", "Settings");

            var palette = AssetDatabase.LoadAssetAtPath<ArenaPalette>(PalettePath);
            if (palette == null)
            {
                palette = ScriptableObject.CreateInstance<ArenaPalette>();
                AssetDatabase.CreateAsset(palette, PalettePath);
            }
            palette.RoomFloor = new[] { Mat("RoomFloor0", 0.62f, 0.58f, 0.50f), Mat("RoomFloor1", 0.45f, 0.50f, 0.56f), Mat("RoomFloor2", 0.50f, 0.56f, 0.47f) };
            palette.RoomWall = new[] { Mat("RoomWall0", 0.78f, 0.76f, 0.70f), Mat("RoomWall1", 0.62f, 0.68f, 0.76f), Mat("RoomWall2", 0.68f, 0.74f, 0.64f) };
            palette.CorridorFloor = new[] { Mat("CorridorFloor0", 0.35f, 0.35f, 0.38f), Mat("CorridorFloor1", 0.42f, 0.38f, 0.34f) };
            palette.CorridorWall = new[] { Mat("CorridorWall0", 0.55f, 0.55f, 0.58f), Mat("CorridorWall1", 0.60f, 0.54f, 0.48f) };
            palette.JunctionFloor = new[] { Mat("JunctionFloor0", 0.30f, 0.36f, 0.40f), Mat("JunctionFloor1", 0.40f, 0.34f, 0.40f) };
            palette.JunctionWall = new[] { Mat("JunctionWall0", 0.48f, 0.56f, 0.60f), Mat("JunctionWall1", 0.58f, 0.50f, 0.58f) };
            palette.StartFloor = Mat("StartFloor", 0.85f, 0.85f, 0.85f);
            palette.StartWall = Mat("StartWall", 0.92f, 0.90f, 0.86f);
            palette.Landmark = Mat("Landmark", 0.75f, 0.30f, 0.22f);
            palette.Door = Mat("Door", 0.40f, 0.28f, 0.18f);
            palette.Terminal = Mat("Terminal", 0.20f, 0.22f, 0.26f);
            palette.TerminalScreen = Mat("TerminalScreen", 0.10f, 0.75f, 0.85f);
            palette.Exit = Mat("Exit", 0.20f, 0.80f, 0.30f);
            palette.Crate = Mat("Crate", 0.66f, 0.50f, 0.28f);
            palette.Pit = Mat("Pit", 0.18f, 0.16f, 0.15f);
            EditorUtility.SetDirty(palette);
            AssetDatabase.SaveAssets();

            Scene scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var sun = new GameObject("Sun").AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.intensity = 1.1f;
            sun.shadows = LightShadows.Soft;
            sun.transform.rotation = Quaternion.Euler(55f, -35f, 0f);
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.42f, 0.44f, 0.47f);
            // 새 씬을 열면 참조 없는 메모리 자산이 풀린다. 팔레트를 디스크에서 다시 불러와 연결한다.
            palette = AssetDatabase.LoadAssetAtPath<ArenaPalette>(PalettePath);
            if (palette == null) throw new System.InvalidOperationException("palette asset missing: " + PalettePath);
            var bootstrap = new GameObject("Arena").AddComponent<ArenaBootstrap>();
            var serialized = new SerializedObject(bootstrap);
            serialized.FindProperty("palette").objectReferenceValue = palette;
            serialized.ApplyModifiedPropertiesWithoutUndo();
            if (serialized.FindProperty("palette").objectReferenceValue == null)
                throw new System.InvalidOperationException("palette reference was not stored on ArenaBootstrap");
            EditorSceneManager.SaveScene(scene, ScenePath);
            EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };

            PlayerSettings.companyName = "SeungminQA";
            PlayerSettings.productName = "SeungminQA Arena";
            PlayerSettings.bundleVersion = "0.1.0";
            PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
            PlayerSettings.defaultScreenWidth = 1280;
            PlayerSettings.defaultScreenHeight = 720;
            PlayerSettings.resizableWindow = false;
            PlayerSettings.runInBackground = true;
            PlayerSettings.usePlayerLog = true;
            SetActiveInputHandler(2);
            AssetDatabase.SaveAssets();
            Debug.Log("[ArenaSetup] done: " + ScenePath);
        }

        /// <summary>0 = 예전 입력, 1 = Input System, 2 = 둘 다. 공개 API가 없어 직렬화 필드로 쓴다.</summary>
        static void SetActiveInputHandler(int value)
        {
            Object[] assets = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/ProjectSettings.asset");
            if (assets.Length == 0) return;
            var serialized = new SerializedObject(assets[0]);
            SerializedProperty property = serialized.FindProperty("activeInputHandler");
            if (property == null) return;
            property.intValue = value;
            serialized.ApplyModifiedPropertiesWithoutUndo();
        }

        static Material Mat(string name, float r, float g, float b)
        {
            string path = MaterialDir + "/" + name + ".mat";
            var material = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (material == null)
            {
                material = new Material(Shader.Find("Standard"));
                AssetDatabase.CreateAsset(material, path);
            }
            material.color = new Color(r, g, b);
            material.SetFloat("_Glossiness", 0.15f);
            EditorUtility.SetDirty(material);
            return material;
        }

        static void EnsureFolder(string parent, string name)
        {
            if (!AssetDatabase.IsValidFolder(parent + "/" + name)) AssetDatabase.CreateFolder(parent, name);
        }
    }
}
