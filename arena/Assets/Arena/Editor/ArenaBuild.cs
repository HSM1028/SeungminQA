using System;
using System.IO;
using System.Text;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace SeungminQA.Arena.Editor
{
    /// <summary>
    /// Windows 빌드. 결과는 arena/Builds/&lt;시각&gt;/Arena.exe, 요약은 같은 폴더 build-summary.json.
    /// 배치 실행: -executeMethod SeungminQA.Arena.Editor.ArenaBuild.Build (실패하면 종료 코드 1)
    /// </summary>
    public static class ArenaBuild
    {
        [MenuItem("Arena/Build Windows Player")]
        public static void Build()
        {
            string stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss");
            string dir = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "Builds", stamp));
            Directory.CreateDirectory(dir);
            BuildReport report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { ArenaProjectSetup.ScenePath },
                target = BuildTarget.StandaloneWindows64,
                locationPathName = Path.Combine(dir, "Arena.exe"),
                options = BuildOptions.None
            });
            BuildSummary summary = report.summary;
            string json = "{\"result\":\"" + summary.result + "\",\"errors\":" + summary.totalErrors
                + ",\"warnings\":" + summary.totalWarnings + ",\"seconds\":" + summary.totalTime.TotalSeconds.ToString("0.0", System.Globalization.CultureInfo.InvariantCulture)
                + ",\"bytes\":" + summary.totalSize + ",\"unity\":\"" + Application.unityVersion + "\",\"output\":\"" + dir.Replace("\\", "\\\\") + "\"}";
            File.WriteAllText(Path.Combine(dir, "build-summary.json"), json, new UTF8Encoding(false));
            Debug.Log("[ArenaBuild] " + summary.result + " " + dir);
            if (Application.isBatchMode) EditorApplication.Exit(summary.result == BuildResult.Succeeded ? 0 : 1);
        }
    }
}
