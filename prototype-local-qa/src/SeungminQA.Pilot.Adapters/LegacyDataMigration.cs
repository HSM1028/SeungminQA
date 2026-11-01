namespace SeungminQA.Pilot.Adapters;

// One-time copy of the pre-rename data folder (%LOCALAPPDATA%/SentinelQA/Pilot). The legacy folder is only read, never changed.
public static class LegacyDataMigration
{
    public const string LockFileName = "instance.lock";

    // Copies only when the new folder is absent and the legacy one exists. Returns true when a copy was made.
    public static bool CopyIfNeeded(string legacyDirectory, string dataDirectory)
    {
        legacyDirectory = Path.GetFullPath(legacyDirectory); dataDirectory = Path.GetFullPath(dataDirectory);
        if (Directory.Exists(dataDirectory) || !Directory.Exists(legacyDirectory)) return false;
        // Hold the legacy lock while copying so a running pre-rename build cannot write a half-copied catalog.
        using var legacyLock = HoldLegacyLock(legacyDirectory);
        // Copy into a sibling staging folder and rename it at the end, so an interrupted copy is retried on the next start.
        var staging = dataDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar) + ".migrating-" + Guid.NewGuid().ToString("N")[..8];
        try
        {
            CopyTree(legacyDirectory, staging, isRoot: true);
            Directory.Move(staging, dataDirectory);
        }
        catch
        {
            try { if (Directory.Exists(staging)) Directory.Delete(staging, true); } catch (IOException) { } catch (UnauthorizedAccessException) { }
            throw;
        }
        return true;
    }

    private static FileStream? HoldLegacyLock(string legacyDirectory)
    {
        // PilotHost keeps this file open for writing; a read handle that denies writers fails while that build runs.
        try { return new FileStream(Path.Combine(legacyDirectory, LockFileName), FileMode.Open, FileAccess.Read, FileShare.Read); }
        catch (FileNotFoundException) { return null; }
        catch (IOException ex) when ((ex.HResult & 0xFFFF) is 32 or 33) { throw new IOException($"이전 데이터 폴더 {legacyDirectory}를 실행 중인 이전 버전이 사용하고 있습니다. 이전 버전 창을 닫고 다시 시작하세요.", ex); }
    }

    private static void CopyTree(string source, string target, bool isRoot)
    {
        Directory.CreateDirectory(target);
        foreach (var file in Directory.EnumerateFiles(source))
        {
            var name = Path.GetFileName(file);
            if (isRoot && name.Equals(LockFileName, StringComparison.OrdinalIgnoreCase)) continue; // PilotHost recreates its own lock.
            File.Copy(file, Path.Combine(target, name));
        }
        foreach (var directory in Directory.EnumerateDirectories(source)) CopyTree(directory, Path.Combine(target, Path.GetFileName(directory)), isRoot: false);
    }
}
